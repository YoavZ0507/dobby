"""Run a developer-selected unittest suite in a disposable container."""

import json
import subprocess
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from uuid import uuid4

from .workspace import Workspace

TEST_IMAGE = "python:3.12-slim"
TEST_TIMEOUT = 30
_RESULT_MARKER = "\nCODEPILOT_TEST_RESULT="
_RUNNER = """\
import importlib.util
import json
import sys
import unittest

class CountingResult(unittest.TextTestResult):
    passed = 0

    def addSuccess(self, test):
        \"\"\"Record a passed test before displaying it.
        Keep the count independent of skips and failing subtests.
        \"\"\"
        self.passed += 1
        super().addSuccess(test)

sys.path.append("/program")
if len(sys.argv) == 2:
    from pathlib import Path

    path = Path("/program") / sys.argv.pop()
    sys.path.append(str(path.parent))
    spec = importlib.util.spec_from_file_location("_dobby_selected_test", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    suite = unittest.defaultTestLoader.loadTestsFromModule(module)
else:
    suite = unittest.defaultTestLoader.discover("/suite", pattern="*_suite.py")
result = unittest.TextTestRunner(verbosity=2, resultclass=CountingResult).run(suite)
failed_tests = {getattr(test, "test_case", test).id() for test, _ in result.failures + result.errors}
failed_tests.update(test.id() for test in result.unexpectedSuccesses)
print("\\nCODEPILOT_TEST_RESULT=" + json.dumps({"passed": result.passed, "failed": len(failed_tests)}))
sys.exit(0 if result.wasSuccessful() and result.passed else 1)
"""


@dataclass(frozen=True)
class SuiteResult:
    command: tuple[str, ...]
    timeout: int
    returncode: int | None = None
    stdout: str = ""
    stderr: str = ""
    passed: int | None = None
    failed: int | None = None
    unverified_reason: str | None = None

    @property
    def verified(self) -> bool:
        """Check that the suite completed with tests and no failures.
        Treat missing results as an unsuccessful verification.
        """
        return (
            self.unverified_reason is None
            and self.returncode == 0
            and self.passed is not None
            and self.passed > 0
            and self.failed == 0
        )


def _copy_python_files(source: Path, destination: Path) -> None:
    """Stage Python source and suite modules in a fresh directory.
    Exclude hidden entries, bytecode, and symlinks from the staged inputs.
    """
    destination.mkdir()
    destination.chmod(0o755)
    for candidate in source.iterdir():
        if (
            candidate.name.startswith(".")
            or candidate.name == "__pycache__"
            or candidate.is_symlink()
        ):
            continue
        target = destination / candidate.name
        if candidate.is_dir():
            _copy_python_files(candidate, target)
        elif candidate.suffix == ".py" and candidate.is_file():
            copyfile(candidate, target)
            target.chmod(0o644)


@contextmanager
def snapshot_test_suite(suite: Path) -> Iterator[Path]:
    """Capture the selected tests before the model receives its first request.
    Keep the same files available for every repair attempt in this run.
    """
    with TemporaryDirectory() as directory:
        snapshot = Path(directory) / "suite"
        _copy_python_files(suite, snapshot)
        yield snapshot


def run_test_file(workspace: Path, path: str) -> SuiteResult:
    """Validate an individual Python test file inside the workspace.
    Run it through the same isolated unittest runner as a configured suite.
    """
    project = Workspace(workspace)
    target = project.resolve_path(path)
    if target.suffix != ".py" or not target.is_file():
        raise ValueError("Test path must point to an existing Python file")
    return run_test_suite(project.root, None, test_file=target.relative_to(project.root))


def run_test_suite(workspace: Path, suite: Path | None, *, test_file: Path | None = None) -> SuiteResult:
    """Run the suite against a read-only snapshot with network access disabled.
    Return test counts and diagnostics or the reason the run is unverified.
    """
    name = f"dobby-tests-{uuid4().hex}"
    docker = (
        "docker",
        "run",
        "--rm",
        "--name",
        name,
        "--pull=never",
        "--network",
        "none",
        "--read-only",
        "--cap-drop",
        "ALL",
        "--security-opt",
        "no-new-privileges",
        "--user",
        "65534:65534",
        "--tmpfs",
        "/tmp:rw,noexec,nosuid,nodev,size=64m",
        "--workdir",
        "/program",
        "--entrypoint",
        "/usr/bin/env",
    )
    runner = (
        TEST_IMAGE,
        "-i",
        "PATH=/usr/local/bin:/usr/bin:/bin",
        "HOME=/tmp",
        "python",
        "-I",
        "-B",
        "/suite/.codepilot_runner.py",
        *((test_file.as_posix(),) if test_file is not None else ()),
    )
    command = (*docker, *runner)
    try:
        with TemporaryDirectory() as directory:
            staging = Path(directory).resolve()
            program, tests = staging / "program", staging / "suite"
            command = (
                *docker,
                "--mount",
                f"type=bind,source={program},target=/program,readonly",
                "--mount",
                f"type=bind,source={tests},target=/suite,readonly",
                *runner,
            )
            _copy_python_files(workspace, program)
            if suite is None:
                tests.mkdir(mode=0o755)
                if test_file is not None and not (program / test_file).is_file():
                    raise FileNotFoundError(f"Test file was not staged: {test_file}")
            else:
                _copy_python_files(suite, tests)
            runner_file = tests / ".codepilot_runner.py"
            runner_file.write_text(_RUNNER, encoding="utf-8")
            runner_file.chmod(0o644)
            result = subprocess.run(
                command,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                errors="replace",
                timeout=TEST_TIMEOUT,
                check=False,
            )
    except subprocess.TimeoutExpired:
        _remove_container(name)
        return SuiteResult(
            command, TEST_TIMEOUT, unverified_reason="Test command timed out."
        )
    except KeyboardInterrupt:
        _remove_container(name)
        raise
    except OSError as error:
        return SuiteResult(command, TEST_TIMEOUT, unverified_reason=str(error))

    stdout, separator, report = result.stdout.rpartition(_RESULT_MARKER)
    try:
        counts = json.loads(report) if separator else None
    except ValueError:
        counts = None
    if not isinstance(counts, dict) or not all(
        isinstance(counts.get(key), int) and counts[key] >= 0
        for key in ("passed", "failed")
    ):
        reason = (
            "Docker could not start the test command."
            if result.returncode == 125
            else ("The test command exited before reporting results.")
        )
        return SuiteResult(
            command,
            TEST_TIMEOUT,
            result.returncode,
            result.stdout,
            result.stderr,
            unverified_reason=reason,
        )

    passed, failed = counts["passed"], counts["failed"]
    return SuiteResult(
        command,
        TEST_TIMEOUT,
        result.returncode,
        stdout,
        result.stderr,
        passed,
        failed,
        "No tests completed with a pass or failure." if passed == failed == 0 else None,
    )


def _remove_container(name: str) -> None:
    """Stop the uniquely named test container after an interrupted run.
    Limit cleanup time even if the Docker daemon is unreachable.
    """
    try:
        subprocess.run(
            ["docker", "rm", "-f", name], capture_output=True, timeout=5, check=False
        )
    except (OSError, subprocess.TimeoutExpired):
        pass
