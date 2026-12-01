"""File and test operations for the selected workspace."""

import base64
import json
import os
import stat
import subprocess
import sys
from collections.abc import Callable, Mapping
from pathlib import Path
from tempfile import TemporaryDirectory

_DISCOVERY_EXCLUSIONS = (
    "!.*",
    "!{node_modules,vendor,venv,site-packages,__pycache__,build,dist,coverage,target}",
    "!{secrets,credentials,*.egg-info}",
    "!{.env*,secrets.*,credentials.*,id_rsa,id_ed25519,*.pem,*.key,*.p12,*.pfx,*.keystore}",
    "!{*.pyc,*.pyo,*.min.js,*.min.css,*.map}",
)

_UNITTEST_RUNNER = """\
import io
import sys
import unittest

output = io.StringIO()
runner = unittest.TextTestRunner(stream=output, verbosity=2)
result = unittest.main(module=None, testRunner=runner, exit=False).result
if result.testsRun == 0 and result.wasSuccessful():
    sys.exit("No unit tests ran.")

sys.stderr.write(output.getvalue())
sys.exit(0 if result.wasSuccessful() else 1)
"""


def _git_apply(directory: Path, patch: bytes, *options: str) -> bytes:
    """Run Git's patch parser in an isolated staging directory.
    Return its output or raise an error with the reason the patch was rejected.
    """
    result = subprocess.run(
        ["git", "apply", "--whitespace=nowarn", "--unidiff-zero", *options],
        input=patch,
        cwd=directory,
        env={
            "PATH": os.environ.get("PATH", os.defpath),
            "GIT_CEILING_DIRECTORIES": str(directory.parent),
            "GIT_CONFIG_GLOBAL": os.devnull,
            "GIT_CONFIG_NOSYSTEM": "1",
        },
        capture_output=True,
        check=False,
        timeout=30,
    )
    if result.returncode:
        detail = result.stderr.decode("utf-8", errors="replace").strip()
        raise ValueError(detail or "Git could not apply the diff")
    return result.stdout


class Workspace:
    def __init__(self, root: str | Path) -> None:
        self._root = Path(root).expanduser().resolve()
        if not self._root.is_dir():
            raise NotADirectoryError(self._root)

    def list_files(self) -> list[str]:
        """List discoverable paths relative to the resolved workspace.
        Honor workspace ignore files and skip secrets, symlinks and generated files.
        """
        output = self._run_discovery("list_files", "--files", "--null")
        return sorted(os.fsdecode(path) for path in output.split(b"\0") if path)

    def search_lines(self, query: str) -> list[dict[str, str | int]]:
        """Find lines containing a literal, case-sensitive query in workspace files.
        Return relative paths, one-based line numbers and matching text in path order.
        """
        if not query.strip() or any(character in query for character in "\r\n\0"):
            raise ValueError("Search query must be non-blank single-line text without NUL")
        output = self._run_discovery(
            "search_lines",
            "--json",
            "--fixed-strings",
            "--case-sensitive",
            "--crlf",
            "--sort", "path",
            "--regexp", query,
            "--", ".",
        )
        matches: list[dict[str, str | int]] = []
        for record in output.splitlines():
            event = json.loads(record)
            if event["type"] != "match":
                continue
            data = event["data"]
            path = data["path"]
            filename = (
                path["text"] if "text" in path
                else os.fsdecode(base64.b64decode(path["bytes"]))
            )
            line = data["lines"]
            content = (
                line["text"] if "text" in line
                else base64.b64decode(line["bytes"]).decode("utf-8", errors="replace")
            )
            matches.append(
                {
                    "path": filename.removeprefix("./"),
                    "line_number": data["line_number"],
                    "text": content.removesuffix("\r\n").removesuffix("\n"),
                }
            )
        return matches

    def _run_discovery(self, tool_name: str, *arguments: str) -> bytes:
        """Run ripgrep with the same workspace exclusions for listing and searching.
        Return raw output or surface a failure in the calling tool.
        """
        command = [
            "rg",
            "--no-config",
            "--no-require-git",
            "--no-ignore-parent",
            "--no-ignore-global",
            "--no-ignore-exclude",
        ]
        for glob in _DISCOVERY_EXCLUSIONS:
            command.extend(("--iglob", glob))
        command.extend(arguments)
        try:
            result = subprocess.run(
                command,
                cwd=self._root,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                check=False,
                timeout=30,
            )
        except FileNotFoundError as error:
            raise RuntimeError(f"{tool_name} requires ripgrep (rg) on PATH") from error
        if result.returncode not in (0, 1):
            details = result.stderr.decode("utf-8", errors="replace").strip()
            raise RuntimeError(details or f"ripgrep could not complete {tool_name}")
        return result.stdout

    def read_file(self, path: str | Path) -> str:
        """Read UTF-8 text from a file inside the workspace.
        Normalize line endings to match Python text-mode reads.
        """
        _, _, text = self.read_file_version(path)
        return text

    def read_file_version(self, path: str | Path) -> tuple[Path, bytes, str]:
        """Read a workspace file once and keep its original bytes.
        Return the resolved path, exact bytes, and text from that same read.
        """
        target = self._resolve_path(path)
        content = target.read_bytes()
        text = content.decode("utf-8").replace("\r\n", "\n").replace("\r", "\n")
        return target, content, text

    def write_file(
        self, path: str | Path, content: str, *, overwrite: bool = False
    ) -> None:
        """Create a UTF-8 file, or explicitly allow full replacement."""
        target = self._resolve_path(path)
        mode = "w" if overwrite else "x"
        with target.open(mode, encoding="utf-8", newline="") as file:
            file.write(content)

    def apply_diff(
        self,
        path: str,
        diff: str,
        file_versions: Mapping[Path, bytes],
        *,
        on_preview: Callable[[str, str], bool | None] | None = None,
    ) -> bool | None:
        """Validate one textual patch against the exact version the model read.
        Request approval when configured and replace the target only after approval.
        """
        target = self._resolve_path(path)
        expected = file_versions.get(target)
        if expected is None:
            raise ValueError(f"Read {path} before proposing a diff")
        if not target.is_file() or target.read_bytes() != expected:
            raise ValueError(f"File changed since it was read ({path})")

        relative = target.relative_to(self._root)
        patch = (diff if diff.endswith("\n") else diff + "\n").encode("utf-8")
        with TemporaryDirectory() as directory:
            staging = Path(directory).resolve()
            stats = _git_apply(staging, patch, "--numstat", "--summary", "-z")
            fields = stats.removesuffix(b"\0").split(b"\t", 2)
            if (
                len(fields) != 3
                or not all(field.isdigit() for field in fields[:2])
                or fields[2] != os.fsencode(relative.as_posix())
            ):
                raise ValueError(
                    "The diff must modify only the requested existing file"
                )

            staged_file = staging / relative
            staged_file.parent.mkdir(parents=True, exist_ok=True)
            staged_file.write_bytes(expected)
            _git_apply(staging, patch)
            updated = staged_file.read_bytes()

        if on_preview is not None:
            approval = on_preview(path, diff)
            if approval is not True:
                return approval

        with TemporaryDirectory(dir=target.parent) as directory:
            replacement = Path(directory) / target.name
            replacement.write_bytes(updated)
            replacement.chmod(stat.S_IMODE(target.stat().st_mode))
            if self._resolve_path(path) != target or target.read_bytes() != expected:
                raise ValueError(f"File changed since it was read ({path})")
            replacement.replace(target)
        return True

    def run_tests(self, path: str | Path) -> subprocess.CompletedProcess[str]:
        """Run unittest on an existing Python file with the workspace as cwd.
        Treat zero tests as failure. The file runs with the caller's permissions.
        """
        test_file = self._resolve_path(path)
        if test_file.suffix != ".py" or not test_file.is_file():
            raise ValueError("Test path must point to an existing Python file")

        relative_path = test_file.relative_to(self._root).as_posix()
        environment = os.environ.copy()
        environment.pop("OPENROUTER_API_KEY", None)
        environment.pop("RESPAN_API_KEY", None)
        return subprocess.run(
            [sys.executable, "-B", "-c", _UNITTEST_RUNNER, f"./{relative_path}"],
            cwd=self._root,
            env=environment,
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
        )

    def _resolve_path(self, path: str | Path) -> Path:
        target = (self._root / path).resolve()
        if not target.is_relative_to(self._root):
            raise ValueError(f"Path is outside the workspace ({path})")
        return target
