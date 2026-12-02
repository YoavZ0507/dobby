import os
import subprocess
import sys
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from coding_assistant.cli import main
from coding_assistant.suite_runner import run_test_file, run_test_suite


class SuiteRunnerTests(unittest.TestCase):
    def setUp(self) -> None:
        """Prepare separate directories for program and tests.
        Remove the fixtures after the test finishes.
        """
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        self.program = root / "program"
        self.suite = root / "tests"
        self.program.mkdir()
        self.suite.mkdir()

    def test_stages_only_python_and_reports_unittest_results(self) -> None:
        """Examine the Docker invocation and execute its trusted discovery script locally.
        Check that skipped tests and failing subtests are counted correctly.
        """
        (self.program / ".env").write_text("PRIVATE_KEY=example", encoding="utf-8")
        (self.program / "example.py").write_text("VALUE = 2\n", encoding="utf-8")
        (self.program / "symlink.py").symlink_to(self.program / ".env")
        (self.suite / "demo_suite.py").write_text(
            "import unittest\nfrom example import VALUE\n"
            "class Cases(unittest.TestCase):\n"
            "    def test_pass(self): self.assertEqual(VALUE, 2)\n"
            "    def test_fail(self):\n"
            "        for value in (0, 1):\n"
            "            with self.subTest(value=value): self.assertEqual(VALUE, value)\n"
            "    @unittest.skip('example skip')\n"
            "    def test_skip(self): pass\n",
            encoding="utf-8",
        )
        run_locally = subprocess.run

        def simulate_docker(command: tuple[str, ...], **options: object):
            """Inspect sandbox flags before running the controlled test fixture.
            Substitute temporary host paths for the two container mounts.
            """
            self.assertEqual(command[command.index("--network") + 1], "none")
            self.assertIn("--read-only", command)
            self.assertIn("--pull=never", command)
            self.assertEqual(
                command[command.index("python") - 3 : command.index("python")],
                ("-i", "PATH=/usr/local/bin:/usr/bin:/bin", "HOME=/tmp"),
            )
            self.assertEqual(options["timeout"], 30)
            mounts = [
                command[index + 1]
                for index, item in enumerate(command)
                if item == "--mount"
            ]
            self.assertEqual(len(mounts), 2)
            self.assertTrue(all(mount.endswith(",readonly") for mount in mounts))
            program, suite = (
                Path(mount.split(",")[1].removeprefix("source=")) for mount in mounts
            )
            self.assertEqual([file.name for file in program.iterdir()], ["example.py"])
            runner = (suite / ".codepilot_runner.py").read_text(encoding="utf-8")
            runner = runner.replace('"/program"', repr(str(program))).replace(
                '"/suite"', repr(str(suite))
            )
            return run_locally(
                (sys.executable, "-I", "-B", "-c", runner),
                env={},
                **options,
            )

        with patch(
            "coding_assistant.suite_runner.subprocess.run", side_effect=simulate_docker
        ):
            result = run_test_suite(self.program, self.suite)

        self.assertEqual((result.returncode, result.passed, result.failed), (1, 1, 1))
        self.assertIn("test_fail", result.stderr)
        self.assertIn("AssertionError", result.stderr)
        self.assertIsNone(result.unverified_reason)

    def test_timeout_removes_the_container_and_leaves_result_unverified(self) -> None:
        """Simulate a timeout after container startup.
        Verify that cleanup names the same container run by Docker.
        """
        with patch(
            "coding_assistant.suite_runner.subprocess.run",
            side_effect=[subprocess.TimeoutExpired("docker", 30), None],
        ) as launch:
            result = run_test_suite(self.program, self.suite)

        self.assertIn("timed out", result.unverified_reason or "")
        self.assertIsNone(result.passed)
        command = launch.call_args_list[0].args[0]
        container = command[command.index("--name") + 1]
        self.assertEqual(
            launch.call_args_list[1].args[0], ["docker", "rm", "-f", container]
        )

    def test_runs_only_the_selected_python_test_file(self) -> None:
        """Select a nested file and run its unittest cases through the runner script.
        Reject paths outside the workspace before invoking Docker.
        """
        nested = self.program / "checks"
        nested.mkdir()
        (nested / "test_example.py").write_text(
            "import unittest\n"
            "class Cases(unittest.TestCase):\n"
            "    def test_selected(self): self.assertEqual(1, 1)\n",
            encoding="utf-8",
        )
        (self.program / "other_suite.py").write_text("raise AssertionError('unexpected test import')\n", encoding="utf-8")
        outside = self.suite / "outside.py"
        outside.touch()
        run_locally = subprocess.run

        def simulate_docker(command: tuple[str, ...], **options: object) -> subprocess.CompletedProcess[str]:
            """Inspect the Docker arguments and execute only the controlled fixture.
            Preserve the selected relative path when substituting mount paths.
            """
            self.assertEqual(command[command.index("--network") + 1], "none")
            self.assertEqual(command[-1], "checks/test_example.py")
            mounts = [command[index + 1] for index, item in enumerate(command) if item == "--mount"]
            program, suite = (Path(mount.split(",")[1].removeprefix("source=")) for mount in mounts)
            runner = (suite / ".codepilot_runner.py").read_text(encoding="utf-8")
            runner = runner.replace('"/program"', repr(str(program))).replace('"/suite"', repr(str(suite)))
            return run_locally((sys.executable, "-I", "-B", "-c", runner, command[-1]), env={}, **options)

        with patch("coding_assistant.suite_runner.subprocess.run", side_effect=simulate_docker) as docker:
            result = run_test_file(self.program, "checks/test_example.py")
            with self.assertRaisesRegex(ValueError, "outside the workspace"):
                run_test_file(self.program, str(outside))
            docker.assert_called_once()
        self.assertTrue(result.verified)
        self.assertEqual(result.passed, 1)
        self.assertIn("test_selected", result.stderr)

    def test_test_only_reports_zero_tests_or_docker_failure_without_a_key(self) -> None:
        """Run test-only mode without credentials for either service.
        Verify that unavailable test results produce a nonzero command status.
        """
        cases = (
            (1, '\nCODEPILOT_TEST_RESULT={"passed": 0, "failed": 0}\n', "", "No tests"),
            (125, "", "Cannot connect to the Docker daemon", "Docker could not start"),
        )
        argv = [
            "dobby",
            "--test-only",
            "--workspace",
            str(self.program),
            "--test-suite",
            str(self.suite),
        ]
        for code, stdout, stderr, reason in cases:
            with self.subTest(reason=reason):
                output = StringIO()
                with (
                    patch.object(sys, "argv", argv),
                    patch.dict(os.environ, {}, clear=True),
                    patch(
                        "coding_assistant.suite_runner.subprocess.run",
                        return_value=subprocess.CompletedProcess(
                            "docker", code, stdout, stderr
                        ),
                    ),
                    redirect_stdout(output),
                ):
                    self.assertEqual(main(), 1)
                self.assertIn("Test command: docker run", output.getvalue())
                self.assertIn("Timeout: 30 s", output.getvalue())
                self.assertIn(f"Unverified: {reason}", output.getvalue())
