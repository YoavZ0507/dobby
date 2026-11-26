import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from coding_assistant.cli import main


class CliFormatTests(unittest.TestCase):
    def assert_usage_error(self, arguments: list[str], expected_error: str) -> None:
        stdout = StringIO()
        stderr = StringIO()

        with (
            patch.object(sys, "argv", ["codepilot", *arguments]),
            redirect_stdout(stdout),
            redirect_stderr(stderr),
            self.assertRaises(SystemExit) as error,
        ):
            main()

        self.assertEqual(error.exception.code, 2)
        self.assertEqual(stdout.getvalue(), "")
        self.assertIn(expected_error, stderr.getvalue())

    def assert_preview(
        self,
        arguments: list[str],
        *,
        model: str,
        workspace: Path,
        prompt: str,
    ) -> None:
        stdout = StringIO()
        with patch.object(sys, "argv", ["codepilot", *arguments]), redirect_stdout(stdout):
            main()

        self.assertEqual(
            stdout.getvalue().splitlines(),
            [
                "Request preview (harness pending)",
                f"Model: {model}",
                f"Workspace: {workspace.resolve()}",
                f"Prompt: {prompt}",
            ],
        )

    def test_rejects_missing_model(self) -> None:
        self.assert_usage_error(["Create a converter"], "required: --model")

    def test_rejects_missing_prompt(self) -> None:
        self.assert_usage_error(["--model", "test-model"], "required: prompt")

    def test_rejects_blank_model(self) -> None:
        self.assert_usage_error(
            ["--model", " ", "Create a converter"],
            "--model must be a non-empty model ID",
        )

    def test_rejects_blank_prompt(self) -> None:
        self.assert_usage_error(
            ["--model", "test-model", " "],
            "prompt must be non-empty",
        )

    def test_rejects_invalid_workspace(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            regular_file = root / "file.txt"
            regular_file.touch()

            for workspace in (root / "missing", regular_file):
                with self.subTest(workspace=workspace):
                    self.assert_usage_error(
                        [
                            "--model",
                            "test-model",
                            "--workspace",
                            str(workspace),
                            "Create a converter",
                        ],
                        "workspace must be an existing directory",
                    )

    def test_rejects_misspelled_flag(self) -> None:
        self.assert_usage_error(
            ["--model", "test-model", "--modle", "Create a converter"],
            "unrecognized arguments: --modle",
        )

    def test_rejects_workspace_flag_without_value(self) -> None:
        self.assert_usage_error(
            ["--model", "test-model", "Create a converter", "--workspace"],
            "argument --workspace: expected one argument",
        )

    def test_multiword_prompt_requires_one_argument(self) -> None:
        self.assert_usage_error(
            ["--model", "test-model", "Create", "a", "converter"],
            "unrecognized arguments: a converter",
        )
        self.assert_preview(
            ["--model", "test-model", "Create a converter"],
            model="test-model",
            workspace=Path.cwd(),
            prompt="Create a converter",
        )

    def test_accepts_workspace_path_with_spaces(self) -> None:
        with TemporaryDirectory() as directory:
            workspace = Path(directory) / "workspace with spaces"
            workspace.mkdir()
            self.assert_preview(
                ["--model", "test-model", "--workspace", str(workspace), "Create a converter"],
                model="test-model",
                workspace=workspace,
                prompt="Create a converter",
            )

    def test_accepts_dash_prefixed_prompt_after_separator(self) -> None:
        self.assert_preview(
            ["--model", "test-model", "--", "-Add a converter"],
            model="test-model",
            workspace=Path.cwd(),
            prompt="-Add a converter",
        )

    def test_empty_workspace_uses_current_directory(self) -> None:
        self.assert_preview(
            ["--model", "test-model", "--workspace", "", "Create a converter"],
            model="test-model",
            workspace=Path.cwd(),
            prompt="Create a converter",
        )

    def test_repeated_model_flag_uses_last_value(self) -> None:
        self.assert_preview(
            ["--model", "first-model", "--model", "second-model", "Create a converter"],
            model="second-model",
            workspace=Path.cwd(),
            prompt="Create a converter",
        )

    def test_accepts_abbreviated_model_flag(self) -> None:
        self.assert_preview(
            ["--mod", "test-model", "Create a converter"],
            model="test-model",
            workspace=Path.cwd(),
            prompt="Create a converter",
        )
