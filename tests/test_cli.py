import json
import os
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import BytesIO, StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from urllib.error import HTTPError

from coding_assistant.cli import main
from coding_assistant.harness import HarnessResult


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

    def assert_request(
        self,
        arguments: list[str],
        *,
        model: str,
        workspace: Path,
        prompt: str,
    ) -> None:
        """Capture the harness request built from accepted CLI arguments.
        Verify that the model, workspace and prompt passed through unchanged.
        """
        stdout = StringIO()
        with (
            patch.object(sys, "argv", ["codepilot", *arguments]),
            patch.dict(os.environ, {"OPENROUTER_API_KEY": "test-key"}),
            patch("coding_assistant.cli.Workspace") as make_workspace,
            patch("coding_assistant.cli.OpenRouterClient") as make_client,
            patch(
                "coding_assistant.cli.run_harness",
                return_value=HarnessResult("Request completed.", ()),
            ) as run,
            redirect_stdout(stdout),
        ):
            self.assertEqual(main(), 0)

        make_workspace.assert_called_once_with(workspace.resolve())
        make_client.assert_called_once_with("test-key")
        run.assert_called_once_with(
            make_workspace.return_value,
            model,
            prompt,
            make_client.return_value,
            on_diff_preview=None,
        )
        self.assertEqual(stdout.getvalue(), "Request completed.\n")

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
        self.assert_request(
            ["--model", "test-model", "Create a converter"],
            model="test-model",
            workspace=Path.cwd(),
            prompt="Create a converter",
        )

    def test_accepts_workspace_path_with_spaces(self) -> None:
        with TemporaryDirectory() as directory:
            workspace = Path(directory) / "workspace with spaces"
            workspace.mkdir()
            self.assert_request(
                [
                    "--model",
                    "test-model",
                    "--workspace",
                    str(workspace),
                    "Create a converter",
                ],
                model="test-model",
                workspace=workspace,
                prompt="Create a converter",
            )

    def test_accepts_dash_prefixed_prompt_after_separator(self) -> None:
        self.assert_request(
            ["--model", "test-model", "--", "-Add a converter"],
            model="test-model",
            workspace=Path.cwd(),
            prompt="-Add a converter",
        )

    def test_empty_workspace_uses_current_directory(self) -> None:
        self.assert_request(
            ["--model", "test-model", "--workspace", "", "Create a converter"],
            model="test-model",
            workspace=Path.cwd(),
            prompt="Create a converter",
        )

    def test_repeated_model_flag_uses_last_value(self) -> None:
        self.assert_request(
            ["--model", "first-model", "--model", "second-model", "Create a converter"],
            model="second-model",
            workspace=Path.cwd(),
            prompt="Create a converter",
        )

    def test_accepts_abbreviated_model_flag(self) -> None:
        self.assert_request(
            ["--mod", "test-model", "Create a converter"],
            model="test-model",
            workspace=Path.cwd(),
            prompt="Create a converter",
        )


class CliWorkflowTests(unittest.TestCase):
    def test_missing_api_key_stops_before_the_model_request(self) -> None:
        """Run a valid command without the API key.
        Confirm it exits with a credential error before contacting OpenRouter.
        """
        stderr = StringIO()
        with (
            patch.object(
                sys,
                "argv",
                ["codepilot", "--model", "test-model", "Create a converter"],
            ),
            patch.dict(os.environ, {}, clear=True),
            patch("coding_assistant.openrouter_client.urlopen") as send,
            redirect_stderr(stderr),
            self.assertRaises(SystemExit) as error,
        ):
            main()

        self.assertEqual(error.exception.code, 1)
        self.assertIn("set OPENROUTER_API_KEY", stderr.getvalue())
        send.assert_not_called()

    def test_openrouter_error_becomes_a_cli_error(self) -> None:
        """Return a rejected request from the mocked HTTP transport.
        Check that the CLI reports the API error and exits with status one.
        """
        stderr = StringIO()
        rejection = HTTPError(
            "https://openrouter.ai", 401, "unauthorized", {}, BytesIO()
        )
        with (
            patch.object(
                sys,
                "argv",
                ["codepilot", "--model", "test-model", "Create a converter"],
            ),
            patch.dict(os.environ, {"OPENROUTER_API_KEY": "test-key"}),
            patch("coding_assistant.openrouter_client.urlopen", side_effect=rejection),
            redirect_stderr(stderr),
            self.assertRaises(SystemExit) as error,
        ):
            main()

        self.assertEqual(error.exception.code, 1)
        self.assertIn("HTTP 401", stderr.getvalue())

    def test_cli_creates_converter_and_reports_test_status(self) -> None:
        """Run the CLI against mocked model replies in a fresh workspace.
        Confirm file creation, test output, exit status and credential isolation.
        """
        source = """import os
import unittest

def km_to_miles(km):
    return km / 1.609344

class ConverterTests(unittest.TestCase):
    def test_conversion(self):
        self.assertNotIn("OPENROUTER_API_KEY", os.environ)
        self.assertAlmostEqual(km_to_miles(1.609344), EXPECTED)
"""
        for expected, status in ((1, 0), (2, 1)):
            with self.subTest(status=status), TemporaryDirectory() as directory:
                contents = source.replace("EXPECTED", str(expected))
                responses = (
                    self.tool_response(
                        "write_file", {"path": "converter.py", "content": contents}
                    ),
                    self.tool_response("run_tests", {"path": "converter.py"}),
                    self.completion(content="Created the converter."),
                )
                stdout = StringIO()
                argv = [
                    "codepilot",
                    "--model",
                    "test-model",
                    "--workspace",
                    directory,
                    "Create a kilometers-to-miles converter.",
                ]
                with (
                    patch.object(sys, "argv", argv),
                    patch.dict(os.environ, {"OPENROUTER_API_KEY": "test-key"}),
                    patch(
                        "coding_assistant.openrouter_client.urlopen",
                        side_effect=responses,
                    ) as send,
                    redirect_stdout(stdout),
                ):
                    self.assertEqual(main(), status)

                target = Path(directory) / "converter.py"
                self.assertEqual(list(Path(directory).iterdir()), [target])
                self.assertEqual(target.read_text(encoding="utf-8"), contents)
                self.assertEqual(send.call_count, 3)
                initial_request = send.call_args_list[0].args[0]
                self.assertEqual(
                    initial_request.get_header("Authorization"), "Bearer test-key"
                )
                final_request = json.loads(send.call_args.args[0].data)
                test_result = json.loads(final_request["messages"][-1]["content"])
                self.assertEqual(test_result["returncode"], status)
                output = stdout.getvalue()
                self.assertIn("Created the converter.", output)
                self.assertIn(f"Unit test run 1 (exit code {status})", output)
                self.assertIn("Ran 1 test", output)
                if status:
                    self.assertIn("AssertionError: 1.0 != 2", output)
                else:
                    self.assertIn("OK", output)

    def test_cli_displays_proposed_diff_before_the_final_response(self) -> None:
        """Run diff preview mode using a mocked model and a real workspace.
        Check that the CLI prints the approved format and preserves the file.
        """
        original = b"KM_TO_MI = 0.621371\n"
        diff = (
            "--- a/converter.py\n"
            "+++ b/converter.py\n"
            "@@ -1 +1 @@\n"
            "-KM_TO_MI = 0.621371\n"
            "+KM_TO_MI = 1 / 1.609344"
        )
        preview = f"Proposed changes for converter.py\n{diff}\n"
        stdout = StringIO()

        def responses():
            """Return read and preview requests before the final summary.
            Verify that the preview is visible when the model receives the result.
            """
            yield self.tool_response("read_file", {"path": "converter.py"})
            yield self.tool_response(
                "propose_diff", {"path": "converter.py", "diff": diff}
            )
            self.assertEqual(stdout.getvalue(), preview)
            yield self.completion(content="Proposed a more precise conversion.")

        with TemporaryDirectory() as directory:
            target = Path(directory) / "converter.py"
            target.write_bytes(original)
            argv = [
                "codepilot",
                "--model",
                "test-model",
                "--workspace",
                directory,
                "--edit-mode",
                "diff",
                "Correct the conversion factor.",
            ]
            with (
                patch.object(sys, "argv", argv),
                patch.dict(os.environ, {"OPENROUTER_API_KEY": "test-key"}),
                patch(
                    "coding_assistant.openrouter_client.urlopen",
                    side_effect=responses(),
                ),
                redirect_stdout(stdout),
            ):
                self.assertEqual(main(), 0)
            self.assertEqual(target.read_bytes(), original)

        self.assertEqual(
            stdout.getvalue(), preview + "Proposed a more precise conversion.\n"
        )

    def tool_response(self, name: str, arguments: dict[str, str]) -> BytesIO:
        """Build an OpenRouter reply requesting one workspace tool.
        Use the tool name to give each fixture call a distinct ID.
        """
        call = {
            "id": f"call-{name}",
            "type": "function",
            "function": {"name": name, "arguments": json.dumps(arguments)},
        }
        return self.completion(content=None, tool_calls=[call])

    def completion(self, **message: object) -> BytesIO:
        """Encode a mock OpenRouter assistant message.
        Return an in-memory HTTP response body.
        """
        payload = {"choices": [{"message": {"role": "assistant", **message}}]}
        return BytesIO(json.dumps(payload).encode("utf-8"))
