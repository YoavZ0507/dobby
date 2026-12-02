import json
import os
import sys
import unittest
from collections.abc import Iterator
from contextlib import redirect_stderr, redirect_stdout
from io import BytesIO, StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import ANY, patch
from urllib.error import HTTPError
from urllib.request import Request

from coding_assistant.cli import main
from coding_assistant.harness import HarnessResult, RunSummary
from coding_assistant.suite_runner import SuiteResult


def setUpModule() -> None:
    """Disable real trace export for ordinary CLI tests.
    Restore the caller's environment after the module finishes.
    """
    tracing_environment = patch.dict(os.environ, {"RESPAN_API_KEY": ""})
    tracing_environment.start()
    unittest.addModuleCleanup(tracing_environment.stop)


class CliFormatTests(unittest.TestCase):
    def assert_usage_error(self, arguments: list[str], expected_error: str) -> None:
        stdout = StringIO()
        stderr = StringIO()

        with (
            patch.object(sys, "argv", ["dobby", *arguments]),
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
        test_suite: Path | None = None,
    ) -> None:
        """Capture the harness request built from accepted CLI arguments.
        Verify the harness arguments and any selected test suite reported by the CLI.
        """
        stdout = StringIO()
        with (
            patch.object(sys, "argv", ["dobby", *arguments]),
            patch.dict(os.environ, {"OPENROUTER_API_KEY": "test-key"}),
            patch("coding_assistant.cli.Workspace") as make_workspace,
            patch("coding_assistant.cli.OpenRouterClient") as make_client,
            patch("coding_assistant.cli.perf_counter", side_effect=[10.0, 11.0]),
            patch(
                "coding_assistant.cli.run_harness",
                return_value=HarnessResult(
                    "Request completed.",
                    (),
                    RunSummary(10, 1, "Model returned a final response"),
                ),
            ) as run,
            redirect_stdout(stdout),
        ):
            make_client.return_value.usage_totals.return_value = (None, None)
            self.assertEqual(main(), 0)

        make_workspace.assert_called_once_with(workspace.resolve(), on_change=ANY)
        make_client.assert_called_once_with("test-key")
        run.assert_called_once_with(
            make_workspace.return_value,
            model,
            prompt,
            make_client.return_value,
            max_turns=10,
            on_diff_preview=None,
            on_diff_result=None,
            trace=None,
            run_suite=ANY if test_suite is not None else None,
            semantic_search=ANY,
        )
        suite_line = (
            f"Test suite: {test_suite.resolve()}\n" if test_suite is not None else ""
        )
        self.assertEqual(
            stdout.getvalue(),
            suite_line + "Request completed.\n\nRun summary\n  Model call limit: 10\n"
            "  Model calls made: 1\n  Stop reason: Model returned a final response\n"
            "\nRun metrics\n  Output tokens: unavailable\n"
            "  Elapsed time: 1.00 s\n  Cost: unavailable\n",
        )

    def test_rejects_missing_model(self) -> None:
        self.assert_usage_error(["Create a converter"], "required: --model")

    def test_selects_a_different_suite_for_each_program(self) -> None:
        """Select separate workspaces and test directories for two programs.
        Verify that each command reports the directory selected by the developer.
        """
        with TemporaryDirectory() as directory:
            root = Path(directory)
            for program in ("converter", "calculator"):
                with self.subTest(program=program):
                    workspace = root / program
                    suite = root / "verification" / program
                    workspace.mkdir()
                    suite.mkdir(parents=True)
                    self.assert_request(
                        [
                            "--model",
                            "test-model",
                            "--workspace",
                            str(workspace),
                            "--test-suite",
                            str(suite),
                            "Read the program.",
                        ],
                        model="test-model",
                        workspace=workspace,
                        prompt="Read the program.",
                        test_suite=suite,
                    )

    def test_rejects_invalid_test_suite_directories(self) -> None:
        """Pass a missing directory, a file, and an empty suite path.
        Check that argparse rejects each selection as a usage error.
        """
        with TemporaryDirectory() as directory:
            suite_file = Path(directory) / "converter_suite.py"
            suite_file.touch()
            for invalid in (str(Path(directory) / "missing"), str(suite_file), ""):
                with self.subTest(invalid=invalid):
                    self.assert_usage_error(
                        [
                            "--model",
                            "test-model",
                            "--test-suite",
                            invalid,
                            "Read the program.",
                        ],
                        "expected an existing test suite directory",
                    )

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

    def test_rejects_invalid_model_call_limits(self) -> None:
        """Pass invalid limits at the CLI entry point.
        Verify that nonpositive and noninteger values produce usage errors.
        """
        for value, error in (
            ("0", "--max-model-calls must be a positive integer"),
            ("-1", "--max-model-calls must be a positive integer"),
            ("1.5", "argument --max-model-calls: invalid int value"),
        ):
            with self.subTest(value=value):
                self.assert_usage_error(
                    ["--model", "test-model", "--max-model-calls", value, "Read a file."],
                    error,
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
    def test_code_chat_replaces_a_read_file_and_reruns_the_selected_test_file(self) -> None:
        """Select one test file and then approve a complete file replacement.
        Verify both test runs target the same file and the report reflects the replacement.
        """
        with TemporaryDirectory() as directory:
            workspace = Path(directory)
            target = workspace / "converter.py"
            target.write_bytes(b"value = 1\n")
            (workspace / "test_converter.py").touch()
            responses = [
                self.tool_response("run_tests", {"path": "test_converter.py"}),
                self.tool_response("read_file", {"path": "converter.py"}),
                self.tool_response("write_file", {
                    "path": "converter.py", "overwrite": True, "content": "value = 2\n",
                }),
                self.completion(content="Finished."),
            ]
            answers = iter([
                "/code Replace converter.py and verify it with test_converter.py.",
                directory, "", "", "yes", "/exit",
            ])
            observed = []

            def test_file(root: Path, path: str) -> SuiteResult:
                """Observe the version under test each time the runner is invoked.
                Return a successful controlled result for the selected test file.
                """
                observed.append((root / "converter.py").read_bytes())
                self.assertEqual(path, "test_converter.py")
                return SuiteResult(("docker", "run"), 30, 0, passed=1, failed=0)

            def read(prompt: str) -> str:
                """Verify the actual file remains original until confirmation.
                Return the next answer in the scripted interaction.
                """
                if prompt.startswith("Replace this file?"):
                    self.assertEqual(target.read_bytes(), b"value = 1\n")
                return next(answers)

            with (
                patch.object(sys, "argv", ["dobby"]),
                patch.dict(os.environ, {"OPENROUTER_API_KEY": "test-key"}),
                patch("coding_assistant.document_cli.search_folders", return_value=(workspace,)),
                patch("coding_assistant.openrouter_client.urlopen", side_effect=responses) as model,
                patch("coding_assistant.harness.run_test_file", side_effect=test_file),
                patch("builtins.input", side_effect=read),
                redirect_stdout(StringIO()) as stdout,
            ):
                self.assertEqual(main(), 0)
            self.assertEqual(observed, [b"value = 1\n", b"value = 2\n"])
            self.assertIn("Proposed full replacement", stdout.getvalue())
            self.assertIn("Last test run: 1 passed, 0 failed.", stdout.getvalue())
            request = json.loads(model.call_args.args[0].data)
            self.assertEqual(json.loads(request["messages"][-1]["content"])["tests"]["returncode"], 0)

    def test_code_chat_creates_a_new_file_only_after_approval(self) -> None:
        """Start a code request inline and discover an initially empty workspace.
        Preview its new-file contents and respect approval or refusal.
        """
        for answer in ("yes", "no"):
            with self.subTest(answer=answer), TemporaryDirectory() as directory:
                workspace = Path(directory)
                target = workspace / "hello.py"
                content = 'print("Hello, world!")\n'
                replies = [
                    self.tool_response("list_files", {}),
                    self.tool_response("create_file", {"path": "hello.py", "content": content}),
                    self.completion(content="Done."),
                ]
                responses = iter([
                    "/code I want to create hello.py that prints Hello World.",
                    directory, "", "", answer, "/exit",
                ])

                def read(
                    prompt: str, *, target: Path = target, content: str = content, responses: Iterator[str] = responses,
                ) -> str:
                    """Script workspace setup and verify creation has not occurred yet.
                    Confirm the proposed contents are visible before answering.
                    """
                    if prompt.startswith("Create this file?"):
                        self.assertFalse(target.exists())
                        self.assertIn(content, stdout.getvalue())
                    return next(responses)

                with (
                    patch.object(sys, "argv", ["dobby"]),
                    patch.dict(os.environ, {"OPENROUTER_API_KEY": "test-key"}),
                    patch("coding_assistant.document_cli.search_folders", return_value=(workspace,)),
                    patch("coding_assistant.openrouter_client.urlopen", side_effect=replies) as model,
                    patch("builtins.input", side_effect=read),
                    redirect_stdout(StringIO()) as stdout,
                ):
                    self.assertEqual(main(), 0)
                if answer == "yes":
                    self.assertEqual(target.read_text(encoding="utf-8"), content)
                    self.assertIn("Created: 'hello.py'", stdout.getvalue())
                    self.assertIn("Verification: unverified (no test file or suite ran).", stdout.getvalue())
                else:
                    self.assertFalse(target.exists())
                    self.assertIn("User declined the change", stdout.getvalue())
                requests = [json.loads(call.args[0].data) for call in model.call_args_list]
                self.assertNotIn("create_file", {tool["function"]["name"] for tool in requests[0]["tools"]})
                self.assertIn("create_file", {tool["function"]["name"] for tool in requests[1]["tools"]})

    def test_code_chat_applies_an_approved_patch_and_returns_to_document_chat(self) -> None:
        """Enter code mode from the startup hint and execute a verified edit.
        Reenter code mode with the same settings and ask a read-only question.
        """
        with TemporaryDirectory() as directory:
            root = Path(directory)
            workspace, suite = root / "project", root / "tests"
            workspace.mkdir()
            suite.mkdir()
            target = workspace / "converter.py"
            target.write_text("value = 1\n", encoding="utf-8")
            (suite / "test_converter.py").write_text("# Test fixture\n", encoding="utf-8")
            diff = "--- a/converter.py\n+++ b/converter.py\n@@ -1 +1 @@\n-value = 1\n+value = 2\n"
            replies = [
                self.tool_response("search_lines", {"query": "value"}),
                self.tool_response("read_file", {"path": "converter.py"}),
                self.tool_response("propose_diff", {"path": "converter.py", "diff": diff}),
                self.completion(content="Edited the converter."),
                self.tool_response("read_file", {"path": "converter.py"}),
                self.completion(content="The converter value is 2."),
            ]
            with (
                patch.object(sys, "argv", ["dobby"]),
                patch.dict(os.environ, {"OPENROUTER_API_KEY": "test-key"}),
                patch("coding_assistant.document_cli.search_folders", return_value=(workspace,)),
                patch("coding_assistant.openrouter_client.urlopen", side_effect=replies) as model,
                patch(
                    "coding_assistant.cli.run_test_suite",
                    return_value=SuiteResult(("docker", "run"), 30, 0, passed=6, failed=0),
                ) as run_suite,
                patch("builtins.input", side_effect=[
                    "/code", str(workspace), "", str(suite),
                    "Change the converter value.", "yes", "Show me what changed.",
                    "/docs", "/code", "Where is the value set?", "/exit",
                ]),
                redirect_stdout(StringIO()) as stdout,
            ):
                self.assertEqual(main(), 0)
            output = stdout.getvalue()
            self.assertIn("Type /code to enter code mode.", output)
            self.assertIn("search_lines returned 1 results.", output)
            self.assertIn("Last test run: 6 passed, 0 failed.", output)
            self.assertIn("Document mode.", output)
            self.assertIn("The converter value is 2.", output)
            self.assertEqual(target.read_bytes(), b"value = 2\n")
            run_suite.assert_called_once()
            self.assertEqual(model.call_count, 6)
            first, _, third, *_ = [json.loads(call.args[0].data) for call in model.call_args_list]
            self.assertEqual(first["model"], "nvidia/nemotron-3.5-lightning:free")
            self.assertNotIn("propose_diff", {tool["function"]["name"] for tool in first["tools"]})
            self.assertIn("propose_diff", {tool["function"]["name"] for tool in third["tools"]})

    def test_code_chat_retries_and_rejects_unsupported_success_claims(self) -> None:
        """Return a premature success claim twice without calling tools.
        Verify code chat reports the missing work and stays open.
        """
        with (
            TemporaryDirectory() as directory,
            patch.object(sys, "argv", ["dobby"]),
            patch.dict(os.environ, {"OPENROUTER_API_KEY": "test-key"}),
            patch("coding_assistant.document_cli.search_folders", return_value=()),
            patch(
                "coding_assistant.openrouter_client.urlopen",
                side_effect=[self.completion(content="Done. Tests passed.") for _ in range(2)],
            ) as model,
            patch("builtins.input", side_effect=[
                "/code", directory, "test-model", "", "Fix the converter.", "/docs", "/exit",
            ]),
            redirect_stdout(StringIO()) as stdout,
            redirect_stderr(StringIO()) as stderr,
        ):
            self.assertEqual(main(), 0)
            self.assertEqual(list(Path(directory).iterdir()), [])
        self.assertEqual(model.call_count, 2)
        retry = json.loads(model.call_args.args[0].data)
        self.assertIn("Read the relevant code", retry["messages"][-1]["content"])
        test_tool = next(tool["function"] for tool in retry["tools"] if tool["function"]["name"] == "run_tests")
        self.assertEqual(test_tool["parameters"]["required"], ["path"])
        self.assertIn("Couldn't inspect the code. No files were changed.", stderr.getvalue())
        self.assertNotIn("Tests passed.", stdout.getvalue())
        self.assertIn("Document mode.", stdout.getvalue())

    def test_missing_api_key_stops_before_the_model_request(self) -> None:
        """Run a valid command without the API key.
        Confirm it exits with a credential error before contacting OpenRouter.
        """
        stderr = StringIO()
        with (
            patch.object(
                sys,
                "argv",
                ["dobby", "--model", "test-model", "Create a converter"],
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
        stdout = StringIO()
        rejection = HTTPError(
            "https://openrouter.ai", 401, "unauthorized", {}, BytesIO()
        )
        with (
            patch.object(
                sys,
                "argv",
                ["dobby", "--model", "test-model", "Create a converter"],
            ),
            patch.dict(os.environ, {"OPENROUTER_API_KEY": "test-key"}),
            patch("coding_assistant.cli.perf_counter", side_effect=[5.0, 7.5]),
            patch("coding_assistant.openrouter_client.urlopen", side_effect=rejection),
            redirect_stderr(stderr),
            redirect_stdout(stdout),
            self.assertRaises(SystemExit) as error,
        ):
            main()

        self.assertEqual(error.exception.code, 1)
        self.assertIn("HTTP 401", stderr.getvalue())
        self.assertEqual(
            stdout.getvalue(),
            "\nRun summary\n  Model call limit: 10\n  Model calls made: 1\n"
            "  Stop reason: OpenRouter rejected the request (HTTP 401)\n"
            "\nRun metrics\n  Output tokens: unavailable\n"
            "  Elapsed time: 2.50 s\n  Cost: unavailable\n",
        )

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
                        "write_file",
                        {"path": "converter.py", "content": contents},
                        usage={"completion_tokens": 300, "cost": 0.0012},
                    ),
                    self.tool_response(
                        "run_tests",
                        {"path": "converter.py"},
                        usage={"completion_tokens": 100, "cost": 0.0003},
                    ),
                    self.completion(
                        content="Created the converter.",
                        usage={"completion_tokens": 50, "cost": 0.0001},
                    ),
                )
                stdout = StringIO()
                argv = [
                    "dobby",
                    "--model",
                    "test-model",
                    "--workspace",
                    directory,
                    "--show-changes",
                    "Create a kilometers-to-miles converter.",
                ]
                with (
                    patch.object(sys, "argv", argv),
                    patch.dict(os.environ, {"OPENROUTER_API_KEY": "test-key"}),
                    patch(
                        "coding_assistant.cli.perf_counter", side_effect=[10.0, 14.27]
                    ),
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
                self.assertIn(f"Last test run: exit code {status}.", output)
                self.assertIn("Ran 1 test", output)
                self.assertIn(
                    "Run summary\n  Model call limit: 10\n  Model calls made: 3\n"
                    "  Stop reason: Model returned a final response\n\nRun metrics\n",
                    output,
                )
                self.assertTrue(
                    output.split("\nChanges applied in this run\n", 1)[0].endswith(
                        "Run metrics\n  Output tokens: 450\n"
                        "  Elapsed time: 4.27 s\n  Cost: $0.0016\n"
                    )
                )
                if status:
                    self.assertIn("AssertionError: 1.0 != 2", output)
                else:
                    self.assertIn("OK", output)

    def test_cli_previews_the_diff_then_obeys_the_users_decision(self) -> None:
        """Propose a patch in a real workspace with mocked model and user replies.
        Check that only explicit approval changes the file and reports success.
        """
        original = b"KM_TO_MI = 0.621371\n"
        updated = b"KM_TO_MI = 1 / 1.609344\n"
        diff = (
            "--- a/converter.py\n"
            "+++ b/converter.py\n"
            "@@ -1 +1 @@\n"
            "-KM_TO_MI = 0.621371\n"
            "+KM_TO_MI = 1 / 1.609344"
        )
        preview = f"Proposed changes for converter.py\n{diff}\n"
        for answer, status, expected, outcome in (
            ("yes", 0, updated, "Applied changes to converter.py"),
            ("", 1, original, "Diff not applied. User declined the change."),
        ):
            with self.subTest(answer=answer), TemporaryDirectory() as directory:
                target = Path(directory) / "converter.py"
                target.write_bytes(original)
                stdout = StringIO()
                argv = [
                    "dobby",
                    "--model",
                    "test-model",
                    "--workspace",
                    directory,
                    "--edit-mode",
                    "diff",
                    "Correct the conversion factor.",
                ]

                def confirm(
                    question: str,
                    *,
                    stdout: StringIO = stdout,
                    target: Path = target,
                    answer: str = answer,
                ) -> str:
                    """Answer while the preview is visible and the file is intact.
                    Verify that the CLI asks for explicit approval.
                    """
                    self.assertEqual(stdout.getvalue(), preview)
                    self.assertEqual(target.read_bytes(), original)
                    self.assertEqual(question, "Apply these changes? [y/N] ")
                    return answer

                responses = (
                    self.tool_response(
                        "read_file",
                        {"path": "converter.py"},
                        usage={"completion_tokens": 101, "cost": 0},
                    ),
                    self.tool_response(
                        "propose_diff",
                        {"path": "converter.py", "diff": diff},
                        usage={"completion_tokens": 507, "cost": 0},
                    ),
                    self.completion(
                        content="Finished.", usage={"completion_tokens": 234, "cost": 0}
                    ),
                )
                with (
                    patch.object(sys, "argv", argv),
                    patch.dict(os.environ, {"OPENROUTER_API_KEY": "test-key"}),
                    patch("coding_assistant.cli.perf_counter", side_effect=[2.0, 6.27]),
                    patch(
                        "coding_assistant.openrouter_client.urlopen",
                        side_effect=responses,
                    ) as send,
                    patch("builtins.input", side_effect=confirm) as confirm_input,
                    redirect_stdout(stdout),
                ):
                    self.assertEqual(main(), status)

                confirm_input.assert_called_once()
                if status == 0:
                    self.assertEqual(send.call_count, 3)
                    tool_result = json.loads(send.call_args.args[0].data)["messages"][-1]
                    self.assertIs(json.loads(tool_result["content"])["applied"], True)
                else:
                    self.assertEqual(send.call_count, 2)
                final_response, calls_made, reason, tokens = (
                    ("Finished.\n", 3, "Model returned a final response", 842)
                    if status == 0
                    else ("", 2, "User declined the change", 608)
                )
                self.assertEqual(target.read_bytes(), expected)
                self.assertEqual(
                    stdout.getvalue(),
                    preview
                    + f"{outcome}\n{final_response}\nRun summary\n  Model call limit: 10\n"
                    f"  Model calls made: {calls_made}\n  Stop reason: {reason}\n"
                    f"\nRun metrics\n  Output tokens: {tokens}\n"
                    "  Elapsed time: 4.27 s\n  Cost: $0.00\n",
                )

    def test_show_changes_combines_applied_patches_and_omits_declined_patch(self) -> None:
        """Apply two patches to an already edited file before declining a third.
        Show the original-to-final diff even when the run stops on the declined patch.
        """
        with TemporaryDirectory() as directory:
            target = Path(directory) / "converter.py"
            target.write_text("# My local edit\nvalue = 1\n", encoding="utf-8")
            responses = []
            for before, after in ((1, 2), (2, 3), (3, 4)):
                diff = f"--- a/converter.py\n+++ b/converter.py\n@@ -2 +2 @@\n-value = {before}\n+value = {after}\n"
                responses.extend((
                    self.tool_response("read_file", {"path": "converter.py"}),
                    self.tool_response("propose_diff", {"path": "converter.py", "diff": diff}),
                ))
            argv = [
                "dobby", "--model", "test-model", "--workspace", directory,
                "--edit-mode", "diff", "--show-changes", "Update the value.",
            ]
            with (
                patch.object(sys, "argv", argv),
                patch.dict(os.environ, {"OPENROUTER_API_KEY": "test-key"}),
                patch("coding_assistant.openrouter_client.urlopen", side_effect=responses),
                patch("builtins.input", side_effect=["yes", "yes", "no"]),
                redirect_stdout(StringIO()) as stdout,
            ):
                self.assertEqual(main(), 1)
            self.assertEqual(target.read_text(encoding="utf-8"), "# My local edit\nvalue = 3\n")
            report = stdout.getvalue().split("Changes applied in this run\n", 1)[1]
            self.assertIn("Modified: 'converter.py'", report)
            self.assertIn("-value = 1\n+value = 3\n", report)
            self.assertNotIn("+# My local edit", report)
            self.assertNotIn("value = 2", report)
            self.assertNotIn("value = 4", report)
            self.assertIn("Last test run: no tests ran.", report)

    def test_show_changes_reports_created_file_after_call_limit(self) -> None:
        """Stop the run after a full-file write and before the next model call.
        Report the created file and the real diff despite the failed run.
        """
        with TemporaryDirectory() as directory:
            argv = [
                "dobby", "--model", "test-model", "--workspace", directory,
                "--show-changes", "--max-model-calls", "1", "Create a file.",
            ]
            reply = self.tool_response("write_file", {"path": "demo.py", "content": "value = 1\n"})
            with (
                patch.object(sys, "argv", argv),
                patch.dict(os.environ, {"OPENROUTER_API_KEY": "test-key"}),
                patch("coding_assistant.openrouter_client.urlopen", return_value=reply),
                redirect_stdout(StringIO()) as stdout,
                redirect_stderr(StringIO()),
                self.assertRaises(SystemExit) as stopped,
            ):
                main()
            self.assertEqual(stopped.exception.code, 1)
            self.assertEqual((Path(directory) / "demo.py").read_text(encoding="utf-8"), "value = 1\n")
            self.assertIn("Stop reason: Model call limit reached", stdout.getvalue())
            report = stdout.getvalue().split("Changes applied in this run\n", 1)[1]
            self.assertIn("Created: 'demo.py'", report)
            self.assertIn("--- /dev/null\n+++ after/demo.py\n", report)
            self.assertIn("+value = 1\n", report)

    def test_cli_explains_why_a_patch_was_rejected_before_approval(self) -> None:
        """Send a patch whose context does not match the target file.
        Verify rejection before approval and show the raw patch only in debug mode.
        """
        diff = "--- a/converter.py\n+++ b/converter.py\n@@ -1 +1 @@\n-wrong\n+new\n"
        with TemporaryDirectory() as directory:
            target = Path(directory) / "converter.py"
            target.write_bytes(b"original\n")
            base_args = [
                "dobby",
                "--model",
                "test-model",
                "--workspace",
                directory,
                "--edit-mode",
                "diff",
            ]
            for debug in (False, True):
                with self.subTest(debug=debug):
                    responses = (
                        self.tool_response("read_file", {"path": "converter.py"}),
                        self.tool_response("propose_diff", {"path": "converter.py", "diff": diff}),
                        self.completion(content="Finished."),
                    )
                    options = ["--debug-diffs"] if debug else []
                    stderr = StringIO()
                    with (
                        patch.object(sys, "argv", [*base_args, *options, "Make a change."]),
                        patch.dict(os.environ, {"OPENROUTER_API_KEY": "test-key"}),
                        patch(
                            "coding_assistant.openrouter_client.urlopen", side_effect=responses
                        ),
                        patch("builtins.input", return_value="y") as confirm,
                        redirect_stdout(StringIO()),
                        redirect_stderr(stderr),
                    ):
                        self.assertEqual(main(), 1)
                    self.assertEqual(target.read_bytes(), b"original\n")
                    confirm.assert_not_called()
                    output = stderr.getvalue()
                    self.assertIn("Diff not applied.", output)
                    self.assertIn("patch does not apply", output)
                    self.assertEqual(f"Rejected diff for 'converter.py' (escaped): {diff!r}" in output, debug)

    def test_cli_reports_when_the_model_call_limit_is_reached(self) -> None:
        """Keep asking for a workspace tool until the harness reaches its limit.
        Verify default and explicit limits, call counts, and failure exit status.
        """
        with TemporaryDirectory() as directory:
            for options, limit in (([], 10), (["--max-model-calls", "15"], 15)):
                with self.subTest(limit=limit):
                    stdout = StringIO()
                    responses = [
                        self.tool_response("read_file", {"path": "missing.py"})
                        for _ in range(limit)
                    ]
                    argv = [
                        "dobby", "--model", "test-model", "--workspace", directory,
                        *options, "Read a file.",
                    ]
                    with (
                        patch.object(sys, "argv", argv),
                        patch.dict(os.environ, {"OPENROUTER_API_KEY": "test-key"}),
                        patch(
                            "coding_assistant.openrouter_client.urlopen", side_effect=responses
                        ) as send,
                        redirect_stdout(stdout),
                        redirect_stderr(StringIO()),
                        self.assertRaises(SystemExit) as error,
                    ):
                        main()

                    self.assertEqual(error.exception.code, 1)
                    self.assertEqual(send.call_count, limit)
                    self.assertIn(
                        f"Run summary\n  Model call limit: {limit}\n  Model calls made: {limit}\n"
                        "  Stop reason: Model call limit reached\n\nRun metrics\n",
                        stdout.getvalue(),
                    )

    def test_agent_reports_unverified_edits_and_uses_the_frozen_suite(self) -> None:
        """Return a failed-to-start test run after a model edit.
        Verify that the original test snapshot is used and success is withheld.
        """
        responses = (
            self.tool_response(
                "write_file", {"path": "program.py", "content": "value = 1\n"}
            ),
            self.completion(content="Verified successfully."),
        )
        stdout = StringIO()
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            workspace, suite = root / "program", root / "tests"
            workspace.mkdir()
            suite.mkdir()
            test_file = suite / "example_suite.py"
            test_file.write_text("# original\n", encoding="utf-8")

            def verify(program: Path, snapshot: Path) -> SuiteResult:
                """Change the original fixture and inspect the saved suite.
                Simulate a container failure for the frozen suite.
                """
                self.assertEqual(program, workspace)
                test_file.write_text("# changed externally\n", encoding="utf-8")
                self.assertEqual(
                    (snapshot / test_file.name).read_text(encoding="utf-8"),
                    "# original\n",
                )
                return SuiteResult(
                    ("docker", "run"), 30, unverified_reason="Test command timed out."
                )

            argv = [
                "dobby",
                "--model",
                "test-model",
                "--workspace",
                str(workspace),
                "--test-suite",
                str(suite),
                "Edit the program.",
            ]
            with (
                patch.object(sys, "argv", argv),
                patch.dict(os.environ, {"OPENROUTER_API_KEY": "test-key"}),
                patch(
                    "coding_assistant.openrouter_client.urlopen", side_effect=responses
                ) as send,
                patch("coding_assistant.cli.run_test_suite", side_effect=verify) as run,
                redirect_stdout(stdout),
            ):
                self.assertEqual(main(), 1)
            run.assert_called_once()
            message = json.loads(send.call_args.args[0].data)["messages"][-1]
            report = json.loads(message["content"])["tests"]
            self.assertIsNone(report["returncode"])
            self.assertEqual(report["unverified_reason"], "Test command timed out.")

        self.assertIn("Verification: unverified.", stdout.getvalue())
        self.assertIn("Unverified: Test command timed out.", stdout.getvalue())
        self.assertNotIn("Verified successfully.", stdout.getvalue())

    def test_model_finds_and_reads_code_through_semantic_search(self) -> None:
        """Ask a scripted model to search for code and read the returned range.
        Use fake embeddings and verify the real CLI, harness and index interact.
        """
        query = "Where do we convert miles to kilometers?"
        code = "def convert(miles):\n    return miles * 1.609344"
        distractor = "def title():\n    return 'Distance'"
        with TemporaryDirectory() as directory:
            (Path(directory) / "distance.py").write_text(
                f"# Conversions\n\n{code}\n\n{distractor}\n", encoding="utf-8"
            )

            def reply(request: Request, **_kwargs: object) -> BytesIO:
                """Choose the next model action using the actual tool result.
                Verify that both tool replies are linked to their originating calls.
                """
                payload = json.loads(request.data)
                previous = payload["messages"][-1]
                if previous["role"] == "user":
                    self.assertIn("search_code", {tool["function"]["name"] for tool in payload["tools"]})
                    return self.tool_response("search_code", {"query": query})
                result = json.loads(previous["content"])
                if previous["tool_call_id"] == "call-search_code":
                    match = result["matches"][0]
                    self.assertEqual(
                        match,
                        {"name": "convert", "path": "distance.py", "start_line": 3, "end_line": 4},
                    )
                    return self.tool_response(
                        "read_lines", {key: match[key] for key in ("path", "start_line", "end_line")}
                    )
                self.assertEqual(previous["tool_call_id"], "call-read_lines")
                self.assertEqual("\n".join(line["text"] for line in result["lines"]), code)
                return self.completion(content="Found the conversion.")

            with (
                patch.object(sys, "argv", ["dobby", "--model", "test-model", "--workspace", directory, query]),
                patch.dict(os.environ, {"OPENROUTER_API_KEY": "test-key"}),
                patch("coding_assistant.openrouter_client.urlopen", side_effect=reply),
                patch("coding_assistant.cli.OllamaClient") as ollama,
                redirect_stdout(StringIO()) as stdout,
            ):
                embed = ollama.return_value.embed
                embed.side_effect = [[[1.0, 0.0], [0.0, 1.0]], [[1.0, 0.0]]]
                self.assertEqual(main(), 0)

            self.assertEqual([call.args[0] for call in embed.call_args_list], [[code, distractor], [query]])
            self.assertIn("Found the conversion.", stdout.getvalue())

    def tool_response(
        self,
        name: str,
        arguments: dict[str, object],
        *,
        usage: dict[str, int | float] | None = None,
    ) -> BytesIO:
        """Build an OpenRouter reply requesting one workspace tool.
        Use the tool name to give each fixture call a distinct ID.
        """
        call = {
            "id": f"call-{name}",
            "type": "function",
            "function": {"name": name, "arguments": json.dumps(arguments)},
        }
        return self.completion(content=None, tool_calls=[call], usage=usage)

    def completion(
        self, *, usage: dict[str, int | float] | None = None, **message: object
    ) -> BytesIO:
        """Encode a mock OpenRouter assistant message.
        Return an in-memory HTTP response body.
        """
        payload: dict[str, object] = {
            "choices": [{"message": {"role": "assistant", **message}}]
        }
        if usage is not None:
            payload["usage"] = usage
        return BytesIO(json.dumps(payload).encode("utf-8"))
