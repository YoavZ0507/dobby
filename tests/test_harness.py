import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

from coding_assistant.harness import (
    Message,
    ToolCall,
    ToolDefinition,
    _run_tool,
    run_harness,
)
from coding_assistant.suite_runner import SuiteResult
from coding_assistant.workspace import Workspace

DEMO_SOURCE = """import unittest

def km_to_miles(km):
    return km / 1.609344

class ConverterTests(unittest.TestCase):
    def test_km_to_miles(self):
        self.assertEqual(km_to_miles(1.609344), 1)
"""


class ScriptedModel:
    def __init__(self, *replies: Message) -> None:
        """Set up a sequence of canned model replies.
        Keep a record of the requests for test assertions.
        """
        self.replies = iter(replies)
        self.requests: list[
            tuple[str, tuple[Message, ...], tuple[ToolDefinition, ...]]
        ] = []

    def __call__(
        self,
        model_id: str,
        messages: tuple[Message, ...],
        tools: tuple[ToolDefinition, ...],
    ) -> Message:
        """Record the model ID, conversation and tools.
        Return the next reply in the script.
        """
        self.requests.append((model_id, messages, tools))
        return next(self.replies)


class HarnessTests(unittest.TestCase):
    def setUp(self) -> None:
        """Create an empty temporary workspace.
        Schedule cleanup after the test finishes.
        """
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.workspace = Workspace(self.root)

    def test_suite_runs_after_each_edit_and_failure_reaches_the_model(self) -> None:
        """Make an edit fail and have the model try to finish prematurely.
        Verify the harness requests a repair and returns both automatic test results.
        """
        write = ToolCall(
            "first", "write_file", {"path": "program.py", "content": "bad\n"}
        )
        repair = ToolCall(
            "second",
            "write_file",
            {"path": "program.py", "content": "good\n", "overwrite": True},
        )
        model = ScriptedModel(
            Message("assistant", tool_calls=(write,)),
            Message("assistant", "The tests failed, so I am done."),
            Message("assistant", tool_calls=(repair,)),
            Message("assistant", "Fixed and verified."),
        )
        failed = SuiteResult(
            ("docker",), 30, 1, stderr="AssertionError: bad", passed=0, failed=1
        )
        passed = SuiteResult(("docker",), 30, 0, passed=1, failed=0)
        run_suite = Mock(side_effect=[failed, passed])

        result = run_harness(
            self.workspace, "test-model", "Fix the program.", model, run_suite=run_suite
        )

        self.assertEqual(run_suite.call_count, 2)
        self.assertEqual(result.test_runs, (failed, passed))
        self.assertEqual(self.workspace.read_file("program.py"), "good\n")
        self.assertEqual(result.summary.model_calls_made, 4)
        feedback = model.requests[2][1][-1]
        self.assertEqual(feedback.role, "user")
        self.assertIn("selected tests still fail", feedback.content)
        self.assertIn("read_file", feedback.content)
        for request, call_id, test in zip(
            (model.requests[1], model.requests[3]),
            ("first", "second"),
            (failed, passed),
        ):
            reply = request[1][-1]
            self.assertEqual(reply.tool_call_id, call_id)
            report = json.loads(reply.content)["tests"]
            self.assertEqual(report["returncode"], test.returncode)
            self.assertEqual(report["stderr"], test.stderr)
        test_tool = next(
            tool for tool in model.requests[0][2] if tool["name"] == "run_tests"
        )
        self.assertEqual(test_tool["parameters"]["properties"], {})

    def test_declined_repair_stops_pending_tools_and_model_calls(self) -> None:
        """Leave the initial applied edit failing and decline a later patch.
        Check that the harness respects the decision without requesting more calls.
        """
        self.workspace.write_file("program.py", "value = 1\n")
        read = ToolCall("first-read", "read_file", {"path": "program.py"})
        first = ToolCall(
            "first-edit",
            "propose_diff",
            {
                "path": "program.py",
                "diff": "--- a/program.py\n+++ b/program.py\n@@ -1 +1 @@\n-value = 1\n+value = 2\n",
            },
        )
        reread = ToolCall("second-read", "read_file", {"path": "program.py"})
        repair = ToolCall(
            "repair",
            "propose_diff",
            {
                "path": "program.py",
                "diff": "--- a/program.py\n+++ b/program.py\n@@ -1 +1 @@\n-value = 2\n+value = 3\n",
            },
        )
        model = ScriptedModel(
            *(
                Message("assistant", tool_calls=(call,))
                for call in (read, first, reread)
            ),
            Message("assistant", tool_calls=(repair, ToolCall("extra", "run_tests", {}))),
            Message("assistant", "Repair declined."),
        )
        failed = SuiteResult(("docker",), 30, 1, passed=0, failed=1)
        approval = Mock(side_effect=[True, False])
        run_suite = Mock(return_value=failed)

        result = run_harness(
            self.workspace,
            "test-model",
            "Fix the value.",
            model,
            on_diff_preview=approval,
            run_suite=run_suite,
        )

        self.assertEqual(result.summary.model_calls_made, 4)
        self.assertEqual(len(model.requests), 4)
        self.assertEqual(result.summary.stop_reason, "User declined the change")
        self.assertTrue(result.diff_declined)
        self.assertEqual(result.test_runs, (failed,))
        self.assertEqual(self.workspace.read_file("program.py"), "value = 2\n")
        run_suite.assert_called_once_with()

    def test_approved_diff_runs_the_suite_after_application(self) -> None:
        """Approve a one-line patch against a read snapshot.
        Verify that the suite observes the changed file exactly once.
        """
        self.workspace.write_file("program.py", "value = 1\n")
        patch_text = (
            "--- a/program.py\n+++ b/program.py\n@@ -1 +1 @@\n-value = 1\n+value = 2\n"
        )
        read = ToolCall("read", "read_file", {"path": "program.py"})
        propose = ToolCall(
            "patch", "propose_diff", {"path": "program.py", "diff": patch_text}
        )
        model = ScriptedModel(
            Message("assistant", tool_calls=(read,)),
            Message("assistant", tool_calls=(propose,)),
            Message("assistant", "Applied and verified."),
        )

        def verify() -> SuiteResult:
            """Inspect the program after the patch.
            Return a passing isolated-suite report.
            """
            self.assertEqual(self.workspace.read_file("program.py"), "value = 2\n")
            return SuiteResult(("docker",), 30, 0, passed=1, failed=0)

        runner = Mock(side_effect=verify)
        result = run_harness(
            self.workspace,
            "test-model",
            "Fix the value.",
            model,
            on_diff_preview=Mock(return_value=True),
            run_suite=runner,
        )

        runner.assert_called_once_with()
        self.assertTrue(result.diff_applied)
        self.assertEqual(
            json.loads(model.requests[-1][1][-1].content)["tests"]["returncode"], 0
        )

    def test_create_file_and_return_test_results(self) -> None:
        """Drive file creation and a test run through the model loop.
        Check that the model and harness caller each receive the appropriate results.
        """
        write = ToolCall(
            "call-write", "write_file", {"path": "converter.py", "content": DEMO_SOURCE}
        )
        test = ToolCall("call-test", "run_tests", {"path": "converter.py"})
        model = ScriptedModel(
            Message("assistant", tool_calls=(write,)),
            Message("assistant", tool_calls=(test,)),
            Message("assistant", "Created the converter and its tests passed."),
        )
        prompt = "Create a kilometers-to-miles converter."

        result = run_harness(self.workspace, "test-model", prompt, model)

        model_id, first_messages, tools = model.requests[0]
        self.assertEqual(model_id, "test-model")
        self.assertEqual(first_messages[-1], Message("user", prompt))
        self.assertEqual(
            {tool["name"] for tool in tools},
            {"list_files", "read_file", "read_lines", "search_lines", "write_file", "run_tests"},
        )
        write_reply = model.requests[1][1][-1]
        self.assertEqual(write_reply.tool_call_id, "call-write")
        self.assertEqual(
            json.loads(write_reply.content), {"path": "converter.py", "written": True}
        )
        test_reply = model.requests[2][1][-1]
        self.assertEqual(test_reply.tool_call_id, "call-test")
        self.assertEqual(json.loads(test_reply.content)["returncode"], 0)
        self.assertEqual(result.response, "Created the converter and its tests passed.")
        self.assertEqual(len(result.test_runs), 1)
        self.assertIn("Ran 1 test", result.test_runs[0].stderr)
        self.assertEqual(list(self.root.iterdir()), [self.root / "converter.py"])
        self.assertEqual(self.workspace.read_file("converter.py"), DEMO_SOURCE)

    def test_follow_up_reads_and_replaces_the_full_file(self) -> None:
        """Simulate a request to extend an existing converter.
        Verify that the model sees the original file and can explicitly replace it.
        """
        self.workspace.write_file("converter.py", DEMO_SOURCE)
        updated = (
            DEMO_SOURCE + "\ndef miles_to_km(miles):\n    return miles * 1.609344\n"
        )
        read = ToolCall("call-read", "read_file", {"path": "converter.py"})
        write = ToolCall(
            "call-update",
            "write_file",
            {"path": "converter.py", "content": updated, "overwrite": True},
        )
        model = ScriptedModel(
            Message("assistant", tool_calls=(read,)),
            Message("assistant", tool_calls=(write,)),
            Message("assistant", "Added the reverse conversion."),
        )

        run_harness(
            self.workspace, "test-model", "Add miles-to-kilometers conversion.", model
        )

        read_reply = model.requests[1][1][-1]
        self.assertEqual(read_reply.tool_call_id, "call-read")
        self.assertEqual(
            json.loads(read_reply.content),
            {"content": DEMO_SOURCE, "ends_with_newline": True},
        )
        self.assertEqual(self.workspace.read_file("converter.py"), updated)

    def test_read_tracks_the_exact_bytes_of_the_target_file(self) -> None:
        """Read a file and save its original bytes alongside the model's text.
        Check that only changes to the target differ from its saved version.
        """
        target = (self.root / "converter.py").resolve()
        original = b"# converter\r\n"
        target.write_bytes(original)
        file_versions: dict[Path, bytes] = {}
        read = ToolCall("call-read", "read_file", {"path": "converter.py"})

        self.assertEqual(
            _run_tool(self.workspace, read, [], file_versions),
            {"content": "# converter\n", "ends_with_newline": True},
        )
        self.assertEqual(file_versions, {target: original})

        (self.root / "other.py").write_bytes(b"# unrelated change\n")
        self.assertEqual(file_versions[target], target.read_bytes())

        target.write_bytes(b"# converter\n")
        self.assertNotEqual(file_versions[target], target.read_bytes())
        self.assertEqual(file_versions[target], original)

    def test_reread_updates_the_version_for_the_same_resolved_path(self) -> None:
        """Read a file again after it has changed on disk.
        Check that relative and absolute paths refer to the same saved version.
        """
        target = (self.root / "converter.py").resolve()
        target.write_bytes(b"first\n")
        file_versions: dict[Path, bytes] = {}
        read = ToolCall("call-read", "read_file", {"path": "converter.py"})
        _run_tool(self.workspace, read, [], file_versions)

        target.write_bytes(b"second\n")
        reread = ToolCall("call-reread", "read_file", {"path": str(target)})

        self.assertEqual(
            _run_tool(self.workspace, reread, [], file_versions),
            {"content": "second\n", "ends_with_newline": True},
        )
        self.assertEqual(file_versions, {target: b"second\n"})

    def test_failed_read_preserves_the_last_successful_version(self) -> None:
        """Try to reread a file whose new bytes cannot be decoded as UTF-8.
        Check that the original version remains available for comparison.
        """
        target = (self.root / "converter.py").resolve()
        target.write_bytes(b"valid\n")
        file_versions: dict[Path, bytes] = {}
        read = ToolCall("call-read", "read_file", {"path": "converter.py"})
        _run_tool(self.workspace, read, [], file_versions)

        target.write_bytes(b"\xff")
        with self.assertRaises(UnicodeDecodeError):
            _run_tool(self.workspace, read, [], file_versions)

        self.assertEqual(file_versions, {target: b"valid\n"})

    def test_proposed_diff_reaches_preview_receiver_without_editing_file(self) -> None:
        """Send an invalid diff and then a valid one for the same file.
        Verify only the valid proposal reaches the preview and neither edits the file.
        """
        target = self.root / "converter.py"
        target.write_bytes(b"KM_TO_MI = 0.621371\n")
        diff = (
            "--- a/converter.py\n"
            "+++ b/converter.py\n"
            "@@ -1 +1 @@\n"
            "-KM_TO_MI = 0.621371\n"
            "+KM_TO_MI = 1 / 1.609344\n"
        )
        read = ToolCall("read", "read_file", {"path": "converter.py"})
        malformed = ToolCall(
            "malformed",
            "propose_diff",
            {"path": "converter.py", "diff": diff.replace("@@ -1 +1 @@", "@@ -1 +1,2 @@")},
        )
        propose = ToolCall(
            "preview", "propose_diff", {"path": "converter.py", "diff": diff}
        )
        repeated = ToolCall("repeated", malformed.name, malformed.arguments)
        model = ScriptedModel(
            Message("assistant", tool_calls=(read,)),
            Message("assistant", tool_calls=(malformed,)),
            Message("assistant", tool_calls=(repeated,)),
            Message("assistant", tool_calls=(propose,)),
            Message("assistant", "Proposed a more precise conversion."),
        )
        preview = Mock()

        run_harness(
            self.workspace,
            "test-model",
            "Correct the factor.",
            model,
            on_diff_preview=preview,
        )

        self.assertEqual(
            {tool["name"] for tool in model.requests[0][2]},
            {"list_files", "read_file", "read_lines", "search_lines", "propose_diff"},
        )
        self.assertEqual(
            json.loads(model.requests[1][1][-1].content),
            {"content": "KM_TO_MI = 0.621371\n", "ends_with_newline": True},
        )
        preview.assert_called_once_with("converter.py", diff)
        error_reply = model.requests[2][1][-1]
        self.assertEqual(error_reply.tool_call_id, "malformed")
        error_result = json.loads(error_reply.content)
        self.assertEqual(error_result["path"], "converter.py")
        self.assertEqual(error_result["code"], "hunk_count_mismatch")
        self.assertEqual(error_result["diff_line"], 3)
        self.assertIn("Recount", error_result["next_action"])
        self.assertIn("Line 3: hunk header declares 1 old and 2 new lines", error_result["error"])
        self.assertIn("contains 1 old and 1 new lines", error_result["error"])
        self.assertNotIn("already rejected", error_result["error"])
        repeat_reply = model.requests[3][1][-1]
        self.assertEqual(repeat_reply.tool_call_id, "repeated")
        self.assertIn("This exact diff was already rejected", json.loads(repeat_reply.content)["error"])
        self.assertNotIn("rejected_diff", json.loads(repeat_reply.content))
        tool_reply = model.requests[4][1][-1]
        self.assertEqual(tool_reply.tool_call_id, "preview")
        self.assertEqual(
            json.loads(tool_reply.content), {"path": "converter.py", "previewed": True}
        )
        self.assertEqual(target.read_bytes(), b"KM_TO_MI = 0.621371\n")

    def test_list_files_tool_returns_paths_with_the_original_call_id(self) -> None:
        """Let a simulated model discover a file in each editing mode.
        Verify that the model receives relative paths in its tool result.
        """
        self.workspace.write_file("converter.py", "# example\n")
        listing = ToolCall("discover-1", "list_files", {})
        for preview in (None, Mock()):
            with self.subTest(diff_mode=preview is not None):
                model = ScriptedModel(
                    Message("assistant", tool_calls=(listing,)),
                    Message("assistant", "Found the converter."),
                )
                run_harness(
                    self.workspace,
                    "test-model",
                    "Find the converter.",
                    model,
                    on_diff_preview=preview,
                )
                tool_reply = model.requests[1][1][-1]
                self.assertEqual(tool_reply.tool_call_id, "discover-1")
                self.assertEqual(
                    json.loads(tool_reply.content), {"files": ["converter.py"]}
                )

    def test_search_lines_returns_matches_and_errors_with_the_original_call_ids(self) -> None:
        """Search from a scripted model and send an invalid search request.
        Verify that the harness pairs results and validation errors with their calls.
        """
        self.workspace.write_file("converter.py", "# converter\nvalue = 1\n")
        search = ToolCall("search", "search_lines", {"query": "value"})
        invalid = ToolCall("invalid", "search_lines", {"query": True})
        model = ScriptedModel(
            Message("assistant", tool_calls=(search, invalid)),
            Message("assistant", "Found the value."),
        )

        run_harness(self.workspace, "test-model", "Find the value.", model)

        match_reply, error_reply = model.requests[1][1][-2:]
        self.assertEqual(match_reply.tool_call_id, "search")
        self.assertEqual(
            json.loads(match_reply.content),
            {"matches": [{"path": "converter.py", "line_number": 2, "text": "value = 1"}]},
        )
        self.assertEqual(error_reply.tool_call_id, "invalid")
        self.assertEqual(json.loads(error_reply.content), {"error": "query must be a string"})

    def test_read_lines_returns_numbered_ranges_and_allows_an_approved_diff(self) -> None:
        """Read a partial file with a scripted model and apply a diff based on it.
        Verify line boundaries, call IDs, invalid arguments and workspace confinement.
        """
        path = "converter.py"
        self.workspace.write_file(path, "# converter\n\nvalue = 1\n")
        last_line = {"line_number": 3, "text": "value = 1"}
        metadata = {"path": path, "total_lines": 3, "ends_with_newline": True}
        invalid_range = {"error": "Line range must satisfy 1 <= start_line <= end_line"}
        requests = (
            (
                "range", path, 2, 10,
                {**metadata, "lines": [{"line_number": 2, "text": ""}, last_line]},
            ),
            ("single", path, 3, 3, {**metadata, "lines": [last_line]}),
            ("past-eof", path, 4, 5, {**metadata, "lines": []}),
            ("zero", path, 0, 2, invalid_range),
            ("reversed", path, 3, 2, invalid_range),
            ("bool", path, True, 2, {"error": "start_line must be an integer"}),
            (
                "outside", "../outside.py", 1, 2,
                {"error": "Path is outside the workspace (../outside.py)"},
            ),
        )
        calls = tuple(
            ToolCall(
                call_id, "read_lines", {"path": filename, "start_line": start, "end_line": end}
            )
            for call_id, filename, start, end, _ in requests
        )
        diff = (
            "--- a/converter.py\n"
            "+++ b/converter.py\n"
            "@@ -2,2 +2,2 @@\n"
            " \n"
            "-value = 1\n"
            "+value = 2\n"
        )
        patch = ToolCall("patch", "propose_diff", {"path": path, "diff": diff})
        model = ScriptedModel(
            Message("assistant", tool_calls=calls),
            Message("assistant", tool_calls=(patch,)),
            Message("assistant", "Updated the value."),
        )
        preview = Mock(return_value=True)

        result = run_harness(
            self.workspace, "test-model", "Set value to 2.", model, on_diff_preview=preview
        )

        replies = [message for message in model.requests[1][1] if message.role == "tool"]
        self.assertEqual(len(replies), len(requests))
        for reply, (call_id, _, _, _, expected) in zip(replies, requests, strict=True):
            with self.subTest(call_id=call_id):
                self.assertEqual(reply.tool_call_id, call_id)
                self.assertEqual(json.loads(reply.content), expected)
        preview.assert_called_once_with(path, diff)
        self.assertTrue(result.diff_applied)
        self.assertEqual(self.workspace.read_file(path), "# converter\n\nvalue = 2\n")

    def test_model_diff_repairs_unambiguous_format_before_approval(self) -> None:
        """Submit raw and recoverable unified diffs through a scripted model.
        Check the approved preview, persisted bytes and lack of a model retry.
        """
        path = "converter.py"
        target = self.root / path
        diff = "--- a/converter.py\n+++ b/converter.py\n@@ -1 +1 @@\n-value = 1\n+value = 2\n"
        for name, ending, proposed, previewed, new_line in (
            ("CRLF", b"\r\n", diff, diff, b"value = 2"),
            ("missing closer", b"\n", diff.replace("+1 @@", "+1"), diff, b"value = 2"),
            ("missing space", b"\n", diff.replace("+1 @@", "+1@@"), diff, b"value = 2"),
            ("escaped separators", b"\n", diff.replace("\n", r"\n"), diff, b"value = 2"),
            (
                "combined repairs", b"\r\n",
                diff.replace("+1 @@", "+1 @").replace("\n", r"\n"), diff, b"value = 2",
            ),
            (
                "literal escape in code", b"\n", diff.replace("value = 2", r'value = "\n"'),
                diff.replace("value = 2", r'value = "\n"'), rb'value = "\n"',
            ),
        ):
            with self.subTest(name=name):
                original = b"value = 1" + ending + b"other = 3" + ending
                target.write_bytes(original)
                read = ToolCall("read", "read_file", {"path": path})
                patch = ToolCall("patch", "propose_diff", {"path": path, "diff": proposed})
                model = ScriptedModel(
                    Message("assistant", tool_calls=(read,)),
                    Message("assistant", tool_calls=(patch,)),
                    Message("assistant", "Updated the value."),
                )

                def approve(_path: str, _patch: str, *, expected: bytes = original) -> bool:
                    """Check the target bytes while the validated patch is previewed.
                    Approve the patch after confirming it has not modified the target yet.
                    """
                    self.assertEqual(target.read_bytes(), expected)
                    return True

                preview = Mock(side_effect=approve)
                result = run_harness(
                    self.workspace, "stub", "Update the value.", model, on_diff_preview=preview,
                )

                self.assertEqual(len(model.requests), 3)
                self.assertEqual(
                    json.loads(model.requests[1][1][-1].content)["content"], "value = 1\nother = 3\n",
                )
                self.assertEqual(
                    json.loads(model.requests[2][1][-1].content), {"path": path, "applied": True},
                )
                preview.assert_called_once_with(path, previewed)
                self.assertTrue(result.diff_applied)
                self.assertEqual(target.read_bytes(), new_line + ending + b"other = 3" + ending)

    def test_model_diff_rejects_ambiguous_proposals_before_approval(self) -> None:
        """Submit ambiguous separators, a missing range and mismatched source content.
        Verify structured retry instructions and an untouched workspace.
        """
        path = "converter.py"
        target = self.root / path
        target.write_bytes(b"value = 1\n")
        diff = "--- a/converter.py\n+++ b/converter.py\n@@ -1 +1 @@\n-value = 1\n+value = 2\n"
        proposals = (
            ("escaped_newlines", diff.replace("value = 2", r'value = "\n"').replace("\n", r"\n"), 1),
            ("invalid_hunk_header", diff.replace("@@ -1 +1 @@", "@@"), 3),
            ("patch_does_not_apply", diff.replace("-value = 1", "-value = 9"), None),
        )
        read = ToolCall("read", "read_file", {"path": path})
        model = ScriptedModel(
            Message("assistant", tool_calls=(read,)),
            *(
                Message("assistant", tool_calls=(
                    ToolCall(code, "propose_diff", {"path": path, "diff": patch}),
                ))
                for code, patch, _ in proposals
            ),
            Message("assistant", "No edit was applied."),
        )
        preview = Mock(return_value=True)
        result = run_harness(self.workspace, "stub", "Update the value.", model, on_diff_preview=preview)

        for request, (code, _, line) in zip(model.requests[2:], proposals, strict=True):
            with self.subTest(code=code):
                tool_reply = request[1][-1]
                self.assertEqual(tool_reply.tool_call_id, code)
                error = json.loads(tool_reply.content)
                self.assertEqual(error["code"], code)
                self.assertEqual(error.get("diff_line"), line)
                self.assertTrue(error["next_action"])
        preview.assert_not_called()
        self.assertFalse(result.diff_applied)
        self.assertEqual(target.read_bytes(), b"value = 1\n")

    def test_diff_explains_missing_final_newline_before_approval(self) -> None:
        """Read a file without a final newline and retry a rejected diff.
        Verify the proven diagnostic and approve only the original corrected proposal.
        """
        path = "program.py"
        original = "# header\nvalue = 1"
        self.workspace.write_file(path, original)
        diff = (
            "--- a/program.py\n+++ b/program.py\n@@ -1,2 +1,2 @@\n"
            " # header\n-value = 1\n+value = 2\n"
        )
        marker = r"\ No newline at end of file"
        fixed = diff.replace("-value = 1\n", f"-value = 1\n{marker}\n")
        proposals = (
            ("unrelated-mismatch", diff.replace(" # header", " # different")),
            ("missing-marker", diff),
            ("fixed", fixed),
        )
        read_file = ToolCall("file", "read_file", {"path": path})
        read_lines = ToolCall("lines", "read_lines", {
            "path": path, "start_line": 2, "end_line": 2,
        })
        model = ScriptedModel(
            Message("assistant", tool_calls=(read_file, read_lines)),
            *(
                Message("assistant", tool_calls=(
                    ToolCall(call_id, "propose_diff", {"path": path, "diff": patch}),
                ))
                for call_id, patch in proposals
            ),
            Message("assistant", "Updated the value."),
        )

        def approve(_path: str, _patch: str) -> bool:
            """Check that the file remains unchanged while its diff is shown.
            Approve only after verifying the original content is still present.
            """
            self.assertEqual(self.workspace.read_file(path), original)
            return True

        preview = Mock(side_effect=approve)
        result = run_harness(
            self.workspace, "test-model", "Set value to 2.", model, on_diff_preview=preview
        )

        full, numbered = model.requests[1][1][-2:]
        self.assertEqual(
            json.loads(full.content), {"content": original, "ends_with_newline": False}
        )
        self.assertEqual(
            json.loads(numbered.content),
            {
                "path": path, "ends_with_newline": False, "total_lines": 2,
                "lines": [{"line_number": 2, "text": "value = 1"}],
            },
        )
        unrelated = json.loads(model.requests[2][1][-1].content)
        self.assertIn("patch does not apply", unrelated["error"])
        self.assertNotIn(marker, unrelated["error"])
        error = json.loads(model.requests[3][1][-1].content)
        self.assertEqual(error["path"], path)
        self.assertIn(marker, error["error"])
        preview.assert_called_once_with(path, fixed)
        self.assertTrue(result.diff_applied)
        self.assertEqual(self.workspace.read_file(path), "# header\nvalue = 2\n")

    def test_preview_mode_rejects_blank_proposals_and_unavailable_tools(self) -> None:
        """Send a blank patch and request tools outside the preview tool list.
        Verify that the model receives errors and no preview or write occurs.
        """
        target = self.root / "converter.py"
        target.write_bytes(b"original\n")
        calls = (
            ToolCall("blank", "propose_diff", {"path": "converter.py", "diff": "  "}),
            ToolCall(
                "write",
                "write_file",
                {"path": "converter.py", "content": "changed", "overwrite": True},
            ),
            ToolCall("run", "run_tests", {"path": "converter.py"}),
        )
        model = ScriptedModel(
            Message("assistant", tool_calls=calls),
            Message("assistant", "No diff proposed."),
        )
        preview = Mock()

        run_harness(
            self.workspace,
            "test-model",
            "Propose a change.",
            model,
            on_diff_preview=preview,
        )

        replies = model.requests[1][1][-len(calls) :]
        errors = [json.loads(reply.content)["error"] for reply in replies]
        self.assertIn("non-empty path and diff", errors[0])
        self.assertIn("Unknown tool (write_file)", errors[1])
        self.assertIn("Unknown tool (run_tests)", errors[2])
        preview.assert_not_called()
        self.assertEqual(target.read_bytes(), b"original\n")

    def test_tool_errors_are_returned_without_overwriting_the_file(self) -> None:
        """Submit an unknown tool and two invalid attempts to overwrite a file.
        Check that each tool error reaches the model and the original file survives.
        """
        self.workspace.write_file("converter.py", DEMO_SOURCE)
        calls = (
            ToolCall("unknown", "delete_file", {"path": "converter.py"}),
            ToolCall(
                "wrong-type",
                "write_file",
                {"path": "converter.py", "content": "", "overwrite": "false"},
            ),
            ToolCall(
                "duplicate", "write_file", {"path": "converter.py", "content": ""}
            ),
        )
        model = ScriptedModel(
            Message("assistant", tool_calls=calls),
            Message("assistant", "The file did not change."),
        )

        run_harness(self.workspace, "test-model", "Create a converter.", model)

        tool_replies = model.requests[1][1][-3:]
        self.assertEqual(
            [reply.tool_call_id for reply in tool_replies], [call.id for call in calls]
        )
        errors = [json.loads(reply.content)["error"] for reply in tool_replies]
        self.assertIn("Unknown tool", errors[0])
        self.assertIn("overwrite must be a boolean", errors[1])
        self.assertIn("converter.py", errors[2])
        self.assertEqual(self.workspace.read_file("converter.py"), DEMO_SOURCE)

    def test_rejects_blank_final_reply(self) -> None:
        """Simulate empty and whitespace-only final replies.
        Check that neither reply completes the run successfully.
        """
        for content in ("", " \n\t"):
            with self.subTest(content=content):
                model = ScriptedModel(Message("assistant", content))

                with self.assertRaisesRegex(RuntimeError, "empty final reply"):
                    run_harness(
                        self.workspace, "test-model", "Create a converter.", model
                    )

    def test_model_turn_limit(self) -> None:
        """Stop a run when the model keeps requesting tools.
        Check that the harness makes no request beyond the configured limit.
        """
        call = ToolCall("call-read", "read_file", {"path": "missing.py"})
        model = ScriptedModel(Message("assistant", tool_calls=(call,)))

        with self.assertRaisesRegex(RuntimeError, "within 1 turns"):
            run_harness(
                self.workspace, "test-model", "Create a converter.", model, max_turns=1
            )

        self.assertEqual(len(model.requests), 1)
