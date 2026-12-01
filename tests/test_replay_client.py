import json
import os
import sys
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from coding_assistant.cli import main
from coding_assistant.harness import Message
from coding_assistant.replay_client import ReplayClient, ReplayError
from coding_assistant.suite_runner import SuiteResult

PROJECT = Path(__file__).resolve().parents[1]


class ReplayTests(unittest.TestCase):
    def test_loads_and_validates_the_whole_script_before_replay(self) -> None:
        """Supply malformed documents and an invalid later step.
        Verify construction rejects them before any reply can be returned.
        """
        cases = (
            ("{", "Could not load replay"),
            ('{"replies": []}', "non-empty replies list"),
            ('{"replies": [{"content": "Valid."}, {"tool_calls": [{}]}]}', "step 2"),
        )
        with TemporaryDirectory() as directory:
            script = Path(directory) / "replay.json"
            for document, error in cases:
                with self.subTest(document=document):
                    script.write_text(document, encoding="utf-8")
                    with self.assertRaisesRegex(ReplayError, error):
                        ReplayClient(script)

    def test_advances_only_when_the_expected_tool_result_matches(self) -> None:
        """Compare the latest tool result with a nested checkpoint.
        Reject mismatches and an exhausted script without losing the current step.
        """
        steps = [
            {"tool_calls": [{"id": "edit", "name": "propose_diff", "arguments": {}}]},
            {
                "expect_tool_result": {
                    "tool_call_id": "edit",
                    "result": {"tests": {"failed": 3}},
                },
                "content": "The expected failure was observed.",
            },
        ]
        with TemporaryDirectory() as directory:
            script = Path(directory) / "replay.json"
            script.write_text(json.dumps({"replies": steps}), encoding="utf-8")
            client = ReplayClient(script)

        self.assertEqual(client("replay", (), ()).tool_calls[0].id, "edit")
        for call_id, content, error in (
            ("other", '{"tests":{"failed":3}}', "expected tool result edit"),
            ("edit", '{"tests":{"failed":0}}', "did not match"),
        ):
            with self.subTest(call_id=call_id, content=content):
                message = Message("tool", content, tool_call_id=call_id)
                with self.assertRaisesRegex(ReplayError, error):
                    client("replay", (message,), ())
        self.assertFalse(client.finished)
        match = Message(
            "tool", '{"tests":{"failed":3,"passed":2}}', tool_call_id="edit"
        )
        self.assertEqual(
            client("replay", (match,), ()).content, "The expected failure was observed."
        )
        self.assertTrue(client.finished)
        with self.assertRaisesRegex(ReplayError, "ran out of replies"):
            client("replay", (), ())

    def test_cli_replays_the_failure_and_repair_without_online_clients(self) -> None:
        """Use the bundled replay, real file edits, and simulated suite outcomes.
        Keep OpenRouter and Respan unused even when both keys are set.
        """
        source = (PROJECT / "demo/distance_conversion.py").read_bytes()
        stdout = StringIO()
        with TemporaryDirectory() as directory:
            target = Path(directory) / "distance_conversion.py"
            target.write_bytes(source)

            def run_suite(workspace: Path, _suite: Path) -> SuiteResult:
                """Check the converter on disk at the time the suite runs.
                Return the corresponding simulated test outcome.
                """
                if b"if math.isfinite(kilometers):" in (workspace / target.name).read_bytes():
                    return SuiteResult(("docker", "run"), 30, 1, passed=3, failed=3)
                return SuiteResult(("docker", "run"), 30, 0, passed=6, failed=0)

            argv = [
                "dobby",
                "--replay",
                str(PROJECT / "replays/fail-then-repair.json"),
                "--workspace",
                directory,
                "--test-suite",
                str(PROJECT / "verification/replay"),
                "--edit-mode",
                "diff",
                "Fix the converter.",
            ]
            with (
                patch.object(sys, "argv", argv),
                patch.dict(
                    os.environ,
                    {
                        "OPENROUTER_API_KEY": "test-router",
                        "RESPAN_API_KEY": "test-respan",
                    },
                ),
                patch("coding_assistant.cli.OpenRouterClient") as openrouter,
                patch("coding_assistant.cli.RespanTrace") as respan,
                patch(
                    "coding_assistant.cli.run_test_suite", side_effect=run_suite
                ) as run,
                patch("builtins.input", return_value="y") as approve,
                redirect_stdout(stdout),
            ):
                self.assertEqual(main(), 0)

            self.assertEqual(target.read_bytes(), source)
        self.assertEqual(run.call_count, 2)
        self.assertEqual(approve.call_count, 2)
        openrouter.assert_not_called()
        respan.assert_not_called()
        self.assertIn("Passed: 3\nFailed: 3", stdout.getvalue())
        self.assertIn("Passed: 6\nFailed: 0", stdout.getvalue())
