import json
import os
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import BytesIO, StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch
from urllib.error import HTTPError, URLError

from coding_assistant.cli import main
from coding_assistant.harness import Message, ToolCall, run_harness
from coding_assistant.respan_tracing import RespanTrace
from coding_assistant.workspace import Workspace


class RespanTracingTests(unittest.TestCase):
    def test_exports_model_and_tool_spans_in_one_trace(self) -> None:
        """Run a simulated model that reads a file through the harness.
        Verify that a single trace links the call and result without file contents.
        """
        call = ToolCall("read-123", "read_file", {"path": "converter.py"})
        model = Mock(
            side_effect=[
                Message("assistant", tool_calls=(call,)),
                Message("assistant", "Finished reading."),
            ]
        )
        trace = RespanTrace("fake-respan-key")
        with TemporaryDirectory() as directory:
            (Path(directory) / "converter.py").write_text(
                "# confidential source\n", encoding="utf-8"
            )
            result = run_harness(
                Workspace(directory), "test-model", "private prompt", model, trace=trace
            )
        with patch(
            "coding_assistant.respan_tracing.urlopen",
            return_value=BytesIO(b'{"partialSuccess":{"rejectedSpans":"0"}}'),
        ) as send:
            trace.export(succeeded=True)

        self.assertEqual(result.response, "Finished reading.")
        result_message = model.call_args.args[1][-1]
        self.assertEqual(result_message.tool_call_id, "read-123")
        request = send.call_args.args[0]
        self.assertEqual(request.full_url, "https://api.respan.ai/api/v2/traces")
        self.assertEqual(request.get_method(), "POST")
        self.assertEqual(request.get_header("Authorization"), "Bearer fake-respan-key")
        root, first_call, tool, last_call = self.spans_from_body(request.data)
        self.assertEqual(
            [span["name"] for span in (root, first_call, tool, last_call)],
            ["dobby.run", "model.call", "tool.read_file", "model.call"],
        )
        self.assertEqual(len(root["traceId"]), 32)
        self.assertEqual(
            len({span["spanId"] for span in (root, first_call, tool, last_call)}), 4
        )
        for span in (first_call, tool, last_call):
            self.assertEqual(span["traceId"], root["traceId"])
            self.assertEqual(span["parentSpanId"], root["spanId"])
        self.assertEqual(
            self.attributes(first_call)["gen_ai.request.model"], "test-model"
        )
        self.assertEqual(
            self.attributes(first_call)["codepilot.tool_call_ids"], "read-123"
        )
        self.assertEqual(self.attributes(tool)["gen_ai.tool.call.id"], "read-123")
        self.assertEqual(self.attributes(tool)["codepilot.model_call"], "1")
        self.assertEqual(self.attributes(tool)["codepilot.outcome"], "succeeded")
        for value in (
            b"confidential source",
            b"private prompt",
            b"fake-respan-key",
            b"converter.py",
        ):
            self.assertNotIn(value, request.data)

    def test_exports_the_search_result_returned_to_the_model(self) -> None:
        """Run a simulated search and intercept the trace export.
        Check the tool call ID and the exact result the model received.
        """
        call = ToolCall("search-123", "search_lines", {"query": "convert"})
        model = Mock(
            side_effect=[
                Message("assistant", tool_calls=(call,)),
                Message("assistant", "Found the conversion."),
            ]
        )
        trace = RespanTrace("fake-respan-key")
        with TemporaryDirectory() as directory:
            workspace = Workspace(directory)
            workspace.write_file("distance.py", "# distance\ndef convert():\n    pass\n")
            workspace.write_file("credentials.json", "convert excluded-token\n")
            run_harness(workspace, "test-model", "Find the conversion.", model, trace=trace)
        with patch(
            "coding_assistant.respan_tracing.urlopen", return_value=BytesIO(b"{}")
        ) as send:
            trace.export(succeeded=True)

        result_message = model.call_args.args[1][-1]
        self.assertEqual(result_message.tool_call_id, call.id)
        self.assertEqual(
            json.loads(result_message.content),
            {"matches": [{"path": "distance.py", "line_number": 2, "text": "def convert():"}]},
        )
        request = send.call_args.args[0]
        _, _, tool, _ = self.spans_from_body(request.data)
        self.assertEqual(tool["name"], "tool.search_lines")
        attributes = self.attributes(tool)
        self.assertEqual(attributes["gen_ai.tool.call.id"], call.id)
        self.assertEqual(attributes["codepilot.search_result"], result_message.content)
        self.assertNotIn(b"excluded-token", request.data)

    def test_failed_model_call_still_exports_trace_from_the_cli(self) -> None:
        """Fail the OpenRouter connection before any tool can be called.
        Check both services receive their own key and the trace records the failure.
        """
        argv = ["dobby", "--model", "test-model", "Read a file."]
        with (
            patch.object(sys, "argv", argv),
            patch.dict(
                os.environ,
                {"OPENROUTER_API_KEY": "router-key", "RESPAN_API_KEY": "trace-key"},
            ),
            patch(
                "coding_assistant.openrouter_client.urlopen",
                side_effect=URLError("offline"),
            ) as model_send,
            patch(
                "coding_assistant.respan_tracing.urlopen", return_value=BytesIO(b"{}")
            ) as trace_send,
            redirect_stdout(StringIO()),
            redirect_stderr(StringIO()),
            self.assertRaises(SystemExit) as error,
        ):
            main()

        self.assertEqual(error.exception.code, 1)
        self.assertEqual(
            model_send.call_args.args[0].get_header("Authorization"),
            "Bearer router-key",
        )
        request = trace_send.call_args.args[0]
        self.assertEqual(request.get_header("Authorization"), "Bearer trace-key")
        root, model_call = self.spans_from_body(request.data)
        self.assertEqual(root["status"]["code"], 2)
        self.assertEqual(model_call["status"]["code"], 2)
        self.assertEqual(self.attributes(model_call)["error.type"], "OpenRouterError")
        self.assertNotIn(b"offline", request.data)
        self.assertNotIn(b"router-key", request.data)

    def test_respan_rejection_does_not_change_the_cli_exit_status(self) -> None:
        """Finish an OpenRouter run and simulate a separate Respan rejection.
        Check that the terminal reports a warning without failing the completed run.
        """
        argv = ["dobby", "--model", "test-model", "Say ready."]
        response = BytesIO(
            b'{"choices":[{"message":{"role":"assistant","content":"Ready."}}]}'
        )
        rejection = HTTPError("https://api.respan.ai", 403, "forbidden", {}, BytesIO())
        stderr = StringIO()
        with (
            patch.object(sys, "argv", argv),
            patch.dict(
                os.environ,
                {"OPENROUTER_API_KEY": "router-key", "RESPAN_API_KEY": "trace-key"},
            ),
            patch("coding_assistant.openrouter_client.urlopen", return_value=response),
            patch("coding_assistant.respan_tracing.urlopen", side_effect=rejection),
            redirect_stdout(StringIO()),
            redirect_stderr(stderr),
        ):
            self.assertEqual(main(), 0)

        self.assertIn(
            "warning: Respan rejected the trace (HTTP 403)", stderr.getvalue()
        )

    def test_workspace_tests_do_not_inherit_the_respan_key(self) -> None:
        """Run a workspace unit test while a fake Respan key is configured.
        Check that the workspace subprocess receives no Respan credential.
        """
        with (
            TemporaryDirectory() as directory,
            patch.dict(os.environ, {"RESPAN_API_KEY": "trace-key"}),
        ):
            workspace = Workspace(directory)
            workspace.write_file(
                "check.py",
                "import os\nimport unittest\n\n"
                "class EnvironmentTest(unittest.TestCase):\n"
                "    def test_key(self):\n"
                "        self.assertNotIn('RESPAN_API_KEY', os.environ)\n",
            )
            result = workspace.run_tests("check.py")

        self.assertEqual(result.returncode, 0, result.stderr)

    def spans_from_body(self, body: bytes) -> list[dict]:
        """Read the span array from the exported OTLP payload.
        Return the root and child spans in their serialized order.
        """
        return json.loads(body)["resourceSpans"][0]["scopeSpans"][0]["spans"]

    def attributes(self, span: dict) -> dict[str, str]:
        """Convert the OTLP attribute list into a lookup for assertions.
        Keep integer attribute values in their encoded form.
        """
        return {
            entry["key"]: next(iter(entry["value"].values()))
            for entry in span["attributes"]
        }
