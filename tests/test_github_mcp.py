"""Exercise the GitHub MCP adapter with a fake HTTP server and model."""

import json
import os
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from email.message import Message as Headers
from io import BytesIO, StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import Request
from urllib.response import addinfourl

from coding_assistant.cli import main
from coding_assistant.github_mcp import GitHubMCP, GitHubMCPError
from coding_assistant.harness import Message, ToolCall, ToolDefinition
from coding_assistant.workspace import Workspace


class GitHubMCPTests(unittest.TestCase):
    def test_cli_reads_a_github_issue_before_proposing_a_diff(self) -> None:
        """Exercise a full CLI run with mocked GitHub and model responses.
        Verify tool discovery, scoped issue lookup, confirmation and the applied diff.
        """
        with TemporaryDirectory() as directory:
            root = Path(directory)
            workspace = root / "demo"
            workspace.mkdir()
            source = workspace / "converter.py"
            source.write_text("factor = 1.6\n")
            (workspace / ".dobby-mcp.json").write_text('{"repository":"octo/demo"}')
            requests: list[dict[str, object]] = []
            issue = {"title": "Fix the factor", "body": "Set factor to 1.609344."}

            def github(request: Request, *, timeout: float) -> addinfourl:
                """Respond to the protocol messages sent to the GitHub server.
                Check headers and return the issue as a streamed MCP result.
                """
                self.assertEqual(request.full_url, "https://api.githubcopilot.com/mcp/")
                self.assertEqual(request.get_header("Authorization"), "Bearer test-github-token")
                self.assertEqual(request.get_header("X-mcp-readonly"), "true")
                self.assertEqual(request.get_header("X-mcp-tools"), "issue_read")
                self.assertGreater(timeout, 0)
                headers = Headers()
                if request.get_method() == "DELETE":
                    self.assertEqual(request.get_header("Mcp-session-id"), "test-session")
                    requests.append({"method": "DELETE"})
                    return addinfourl(BytesIO(), headers, request.full_url, 204)

                payload = json.loads(request.data or b"")
                requests.append(payload)
                method = payload["method"]
                headers["Content-Type"] = "application/json"
                if method != "initialize":
                    self.assertEqual(request.get_header("Mcp-session-id"), "test-session")
                    self.assertEqual(request.get_header("Mcp-protocol-version"), "2025-06-18")
                if method == "initialize":
                    headers["Mcp-Session-Id"] = "test-session"
                    result = {"protocolVersion": "2025-06-18", "capabilities": {"tools": {}}}
                elif method == "notifications/initialized":
                    self.assertNotIn("id", payload)
                    return addinfourl(BytesIO(), headers, request.full_url, 202)
                elif method == "tools/list":
                    result = {"tools": [{"name": "issue_read"}, {"name": "issue_write"}]}
                else:
                    self.assertEqual(method, "tools/call")
                    self.assertEqual(payload["params"], {
                        "name": "issue_read",
                        "arguments": {"owner": "octo", "repo": "demo", "issue_number": 42, "method": "get"},
                    })
                    result = {"content": [{"type": "text", "text": json.dumps(issue)}]}
                    headers.replace_header("Content-Type", "text/event-stream")

                response = json.dumps({"jsonrpc": "2.0", "id": payload["id"], "result": result})
                if method == "tools/call":
                    response = f': heartbeat\n\ndata: {{"jsonrpc":"2.0","method":"notifications/message"}}\n\ndata: {response}\n\n'
                return addinfourl(BytesIO(response.encode()), headers, request.full_url, 200)

            def model(
                _model: str, messages: tuple[Message, ...], tools: tuple[ToolDefinition, ...],
            ) -> Message:
                """Make the next scripted tool call from the evidence Dobby returns.
                Check that the model sees the issue and can still submit a local patch.
                """
                tool_names = {tool["name"] for tool in tools}
                self.assertIn("github_read_issue", tool_names)
                self.assertNotIn("issue_write", tool_names)
                self.assertNotIn("test-github-token", repr(messages) + repr(tools))
                latest = messages[-1]
                if latest.role == "user":
                    return Message("assistant", tool_calls=(
                        ToolCall("blocked", "issue_write", {}),
                        ToolCall("issue", "github_read_issue", {"issue_number": 42}),
                    ))
                if latest.tool_call_id == "issue":
                    self.assertIn("Unknown tool", json.loads(messages[-2].content)["error"])
                    self.assertEqual(json.loads(json.loads(latest.content)["issue"]["content"][0]["text"]), issue)
                    return Message("assistant", tool_calls=(ToolCall("read", "read_file", {"path": "converter.py"}),))
                if latest.tool_call_id == "read":
                    self.assertEqual(json.loads(latest.content)["content"], "factor = 1.6\n")
                    diff = "--- a/converter.py\n+++ b/converter.py\n@@ -1 +1 @@\n-factor = 1.6\n+factor = 1.609344\n"
                    return Message("assistant", tool_calls=(
                        ToolCall("edit", "propose_diff", {"path": "converter.py", "diff": diff}),
                    ))
                self.assertEqual(latest.tool_call_id, "edit")
                self.assertTrue(json.loads(latest.content)["applied"])
                return Message("assistant", "Issue #42 fixed.")

            output = StringIO()
            with (
                patch.object(sys, "argv", [
                    "dobby", "--model", "stub", "--workspace", str(workspace),
                    "--mcp-config", ".dobby-mcp.json", "--edit-mode", "diff", "Fix issue #42.",
                ]),
                patch.dict(os.environ, {
                    "OPENROUTER_API_KEY": "test-model-key", "GITHUB_MCP_TOKEN": "test-github-token",
                    "RESPAN_API_KEY": "", "XDG_STATE_HOME": str(root / "state"),
                }),
                patch("coding_assistant.github_mcp.build_opener") as opener,
                patch("coding_assistant.cli.OpenRouterClient") as model_client,
                patch("builtins.input", return_value="y") as approve,
                redirect_stdout(output),
            ):
                opener.return_value.open.side_effect = github
                model_client.return_value.side_effect = model
                model_client.return_value.usage_totals.return_value = (None, None)
                self.assertEqual(main(), 0)

            self.assertEqual([request["method"] for request in requests], [
                "initialize", "notifications/initialized", "tools/list", "tools/call", "DELETE",
            ])
            approve.assert_called_once()
            self.assertIn("Issue #42 fixed.", output.getvalue())
            self.assertEqual(source.read_text(), "factor = 1.609344\n")

    def test_cli_fails_cleanly_when_github_token_is_missing(self) -> None:
        """Start a configured GitHub run without credentials.
        Check that CLI reports which credential to set and skips model construction.
        """
        with TemporaryDirectory() as directory:
            root = Path(directory)
            workspace = root / "demo"
            workspace.mkdir()
            (workspace / ".dobby-mcp.json").write_text('{"repository":"octo/demo"}')
            errors = StringIO()
            with (
                patch.object(sys, "argv", [
                    "dobby", "--model", "stub", "--workspace", str(workspace),
                    "--mcp-config", ".dobby-mcp.json", "Read issue #42.",
                ]),
                patch.dict(os.environ, {
                    "OPENROUTER_API_KEY": "test-model-key", "GITHUB_MCP_TOKEN": "",
                    "RESPAN_API_KEY": "", "XDG_STATE_HOME": str(root / "state"),
                }),
                patch("coding_assistant.cli.OpenRouterClient") as model_client,
                redirect_stderr(errors),
                redirect_stdout(StringIO()),
                self.assertRaises(SystemExit) as status,
            ):
                main()
            self.assertEqual(status.exception.code, 1)
            model_client.assert_not_called()
            self.assertIn("GITHUB_MCP_TOKEN", errors.getvalue())

    def test_cli_rejects_an_mcp_config_outside_the_workspace(self) -> None:
        """Point the CLI at a sibling MCP config file.
        Verify that it refuses the path before building the model client.
        """
        with TemporaryDirectory() as directory:
            root = Path(directory)
            workspace = root / "demo"
            workspace.mkdir()
            config = root / ".dobby-mcp.json"
            config.write_text('{"repository":"octo/demo"}')
            errors = StringIO()
            with (
                patch.object(sys, "argv", [
                    "dobby", "--model", "stub", "--workspace", str(workspace),
                    "--mcp-config", str(config), "Read issue #42.",
                ]),
                patch.dict(os.environ, {
                    "OPENROUTER_API_KEY": "test-model-key", "GITHUB_MCP_TOKEN": "test-github-token",
                    "RESPAN_API_KEY": "", "XDG_STATE_HOME": str(root / "state"),
                }),
                patch("coding_assistant.cli.OpenRouterClient") as model_client,
                redirect_stderr(errors),
            ):
                self.assertEqual(main(), 1)
            model_client.assert_not_called()
            self.assertIn("Path is outside the workspace", errors.getvalue())

    def test_github_auth_failure_keeps_the_response_body_out_of_diagnostics(self) -> None:
        """Simulate GitHub rejecting the token during initialization.
        Report the status and a next step without revealing the server response body.
        """
        with TemporaryDirectory() as directory:
            config = Path(directory) / ".dobby-mcp.json"
            config.write_text('{"repository":"octo/demo"}')
            reply = HTTPError(
                "https://api.githubcopilot.com/mcp/", 403, "Forbidden", Headers(),
                BytesIO(b"server payload with test-github-token"),
            )
            with patch("coding_assistant.github_mcp.build_opener") as opener:
                opener.return_value.open.side_effect = reply
                github = GitHubMCP(config, "test-github-token")
                with self.assertRaises(GitHubMCPError) as error, github.connected():
                    self.fail("The server rejected the connection")
                opener.return_value.open.assert_called_once()
        self.assertIn("HTTP 403", str(error.exception))
        self.assertIn("GITHUB_MCP_TOKEN", str(error.exception))
        self.assertNotIn("test-github-token", str(error.exception))

    def test_local_workspace_tests_do_not_receive_the_github_token(self) -> None:
        """Run a real local unittest file with a fake GitHub token in Dobby's environment.
        Check that the subprocess cannot see that token.
        """
        with TemporaryDirectory() as directory:
            workspace = Workspace(directory)
            workspace.write_file("test_env.py", (
                "import os\n"
                "import unittest\n"
                "class TestEnvironment(unittest.TestCase):\n"
                "    def test_token_is_absent(self):\n"
                "        self.assertNotIn('GITHUB_MCP_TOKEN', os.environ)\n"
            ))
            with patch.dict(os.environ, {"GITHUB_MCP_TOKEN": "test-github-token"}):
                result = workspace.run_tests("test_env.py")
        self.assertEqual(result.returncode, 0, result.stderr)
