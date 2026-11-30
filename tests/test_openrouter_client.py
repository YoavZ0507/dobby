import json
import unittest
from decimal import Decimal
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from urllib.error import HTTPError, URLError

from coding_assistant.harness import TOOLS, Message, run_harness
from coding_assistant.openrouter_client import OpenRouterClient, OpenRouterError
from coding_assistant.workspace import Workspace


def completion(**message: object) -> BytesIO:
    """Encode an assistant message as an OpenRouter response.
    Return a response body compatible with the mocked HTTP client.
    """
    return BytesIO(
        json.dumps(
            {"choices": [{"message": {"role": "assistant", **message}}]}
        ).encode()
    )


def write_call(arguments: str) -> dict[str, object]:
    """Build a wire-format write_file request.
    Keep the argument string intact so tests can supply malformed JSON.
    """
    return {
        "id": "call-write",
        "type": "function",
        "function": {"name": "write_file", "arguments": arguments},
    }


class OpenRouterClientTests(unittest.TestCase):
    def test_missing_usage_fields_make_only_their_own_total_unavailable(self) -> None:
        """Send multiple completions with one measurement missing in a turn.
        Verify that the complete metric still totals correctly, including zero cost.
        """
        cases = (
            ({"cost": 0}, (None, Decimal(0))),
            ({"completion_tokens": 5}, (13, None)),
        )
        for second_usage, expected in cases:
            with self.subTest(second_usage=second_usage):
                responses = [
                    BytesIO(
                        json.dumps(
                            {
                                "usage": usage,
                                "choices": [
                                    {
                                        "message": {
                                            "role": "assistant",
                                            "content": "Hello.",
                                        }
                                    }
                                ],
                            }
                        ).encode()
                    )
                    for usage in ({"completion_tokens": 8, "cost": 0}, second_usage)
                ]
                client = OpenRouterClient("test-key")
                with patch(
                    "coding_assistant.openrouter_client.urlopen", side_effect=responses
                ):
                    client("example/model", (), TOOLS)
                    client("example/model", (), TOOLS)
                self.assertEqual(client.usage_totals(), expected)

    def test_sends_chat_request_and_parses_text(self) -> None:
        """Inspect the outgoing URL, headers and JSON request.
        Check that the client returns text in a harness message.
        """
        messages = (
            Message("system", "Use the workspace."),
            Message("user", "Say hello."),
        )
        client = OpenRouterClient("test-key", timeout=12)

        with patch(
            "coding_assistant.openrouter_client.urlopen",
            return_value=completion(content="Hello."),
        ) as send:
            reply = client("example/model", messages, TOOLS)

        self.assertEqual(reply, Message("assistant", "Hello."))
        request = send.call_args.args[0]
        self.assertEqual(
            request.full_url, "https://openrouter.ai/api/v1/chat/completions"
        )
        self.assertEqual(request.get_method(), "POST")
        self.assertEqual(request.get_header("Authorization"), "Bearer test-key")
        self.assertEqual(request.get_header("Content-type"), "application/json")
        self.assertEqual(send.call_args.kwargs["timeout"], 12)
        self.assertEqual(
            json.loads(request.data),
            {
                "model": "example/model",
                "messages": [
                    {"role": "system", "content": "Use the workspace."},
                    {"role": "user", "content": "Say hello."},
                ],
                "tools": [{"type": "function", "function": tool} for tool in TOOLS],
                "stream": False,
            },
        )

    def test_tool_call_flows_through_the_harness(self) -> None:
        """Drive an OpenRouter tool request through the real workspace tool.
        Verify the next request carries the original call, reasoning and the result.
        """
        arguments = {"path": "converter.py", "content": "print(1)\n"}
        reasoning = [{"type": "reasoning.encrypted", "data": "example"}]
        call = write_call(json.dumps(arguments))
        responses = [
            completion(content=None, tool_calls=[call], reasoning_details=reasoning),
            completion(content="Created the converter."),
        ]

        with TemporaryDirectory() as directory:
            with patch(
                "coding_assistant.openrouter_client.urlopen", side_effect=responses
            ) as send:
                result = run_harness(
                    Workspace(directory),
                    "example/model",
                    "Create a converter.",
                    OpenRouterClient("key"),
                )
            self.assertEqual(
                (Path(directory) / "converter.py").read_text(encoding="utf-8"),
                arguments["content"],
            )

        self.assertEqual(result.response, "Created the converter.")
        messages = json.loads(send.call_args.args[0].data)["messages"]
        self.assertIsNone(messages[-2]["content"])
        self.assertEqual(messages[-2]["tool_calls"], [call])
        self.assertEqual(messages[-2]["reasoning_details"], reasoning)
        self.assertEqual(messages[-1]["role"], "tool")
        self.assertEqual(messages[-1]["tool_call_id"], "call-write")
        self.assertTrue(json.loads(messages[-1]["content"])["written"])

    def test_reports_http_and_connection_errors(self) -> None:
        """Simulate HTTP rejections, connection failures and timeouts.
        Check that each failure becomes a clear client error.
        """
        failures = (
            (
                HTTPError("https://openrouter.ai", 429, "rate limited", {}, BytesIO()),
                "HTTP 429",
            ),
            (URLError("unreachable"), "Could not connect"),
            (TimeoutError(), "timed out"),
            (URLError(TimeoutError()), "timed out"),
        )
        for error, expected in failures:
            with (
                self.subTest(error=error),
                patch("coding_assistant.openrouter_client.urlopen", side_effect=error),
                self.assertRaisesRegex(OpenRouterError, expected),
            ):
                OpenRouterClient("key")("example/model", (), TOOLS)

    def test_reports_malformed_responses(self) -> None:
        """Return invalid JSON, a missing completion and an API error body.
        Check that the client explains why the reply is unusable.
        """
        responses = (
            (BytesIO(b"not JSON"), "invalid JSON"),
            (BytesIO(b'{"choices": []}'), "no valid completion"),
            (
                BytesIO(b'{"error": {"message": "upstream failure"}}'),
                "returned an API error",
            ),
        )
        for body, expected in responses:
            with (
                self.subTest(expected=expected),
                patch("coding_assistant.openrouter_client.urlopen", return_value=body),
                self.assertRaisesRegex(OpenRouterError, expected),
            ):
                OpenRouterClient("key")("example/model", (), TOOLS)

    def test_rejects_invalid_tool_calls(self) -> None:
        """Simulate malformed arguments and repeated or missing call IDs.
        Check that invalid calls are rejected before they reach the harness.
        """
        valid = write_call("{}")
        cases = (
            ([write_call("{")], "invalid JSON for tool arguments"),
            ([write_call("[]")], "must be a JSON object"),
            ([{**valid, "id": ""}], "incomplete function call"),
            ([valid, valid], "duplicate tool call IDs"),
        )
        for calls, expected in cases:
            with (
                self.subTest(expected=expected),
                patch(
                    "coding_assistant.openrouter_client.urlopen",
                    return_value=completion(content=None, tool_calls=calls),
                ),
                self.assertRaisesRegex(OpenRouterError, expected),
            ):
                OpenRouterClient("key")("example/model", (), TOOLS)
