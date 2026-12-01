"""Play a local sequence of model replies through the real harness."""

import json
from dataclasses import dataclass
from pathlib import Path

from .harness import Message, ToolCall, ToolDefinition


class ReplayError(RuntimeError):
    """The replay script is invalid or differs from the observed run."""


@dataclass(frozen=True)
class ReplayStep:
    reply: Message
    expected_tool_result: tuple[str, dict[str, object]] | None = None


class ReplayClient:
    def __init__(self, path: Path) -> None:
        """Load and validate the complete replay before returning any replies.
        Fail early when the file is unavailable or its steps are malformed.
        """
        try:
            payload = json.loads(path.expanduser().read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            raise ReplayError(f"Could not load replay ({path}): {error}") from error

        replies = payload.get("replies") if isinstance(payload, dict) else None
        if not isinstance(replies, list) or not replies:
            raise ReplayError("A replay must contain a non-empty replies list")
        self._steps = tuple(
            _decode_step(step, number) for number, step in enumerate(replies, 1)
        )
        self._next_step = 0

    def __call__(
        self,
        _model_id: str,
        messages: tuple[Message, ...],
        _tools: tuple[ToolDefinition, ...],
    ) -> Message:
        """Return the next scripted model reply.
        Check any expected tool result against the conversation before advancing.
        """
        if self._next_step == len(self._steps):
            raise ReplayError("Replay ran out of replies before the harness finished")
        step = self._steps[self._next_step]
        if step.expected_tool_result is not None:
            call_id, expected = step.expected_tool_result
            latest = messages[-1] if messages else None
            if (
                latest is None
                or latest.role != "tool"
                or latest.tool_call_id != call_id
            ):
                raise ReplayError(
                    f"Replay step {self._next_step + 1} expected tool result {call_id}"
                )
            try:
                result = json.loads(latest.content)
            except ValueError as error:
                raise ReplayError(
                    f"Replay tool result {call_id} did not contain JSON"
                ) from error
            if not _matches(result, expected):
                raise ReplayError(
                    f"Replay tool result {call_id} did not match the expected values"
                )
        self._next_step += 1
        return step.reply

    @property
    def finished(self) -> bool:
        """Check whether all replies in the script were used.
        Let the CLI detect an unexpectedly early completion.
        """
        return self._next_step == len(self._steps)


def _decode_step(step: object, number: int) -> ReplayStep:
    """Validate one scripted reply and its optional checkpoint.
    Convert its requests into the same tool calls used by the online client.
    """
    if not isinstance(step, dict) or step.keys() - {
        "content",
        "tool_calls",
        "expect_tool_result",
    }:
        raise ReplayError(f"Invalid replay step {number}")
    content = step.get("content", "")
    raw_calls = step.get("tool_calls", [])
    if not isinstance(content, str) or not isinstance(raw_calls, list):
        raise ReplayError(
            f"Replay step {number} needs text content and/or a list of tool calls"
        )
    calls = tuple(_decode_call(call, number) for call in raw_calls)
    if not calls and not content.strip():
        raise ReplayError(f"Replay step {number} must return text or a tool call")
    if len({call.id for call in calls}) != len(calls):
        raise ReplayError(f"Replay step {number} contains duplicate tool call IDs")

    expected = None
    if "expect_tool_result" in step:
        checkpoint = step["expect_tool_result"]
        if (
            not isinstance(checkpoint, dict)
            or checkpoint.keys() != {"tool_call_id", "result"}
            or not isinstance(checkpoint["tool_call_id"], str)
            or not checkpoint["tool_call_id"].strip()
            or not isinstance(checkpoint["result"], dict)
        ):
            raise ReplayError(f"Invalid expected tool result in replay step {number}")
        expected = (checkpoint["tool_call_id"], checkpoint["result"])
    return ReplayStep(Message("assistant", content, calls), expected)


def _decode_call(call: object, number: int) -> ToolCall:
    """Validate the local JSON representation of a tool call.
    Leave tool names and argument schemas to the harness's usual validation.
    """
    if (
        not isinstance(call, dict)
        or call.keys() != {"id", "name", "arguments"}
        or not isinstance(call["id"], str)
        or not call["id"].strip()
        or not isinstance(call["name"], str)
        or not call["name"].strip()
        or not isinstance(call["arguments"], dict)
    ):
        raise ReplayError(f"Invalid tool call in replay step {number}")
    return ToolCall(call["id"], call["name"], call["arguments"])


def _matches(actual: object, expected: object) -> bool:
    """Match the JSON fields specified in a replay checkpoint.
    Allow extra fields in tool reports while comparing selected values exactly.
    """
    if isinstance(expected, dict):
        return isinstance(actual, dict) and all(
            key in actual and _matches(actual[key], value)
            for key, value in expected.items()
        )
    return type(actual) is type(expected) and actual == expected
