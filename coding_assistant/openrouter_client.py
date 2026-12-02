"""OpenRouter HTTP adapter for the harness model interface."""

import json
from decimal import Decimal
from http.client import HTTPException
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from .harness import Message, ToolCall, ToolDefinition

CHAT_COMPLETIONS_URL = "https://openrouter.ai/api/v1/chat/completions"
DEFAULT_OPENROUTER_MODEL = "nvidia/nemotron-3.5-lightning:free"


class OpenRouterError(RuntimeError):
    """An OpenRouter request failed or returned an unusable response."""


class OpenRouterClient:
    def __init__(self, api_key: str, *, timeout: float = 30) -> None:
        """Accept the API key from the caller.
        Set the timeout for each HTTP request.
        """
        self._api_key = api_key.strip()
        if not self._api_key or any(character.isspace() for character in self._api_key):
            raise OpenRouterError("A valid OpenRouter API key is required")
        self._timeout = timeout
        self._usage: list[tuple[int | None, Decimal | None]] = []

    def usage_totals(self) -> tuple[int | None, Decimal | None]:
        """Sum output tokens and reported cost across all requests.
        A total is unavailable if any request lacks that measurement.
        """
        tokens = [count for count, _ in self._usage if count is not None]
        costs = [cost for _, cost in self._usage if cost is not None]
        return (
            sum(tokens) if tokens and len(tokens) == len(self._usage) else None,
            sum(costs, Decimal(0))
            if costs and len(costs) == len(self._usage)
            else None,
        )

    def __call__(
        self,
        model_id: str,
        messages: tuple[Message, ...],
        tools: tuple[ToolDefinition, ...],
    ) -> Message:
        """Send one non-streaming chat completion request.
        Convert the reply to the harness's message format.
        """
        payload = {
            "model": model_id,
            "messages": [_encode_message(message) for message in messages],
            "tools": [{"type": "function", "function": tool} for tool in tools],
            "stream": False,
        }
        request = Request(
            CHAT_COMPLETIONS_URL,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self._api_key}",
                "Content-Type": "application/json",
                "Accept": "application/json",
            },
            method="POST",
        )

        reply: object = None
        try:
            reply = _send_request(request, self._timeout)
            return _decode_reply(reply)
        finally:
            self._usage.append(_read_usage(reply))


def _send_request(request: Request, timeout: float) -> object:
    """Send a chat completion request and decode its JSON body.
    Translate transport and response errors into OpenRouter errors.
    """
    try:
        with urlopen(request, timeout=timeout) as response:
            body = response.read()
    except HTTPError as error:
        error.close()
        raise OpenRouterError(
            f"OpenRouter rejected the request (HTTP {error.code})"
        ) from None
    except (URLError, TimeoutError) as error:
        if isinstance(error, TimeoutError) or isinstance(error.reason, TimeoutError):
            raise OpenRouterError("The OpenRouter request timed out") from None
        raise OpenRouterError("Could not connect to OpenRouter") from None
    except (OSError, HTTPException):
        raise OpenRouterError("Could not read the OpenRouter response") from None

    try:
        return json.loads(body)
    except (json.JSONDecodeError, UnicodeDecodeError):
        raise OpenRouterError("OpenRouter returned invalid JSON") from None


def _read_usage(reply: object) -> tuple[int | None, Decimal | None]:
    """Extract the reported completion token count and cost.
    Keep missing and invalid entries unavailable, including on failed requests.
    """
    usage = reply.get("usage") if isinstance(reply, dict) else None
    if not isinstance(usage, dict):
        return None, None

    raw_tokens = usage.get("completion_tokens")
    tokens = (
        raw_tokens
        if isinstance(raw_tokens, int)
        and not isinstance(raw_tokens, bool)
        and raw_tokens >= 0
        else None
    )
    raw_cost = usage.get("cost")
    cost = None
    if isinstance(raw_cost, (int, float)) and not isinstance(raw_cost, bool):
        amount = Decimal(str(raw_cost))
        if amount.is_finite() and amount >= 0:
            cost = amount
    return tokens, cost


def _encode_message(message: Message) -> dict[str, object]:
    """Translate a harness message into the chat completion format.
    Preserve tool call IDs and any reasoning metadata across turns.
    """
    encoded: dict[str, object] = {"role": message.role, "content": message.content}
    if message.tool_calls:
        encoded["content"] = message.content or None
        encoded["tool_calls"] = [
            {
                "id": call.id,
                "type": "function",
                "function": {
                    "name": call.name,
                    "arguments": json.dumps(dict(call.arguments)),
                },
            }
            for call in message.tool_calls
        ]
    if message.tool_call_id is not None:
        encoded["tool_call_id"] = message.tool_call_id
    if message.reasoning_details:
        encoded["reasoning_details"] = message.reasoning_details
    return encoded


def _decode_reply(reply: object) -> Message:
    """Validate the first completion and decode its assistant message.
    Preserve any reasoning details needed when the harness sends its next turn.
    """
    if not isinstance(reply, dict):
        raise OpenRouterError("OpenRouter returned an invalid completion")
    if reply.get("error") is not None:
        raise OpenRouterError("OpenRouter returned an API error")

    choices = reply.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        raise OpenRouterError("OpenRouter returned no valid completion choice")
    choice = choices[0]
    if choice.get("error") is not None or choice.get("finish_reason") == "error":
        raise OpenRouterError("The OpenRouter model could not complete its reply")
    if choice.get("finish_reason") in ("length", "content_filter"):
        raise OpenRouterError("The OpenRouter model reply was truncated or filtered")

    message = choice.get("message")
    if not isinstance(message, dict) or message.get("role") != "assistant":
        raise OpenRouterError("OpenRouter returned no assistant message")
    content = message.get("content")
    if content is not None and not isinstance(content, str):
        raise OpenRouterError("OpenRouter returned invalid assistant content")

    raw_calls = message.get("tool_calls")
    if raw_calls is not None and not isinstance(raw_calls, list):
        raise OpenRouterError("OpenRouter returned an invalid tool call list")
    calls = tuple(_decode_tool_call(call) for call in (raw_calls or []))
    if len({call.id for call in calls}) != len(calls):
        raise OpenRouterError("OpenRouter returned duplicate tool call IDs")

    details = message.get("reasoning_details")
    if details is not None and (
        not isinstance(details, list)
        or any(not isinstance(item, dict) for item in details)
    ):
        raise OpenRouterError("OpenRouter returned invalid reasoning details")

    return Message(
        "assistant", content or "", calls, reasoning_details=tuple(details or [])
    )


def _decode_tool_call(raw_call: object) -> ToolCall:
    """Read the ID, name and serialized arguments of a function call.
    Require arguments to decode to a JSON object before passing them to the harness.
    """
    if not isinstance(raw_call, dict) or raw_call.get("type") != "function":
        raise OpenRouterError("OpenRouter returned an invalid function call")
    call_id = raw_call.get("id")
    function = raw_call.get("function")
    if (
        not isinstance(call_id, str)
        or not call_id.strip()
        or not isinstance(function, dict)
    ):
        raise OpenRouterError("OpenRouter returned an incomplete function call")
    name = function.get("name")
    arguments_json = function.get("arguments")
    if (
        not isinstance(name, str)
        or not name.strip()
        or not isinstance(arguments_json, str)
    ):
        raise OpenRouterError("OpenRouter returned an incomplete function call")

    try:
        arguments = json.loads(arguments_json)
    except json.JSONDecodeError:
        raise OpenRouterError(
            "OpenRouter returned invalid JSON for tool arguments"
        ) from None
    if not isinstance(arguments, dict):
        raise OpenRouterError("OpenRouter tool arguments must be a JSON object")
    return ToolCall(call_id, name, arguments)
