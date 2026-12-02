"""Local Ollama adapter for embeddings and tool-capable chat."""

import json
from collections.abc import Sequence
from contextlib import closing
from http.client import HTTPConnection, HTTPException
from math import isfinite

DEFAULT_EMBEDDING_MODEL = "embeddinggemma-2:270m"
DEFAULT_CHAT_MODEL = "qwen3:0.6b"


class OllamaError(RuntimeError):
    """An Ollama request failed or returned unusable data."""


class OllamaClient:
    def __init__(self, model: str = DEFAULT_EMBEDDING_MODEL, *, timeout: float = 30) -> None:
        """Choose a model available on local Ollama.
        Store the timeout for requests to the local service.
        """
        self._model = model
        self._timeout = timeout

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed a batch of texts with one local HTTP request.
        Return one finite, fixed-size vector per text in input order.
        """
        if isinstance(texts, str):
            raise TypeError("Expected a sequence of texts to embed")
        batch = list(texts)
        if any(not isinstance(text, str) for text in batch):
            raise TypeError("Expected a sequence of texts to embed")
        if not batch:
            return []

        reply = self._request("/api/embed", {"input": batch}, "embedding")
        return _read_embeddings(reply, len(batch))

    def chat(
        self, messages: Sequence[dict[str, object]], tools: Sequence[dict[str, object]]
    ) -> dict[str, object]:
        """Send one Ollama chat turn with the supplied local tool definitions.
        Return the assistant message including any native tool calls.
        """
        reply = self._request(
            "/api/chat",
            {"messages": list(messages), "tools": list(tools), "stream": False},
            "chat",
        )
        message = reply.get("message") if isinstance(reply, dict) else None
        if not isinstance(message, dict) or message.get("role") != "assistant":
            raise OllamaError("Ollama returned no assistant chat message")
        if not isinstance(message.get("content", ""), str) or not isinstance(
            message.get("tool_calls", []), list
        ):
            raise OllamaError("Ollama returned an invalid assistant chat message")
        return message

    def _request(self, endpoint: str, payload: dict[str, object], operation: str) -> object:
        """Send one JSON request directly to Ollama on the loopback interface.
        Distinguish timeouts, rejected requests and invalid responses.
        """
        body = json.dumps({"model": self._model, **payload}).encode("utf-8")
        try:
            with closing(HTTPConnection("127.0.0.1", 11434, timeout=self._timeout)) as connection:
                connection.request(
                    "POST",
                    endpoint,
                    body=body,
                    headers={"Content-Type": "application/json", "Accept": "application/json"},
                )
                response = connection.getresponse()
                if not 200 <= response.status < 300:
                    raise OllamaError(
                        f"Ollama rejected the {operation} request for {self._model} "
                        f"(HTTP {response.status})"
                    )
                body = response.read()
        except TimeoutError:
            raise OllamaError(f"Ollama {operation} request timed out") from None
        except (OSError, HTTPException):
            raise OllamaError("Could not complete a request to local Ollama") from None

        try:
            return json.loads(body)
        except (json.JSONDecodeError, UnicodeDecodeError):
            raise OllamaError("Ollama returned invalid JSON") from None


def _read_embeddings(reply: object, expected_count: int) -> list[list[float]]:
    """Validate the shape and numeric values of the embedding response.
    Preserve the order of vectors while converting their entries to floats.
    """
    vectors = reply.get("embeddings") if isinstance(reply, dict) else None
    if not isinstance(vectors, list):
        raise OllamaError("Ollama response is missing an embeddings array")
    if len(vectors) != expected_count:
        raise OllamaError(f"Ollama returned {len(vectors)} vectors for {expected_count} texts")

    embeddings: list[list[float]] = []
    for vector in vectors:
        if not isinstance(vector, list) or not vector:
            raise OllamaError("Ollama embeddings must be nonempty vectors")
        if embeddings and len(vector) != len(embeddings[0]):
            raise OllamaError("Ollama returned vectors with different dimensions")
        if any(type(value) not in (int, float) for value in vector):
            raise OllamaError("Ollama embeddings must contain finite numbers")
        try:
            values = [float(value) for value in vector]
        except OverflowError:
            raise OllamaError("Ollama embeddings must contain finite numbers") from None
        if not all(map(isfinite, values)):
            raise OllamaError("Ollama embeddings must contain finite numbers")
        embeddings.append(values)
    return embeddings
