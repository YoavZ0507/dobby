"""Collect a Codepilot run and send it to Respan as OTLP JSON."""

import json
from collections.abc import Iterator
from contextlib import contextmanager
from http.client import HTTPException
from secrets import token_hex
from time import time_ns
from urllib.error import HTTPError
from urllib.request import Request, urlopen

RESPAN_TRACES_URL = "https://api.respan.ai/api/v2/traces"
RUN_NAME = "codepilot.run"


class RespanExportError(RuntimeError):
    """The trace could not be delivered to Respan."""


class RespanTrace:
    def __init__(self, api_key: str) -> None:
        """Start a trace for one Codepilot run.
        Keep the exporter credential separate from the span data.
        """
        self._api_key = api_key
        self._trace_id = token_hex(16)
        self._root_id = token_hex(8)
        self._started_at = time_ns()
        self._spans: list[dict[str, object]] = []

    @contextmanager
    def span(
        self, name: str, attributes: dict[str, str | int]
    ) -> Iterator[dict[str, str | int]]:
        """Record one model request or tool execution within the run.
        Record the exception type on failure without including its content.
        """
        span_id = token_hex(8)
        started_at = time_ns()
        try:
            yield attributes
        except BaseException as error:
            attributes["error.type"] = type(error).__name__
            attributes["codepilot.outcome"] = "failed"
            raise
        finally:
            attributes.setdefault("codepilot.outcome", "succeeded")
            span = self._encode_span(name, span_id, started_at, attributes)
            span["parentSpanId"] = self._root_id
            self._spans.append(span)

    def export(self, *, succeeded: bool) -> None:
        """Finish the run span and deliver its full trace in one request.
        Raise a sanitized error when the server rejects the export.
        """
        root = self._encode_span(
            RUN_NAME,
            self._root_id,
            self._started_at,
            {
                "traceloop.span.kind": "workflow",
                "codepilot.outcome": "succeeded" if succeeded else "failed",
            },
        )
        payload = {
            "resourceSpans": [
                {
                    "resource": {
                        "attributes": [
                            {
                                "key": "service.name",
                                "value": {"stringValue": "codepilot"},
                            }
                        ]
                    },
                    "scopeSpans": [
                        {"scope": {"name": "codepilot"}, "spans": [root, *self._spans]}
                    ],
                }
            ]
        }
        request = Request(
            RESPAN_TRACES_URL,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self._api_key}",
                "Content-Type": "application/json",
                "Accept": "application/json",
            },
            method="POST",
        )
        try:
            with urlopen(request, timeout=5) as response:
                body = response.read()
        except HTTPError as error:
            error.close()
            raise RespanExportError(
                f"Respan rejected the trace (HTTP {error.code})"
            ) from None
        except (OSError, HTTPException, ValueError):
            raise RespanExportError("Could not send the trace to Respan") from None

        if body:
            try:
                acknowledgement = json.loads(body)
            except (json.JSONDecodeError, UnicodeDecodeError):
                raise RespanExportError(
                    "Respan returned an invalid trace acknowledgement"
                ) from None
            if not isinstance(acknowledgement, dict):
                raise RespanExportError(
                    "Respan returned an invalid trace acknowledgement"
                )
            partial = acknowledgement.get("partialSuccess")
            if isinstance(partial, dict) and partial.get("rejectedSpans") not in (
                None,
                0,
                "0",
            ):
                raise RespanExportError("Respan rejected some trace spans")

    def _encode_span(
        self, name: str, span_id: str, started_at: int, attributes: dict[str, str | int]
    ) -> dict[str, object]:
        """Encode a completed span using OTLP JSON field names.
        Give all spans in the run the same trace ID and workflow name.
        """
        return {
            "traceId": self._trace_id,
            "spanId": span_id,
            "name": name,
            "startTimeUnixNano": str(started_at),
            "endTimeUnixNano": str(time_ns()),
            "status": {"code": 2 if attributes["codepilot.outcome"] == "failed" else 1},
            "attributes": [
                {
                    "key": key,
                    "value": {"intValue": str(value)}
                    if isinstance(value, int)
                    else {"stringValue": value},
                }
                for key, value in {
                    "traceloop.workflow.name": RUN_NAME,
                    **attributes,
                }.items()
            ],
        }
