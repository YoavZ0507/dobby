"""Read issues through GitHub's hosted MCP server."""

import json
import re
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from http.client import HTTPException
from pathlib import Path
from typing import BinaryIO
from urllib.error import HTTPError
from urllib.request import HTTPRedirectHandler, Request, build_opener

_ENDPOINT = "https://api.githubcopilot.com/mcp/"
_PROTOCOL_VERSION = "2025-06-18"
_SUPPORTED_VERSIONS = {"2025-03-26", _PROTOCOL_VERSION, "2025-11-25"}
_MAX_RESPONSE_BYTES = 512 * 1024
_REPOSITORY = re.compile(r"([A-Za-z0-9][A-Za-z0-9-]*)/([A-Za-z0-9_.-]+)")


class GitHubMCPError(RuntimeError):
    """Report a GitHub MCP configuration, transport, or protocol failure.
    Keep the error safe to show in the terminal and to the model.
    """


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl) -> None:
        """Reject redirects from the configured GitHub endpoint.
        Keep the authorization header and session ID on that endpoint only.
        """


def _read_reply(stream: BinaryIO, content_type: str, request_id: int) -> dict[str, object]:
    """Read a bounded JSON response or the matching response in an SSE stream.
    Ignore SSE notifications and stop as soon as the requested reply arrives.
    """
    try:
        if content_type == "application/json":
            payload = stream.read(_MAX_RESPONSE_BYTES + 1)
            if len(payload) <= _MAX_RESPONSE_BYTES:
                reply = json.loads(payload)
                if isinstance(reply, dict) and reply.get("id") == request_id:
                    return reply
        elif content_type == "text/event-stream":
            remaining = _MAX_RESPONSE_BYTES
            data: list[bytes] = []
            while remaining > 0:
                line = stream.readline(remaining + 1)
                if not line:
                    break
                remaining -= len(line)
                if remaining < 0:
                    break
                line = line.rstrip(b"\r\n")
                if line.startswith(b"data:"):
                    data.append(line[5:].removeprefix(b" "))
                elif not line and data:
                    reply = json.loads(b"\n".join(data))
                    if isinstance(reply, dict) and reply.get("id") == request_id:
                        return reply
                    data.clear()
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise GitHubMCPError("GitHub MCP returned malformed JSON.") from error
    raise GitHubMCPError("GitHub MCP returned no matching response within the response size limit.")


class GitHubMCP:
    def __init__(self, config: Path, token: str) -> None:
        """Read the repository from a resolved config file and retain the GitHub token.
        Initialize the transport without contacting GitHub.
        """
        if not re.fullmatch(r"[!-~]+", token):
            raise GitHubMCPError("Set GITHUB_MCP_TOKEN to a GitHub personal access token.")
        try:
            settings = json.loads(config.read_text(encoding="utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise GitHubMCPError("GitHub MCP config must be a UTF-8 JSON file.") from error
        repository = settings.get("repository") if isinstance(settings, dict) else None
        match = _REPOSITORY.fullmatch(repository) if isinstance(repository, str) else None
        if match is None or match[2] in {".", ".."} or set(settings) != {"repository"}:
            raise GitHubMCPError('GitHub MCP config must contain only {"repository": "OWNER/REPO"}.')
        self._owner, self._repo = match.groups()
        self.repository = repository
        self._token = token
        self._opener = build_opener(_NoRedirect())
        self._protocol: str | None = None
        self._session: str | None = None
        self._request_id = 0

    @contextmanager
    def connected(self) -> Iterator[None]:
        """Negotiate a GitHub MCP session and confirm that issue lookup is available.
        Release the server session when the Dobby run ends, including on failure.
        """
        try:
            initialize = self._rpc("initialize", {
                "protocolVersion": _PROTOCOL_VERSION, "capabilities": {},
                "clientInfo": {"name": "dobby", "version": "0.1.0"},
            })
            protocol = initialize.get("protocolVersion")
            if not isinstance(protocol, str) or protocol not in _SUPPORTED_VERSIONS:
                raise GitHubMCPError("GitHub MCP selected an unsupported protocol version.")
            self._protocol = protocol
            self._rpc("notifications/initialized", notify=True)
            tools = self._rpc("tools/list").get("tools")
            if not isinstance(tools, list) or not any(
                isinstance(tool, dict) and tool.get("name") == "issue_read" for tool in tools
            ):
                raise GitHubMCPError("GitHub MCP did not provide the issue_read tool.")
            yield
        finally:
            if self._session is not None:
                with suppress(GitHubMCPError):
                    self._exchange(None, None)
            self._session = self._protocol = None

    def read_issue(self, number: int) -> dict[str, object]:
        """Read one issue from the repo selected by the user.
        Keep the MCP result under its own key in the model's tool response.
        """
        if number < 1:
            raise ValueError("issue_number must be a positive integer")
        result = self._rpc("tools/call", {
            "name": "issue_read",
            "arguments": {"owner": self._owner, "repo": self._repo, "issue_number": number, "method": "get"},
        })
        issue = {key: result[key] for key in ("content", "structuredContent") if key in result}
        if result.get("isError") is True:
            return {"error": "GitHub MCP could not read the issue.", "issue": issue}
        return {"issue": issue}

    def _rpc(
        self, method: str, params: dict[str, object] | None = None, *, notify: bool = False,
    ) -> dict[str, object]:
        """Build a JSON-RPC request or notification and send it to GitHub.
        Require a successful object result for requests that expect a reply.
        """
        payload: dict[str, object] = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            payload["params"] = params
        request_id = None
        if not notify:
            self._request_id += 1
            request_id = self._request_id
            payload["id"] = request_id
        reply = self._exchange(payload, request_id)
        result = reply.get("result")
        if notify:
            return {}
        if reply.get("jsonrpc") != "2.0" or "error" in reply or not isinstance(result, dict):
            raise GitHubMCPError(f"GitHub MCP failed to complete {method}.")
        return result

    def _exchange(self, payload: dict[str, object] | None, request_id: int | None) -> dict[str, object]:
        """Send a POST or terminate a negotiated session with DELETE.
        Translate transport failures without exposing headers or response bodies.
        """
        headers = {
            "Authorization": f"Bearer {self._token}",
            "Accept": "application/json, text/event-stream",
            "X-MCP-Readonly": "true",
            "X-MCP-Tools": "issue_read",
        }
        if self._protocol is not None:
            headers["MCP-Protocol-Version"] = self._protocol
        if self._session is not None:
            headers["Mcp-Session-Id"] = self._session
        data = None
        if payload is not None:
            headers["Content-Type"] = "application/json"
            data = json.dumps(payload).encode("utf-8")
        request = Request(_ENDPOINT, data=data, headers=headers, method="DELETE" if payload is None else "POST")
        try:
            with self._opener.open(request, timeout=15) as response:
                if request_id is None:
                    return {}
                if payload is not None and payload["method"] == "initialize":
                    session = response.headers.get("Mcp-Session-Id")
                    if session is not None and not re.fullmatch(r"[!-~]+", session):
                        raise GitHubMCPError("GitHub MCP returned an invalid session ID.")
                    self._session = session
                return _read_reply(response, response.headers.get_content_type(), request_id)
        except HTTPError as error:
            error.close()
            detail = " Check GITHUB_MCP_TOKEN and repository access." if error.code in (401, 403) else ""
            raise GitHubMCPError(f"GitHub MCP returned HTTP {error.code}.{detail}") from error
        except (OSError, HTTPException) as error:
            raise GitHubMCPError("Could not communicate with GitHub MCP.") from error
