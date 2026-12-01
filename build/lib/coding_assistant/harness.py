"""Model requests and workspace tool dispatch."""

import json
from collections.abc import Callable, Mapping
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from subprocess import CompletedProcess, TimeoutExpired
from typing import Literal, TypedDict, cast

from .respan_tracing import RespanTrace
from .workspace import Workspace


class ToolParameters(TypedDict):
    type: Literal["object"]
    properties: dict[str, dict[str, str]]
    required: list[str]
    additionalProperties: Literal[False]


class ToolDefinition(TypedDict):
    name: str
    description: str
    parameters: ToolParameters


READ_FILE_TOOL: ToolDefinition = {
    "name": "read_file",
    "description": "Read an existing UTF-8 file in the workspace.",
    "parameters": {
        "type": "object",
        "properties": {"path": {"type": "string"}},
        "required": ["path"],
        "additionalProperties": False,
    },
}

TOOLS: tuple[ToolDefinition, ...] = (
    READ_FILE_TOOL,
    {
        "name": "write_file",
        "description": (
            "Create a file with its full contents. For a requested edit, "
            "read the existing file first and set overwrite to true."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "content": {"type": "string"},
                "overwrite": {"type": "boolean"},
            },
            "required": ["path", "content"],
            "additionalProperties": False,
        },
    },
    {
        "name": "run_tests",
        "description": "Run the unittest tests in a Python file and return the output.",
        "parameters": {
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"],
            "additionalProperties": False,
        },
    },
)

DIFF_TOOLS: tuple[ToolDefinition, ...] = (
    READ_FILE_TOOL,
    {
        "name": "propose_diff",
        "description": "Preview a unified diff for one existing file and apply it with user approval.",
        "parameters": {
            "type": "object",
            "properties": {"path": {"type": "string"}, "diff": {"type": "string"}},
            "required": ["path", "diff"],
            "additionalProperties": False,
        },
    },
)

SYSTEM_PROMPT = (
    "Implement the developer's request in the selected workspace using the available tools. "
    "Keep the demo program and its unit tests in one runnable Python source file. "
    "For a requested edit, read the existing file and write the complete updated contents. "
    "Run the unit tests after writing and summarize the outcome."
)

DIFF_SYSTEM_PROMPT = (
    "Read the file the developer wants to edit with read_file. "
    "Send the requested changes as a unified diff in a propose_diff tool call. "
    "Use a/ and b/ in the file headers and include hunk context, without Markdown fences. "
    "The tool previews the change before seeking approval. Summarize the actual tool result. "
    "If the user declines, finish without proposing another change."
)


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: Mapping[str, object]


@dataclass(frozen=True)
class Message:
    role: Literal["system", "user", "assistant", "tool"]
    content: str = ""
    tool_calls: tuple[ToolCall, ...] = ()
    tool_call_id: str | None = None
    reasoning_details: tuple[dict[str, object], ...] = ()


ModelClient = Callable[[str, tuple[Message, ...], tuple[ToolDefinition, ...]], Message]
DiffPreview = Callable[[str, str], bool | None]
DiffResultHandler = Callable[[Mapping[str, object]], None]
DEFAULT_MODEL_CALL_LIMIT = 10


@dataclass(frozen=True)
class RunSummary:
    model_call_limit: int
    model_calls_made: int
    stop_reason: str


class HarnessRunError(RuntimeError):
    def __init__(self, message: str, summary: RunSummary) -> None:
        """Report a run failure with its user-facing error message.
        Preserve the calls made and the reason the run stopped.
        """
        super().__init__(message)
        self.summary = summary


@dataclass(frozen=True)
class HarnessResult:
    response: str
    test_runs: tuple[CompletedProcess[str], ...]
    summary: RunSummary
    diff_applied: bool = False


def run_harness(
    workspace: Workspace,
    model_id: str,
    prompt: str,
    model_client: ModelClient,
    *,
    max_turns: int = DEFAULT_MODEL_CALL_LIMIT,
    on_diff_preview: DiffPreview | None = None,
    on_diff_result: DiffResultHandler | None = None,
    trace: RespanTrace | None = None,
) -> HarnessResult:
    """Run the model's tools and request approval for unified diffs.
    Return the final answer, captured test runs, and whether a diff was applied.
    """
    tools = DIFF_TOOLS if on_diff_preview is not None else TOOLS
    instructions = DIFF_SYSTEM_PROMPT if on_diff_preview is not None else SYSTEM_PROMPT
    messages = [Message("system", instructions), Message("user", prompt)]
    test_runs: list[CompletedProcess[str]] = []
    file_versions: dict[Path, bytes] = {}
    diff_applied = False
    calls_made = 0

    for calls_made in range(1, max_turns + 1):
        model_span = (
            trace.span(
                "model.call",
                {
                    "traceloop.span.kind": "chat",
                    "gen_ai.system": "openrouter",
                    "gen_ai.request.model": model_id,
                    "codepilot.model_call": calls_made,
                },
            )
            if trace is not None
            else nullcontext()
        )
        try:
            with model_span as attributes:
                reply = model_client(model_id, tuple(messages), tools)
                if attributes is not None and reply.tool_calls:
                    attributes["codepilot.tool_call_ids"] = ",".join(
                        call.id for call in reply.tool_calls
                    )
        except (OSError, RuntimeError) as error:
            reason = str(error) or type(error).__name__
            raise HarnessRunError(
                reason, RunSummary(max_turns, calls_made, reason)
            ) from error
        if not reply.tool_calls:
            if not reply.content.strip():
                reason = "Model returned an empty final reply"
                raise HarnessRunError(reason, RunSummary(max_turns, calls_made, reason))
            summary = RunSummary(
                max_turns, calls_made, "Model returned a final response"
            )
            return HarnessResult(reply.content, tuple(test_runs), summary, diff_applied)

        messages.append(reply)
        for call in reply.tool_calls:
            tool_span = (
                trace.span(
                    f"tool.{call.name}",
                    {
                        "traceloop.span.kind": "tool",
                        "gen_ai.tool.name": call.name,
                        "gen_ai.tool.call.id": call.id,
                        "codepilot.model_call": calls_made,
                    },
                )
                if trace is not None
                else nullcontext()
            )
            try:
                with tool_span as attributes:
                    result = _run_tool(
                        workspace,
                        call,
                        test_runs,
                        file_versions,
                        on_diff_preview=on_diff_preview,
                    )
                    if attributes is not None:
                        if result.get("applied") is False:
                            attributes["codepilot.outcome"] = "declined"
                        elif result.get("returncode", 0) != 0:
                            attributes["codepilot.outcome"] = "failed"
            except (
                OSError,
                ValueError,
                TypeError,
                RuntimeError,
                TimeoutExpired,
            ) as error:
                result = {"error": str(error)}
            if call.name == "propose_diff" and on_diff_preview is not None:
                diff_applied = diff_applied or result.get("applied") is True
                if on_diff_result is not None:
                    on_diff_result(result)
            messages.append(Message("tool", json.dumps(result), tool_call_id=call.id))

    raise HarnessRunError(
        f"Model did not finish within {max_turns} turns",
        RunSummary(max_turns, calls_made, "Model call limit reached"),
    )


def _run_tool(
    workspace: Workspace,
    call: ToolCall,
    test_runs: list[CompletedProcess[str]],
    file_versions: dict[Path, bytes],
    *,
    on_diff_preview: DiffPreview | None = None,
) -> dict[str, object]:
    """Validate a model request against the advertised tool schema.
    Dispatch the requested workspace operation and prepare its result.
    """
    tools = DIFF_TOOLS if on_diff_preview is not None else TOOLS
    definition = next((tool for tool in tools if tool["name"] == call.name), None)
    if definition is None:
        raise ValueError(f"Unknown tool ({call.name})")

    parameters = definition["parameters"]
    missing = set(parameters["required"]) - call.arguments.keys()
    if missing:
        raise ValueError(f"Missing tool arguments ({', '.join(sorted(missing))})")

    types = {"string": str, "boolean": bool}
    for name, value in call.arguments.items():
        property_schema = parameters["properties"].get(name)
        if property_schema is None:
            raise ValueError(f"Unexpected tool argument ({name})")
        expected_type = property_schema["type"]
        if not isinstance(value, types[expected_type]):
            raise TypeError(f"{name} must be a {expected_type}")

    path = cast(str, call.arguments["path"])
    if call.name == "read_file":
        target, content, text = workspace.read_file_version(path)
        file_versions[target] = content
        return {"content": text}
    if call.name == "propose_diff" and on_diff_preview is not None:
        diff = cast(str, call.arguments["diff"])
        if not path.strip() or not diff.strip():
            raise ValueError("A diff proposal requires a non-empty path and diff")
        approval = on_diff_preview(path, diff)
        if approval is True:
            workspace.apply_diff(path, diff, file_versions)
            return {"path": path, "applied": True}
        if approval is False:
            return {
                "path": path,
                "applied": False,
                "reason": "User declined the change.",
            }
        return {"path": path, "previewed": True}
    if call.name == "write_file":
        content = cast(str, call.arguments["content"])
        overwrite = cast(bool, call.arguments.get("overwrite", False))
        workspace.write_file(path, content, overwrite=overwrite)
        return {"path": path, "written": True}

    result = workspace.run_tests(path)
    test_runs.append(result)
    return {
        "stdout": result.stdout,
        "stderr": result.stderr,
        "returncode": result.returncode,
    }
