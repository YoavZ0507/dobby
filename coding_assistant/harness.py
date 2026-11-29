"""Model requests and workspace tool dispatch for milestone 1."""

import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from subprocess import CompletedProcess, TimeoutExpired
from typing import Literal, TypedDict, cast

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


TOOLS: tuple[ToolDefinition, ...] = (
    {
        "name": "read_file",
        "description": "Read an existing UTF-8 file in the workspace.",
        "parameters": {
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"],
            "additionalProperties": False,
        },
    },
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

SYSTEM_PROMPT = (
    "Implement the developer's request in the selected workspace using the available tools. "
    "Keep the demo program and its unit tests in one runnable Python source file. "
    "For a requested edit, read the existing file and write the complete updated contents. "
    "Run the unit tests after writing and summarize the outcome."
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


@dataclass(frozen=True)
class HarnessResult:
    response: str
    test_runs: tuple[CompletedProcess[str], ...]


def run_harness(
    workspace: Workspace,
    model_id: str,
    prompt: str,
    model_client: ModelClient,
    *,
    max_turns: int = 10,
) -> HarnessResult:
    """Send a request to the selected model and run its tool calls.
    Return the final answer and captured test runs within the turn limit.
    """
    messages = [Message("system", SYSTEM_PROMPT), Message("user", prompt)]
    test_runs: list[CompletedProcess[str]] = []
    file_versions: dict[Path, bytes] = {}

    for _ in range(max_turns):
        reply = model_client(model_id, tuple(messages), TOOLS)
        if not reply.tool_calls:
            if not reply.content.strip():
                raise RuntimeError("Model returned an empty final reply")
            return HarnessResult(reply.content, tuple(test_runs))

        messages.append(reply)
        for call in reply.tool_calls:
            try:
                result = _run_tool(workspace, call, test_runs, file_versions)
            except (
                OSError,
                ValueError,
                TypeError,
                RuntimeError,
                TimeoutExpired,
            ) as error:
                result = {"error": str(error)}
            messages.append(Message("tool", json.dumps(result), tool_call_id=call.id))

    raise RuntimeError(f"Model did not finish within {max_turns} turns")


def _run_tool(
    workspace: Workspace,
    call: ToolCall,
    test_runs: list[CompletedProcess[str]],
    file_versions: dict[Path, bytes],
) -> dict[str, object]:
    """Validate a model request against the advertised tool schema.
    Dispatch the requested workspace operation and prepare its result.
    """
    definition = next((tool for tool in TOOLS if tool["name"] == call.name), None)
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
