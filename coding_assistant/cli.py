"""Terminal entry point for the coding assistant."""

import argparse
import os
from pathlib import Path

from .harness import run_harness
from .openrouter_client import OpenRouterClient
from .workspace import Workspace


def _print_diff_preview(path: str, diff: str) -> None:
    """Print the proposal heading and its unified diff.
    Flush the preview before the next model request.
    """
    print(f"Proposed changes for {path}")
    print(diff, end="" if diff.endswith("\n") else "\n", flush=True)


def main() -> int:
    """Validate the terminal request and run it through the harness.
    Display the model response and tests, and return the command's status.
    """
    parser = argparse.ArgumentParser(
        prog="codepilot",
        description="Accept a coding request for a project workspace.",
    )
    parser.add_argument("--model", required=True, help="Model ID to use.")
    parser.add_argument(
        "--workspace",
        type=Path,
        default=Path("."),
        help="Project directory. Defaults to the current directory.",
    )
    parser.add_argument(
        "--edit-mode",
        choices=("full", "diff"),
        default="full",
        help="Write full files or preview a unified diff. Defaults to full.",
    )
    parser.add_argument(
        "prompt", help="What you want the assistant to build or change."
    )
    args = parser.parse_args()

    if not args.model.strip():
        parser.error("--model must be a non-empty model ID")
    if not args.prompt.strip():
        parser.error("prompt must be non-empty")

    workspace = args.workspace.expanduser()
    if not workspace.is_dir():
        parser.error(f"workspace must be an existing directory ({workspace})")

    api_key = os.environ.get("OPENROUTER_API_KEY", "")
    if not api_key.strip():
        parser.exit(1, f"{parser.prog}: error: set OPENROUTER_API_KEY before running\n")

    try:
        client = OpenRouterClient(api_key)
        result = run_harness(
            Workspace(workspace.resolve()),
            args.model,
            args.prompt,
            client,
            on_diff_preview=_print_diff_preview if args.edit_mode == "diff" else None,
        )
    except (OSError, RuntimeError) as error:
        parser.exit(1, f"{parser.prog}: error: {error}\n")

    print(result.response)
    for index, test_run in enumerate(result.test_runs, start=1):
        print(f"\nUnit test run {index} (exit code {test_run.returncode})")
        for output in (test_run.stdout, test_run.stderr):
            if output:
                print(output.rstrip("\n"))

    return int(bool(result.test_runs and result.test_runs[-1].returncode))
