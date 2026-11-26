"""Terminal entry point for the coding assistant."""

import argparse
from pathlib import Path


def main() -> None:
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
    parser.add_argument("prompt", help="What you want the assistant to build or change.")
    args = parser.parse_args()

    if not args.model.strip():
        parser.error("--model must be a non-empty model ID")
    if not args.prompt.strip():
        parser.error("prompt must be non-empty")

    workspace = args.workspace.expanduser()
    if not workspace.is_dir():
        parser.error(f"workspace must be an existing directory ({workspace})")

    print("Request preview (harness pending)")
    print(f"Model: {args.model}")
    print(f"Workspace: {workspace.resolve()}")
    print(f"Prompt: {args.prompt}")
