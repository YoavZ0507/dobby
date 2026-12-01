"""Terminal entry point for the coding assistant."""

import argparse
import os
import sys
from collections.abc import Mapping
from pathlib import Path
from time import perf_counter

from .harness import DEFAULT_MODEL_CALL_LIMIT, HarnessRunError, RunSummary, run_harness
from .openrouter_client import OpenRouterClient
from .respan_tracing import RespanExportError, RespanTrace
from .workspace import Workspace


def _confirm_diff(path: str, diff: str) -> bool:
    """Print the proposal and ask whether it should be applied.
    Accept an explicit yes; an empty or closed input declines the edit.
    """
    print(f"Proposed changes for {path}")
    print(diff, end="" if diff.endswith("\n") else "\n", flush=True)
    try:
        return input("Apply these changes? [y/N] ").strip().lower() in ("y", "yes")
    except EOFError:
        return False


def _print_diff_result(result: Mapping[str, object]) -> None:
    """Print the recorded outcome of a proposed edit.
    Show validation and application errors directly to the user.
    """
    if result.get("applied") is True:
        print(f"Applied changes to {result['path']}")
    elif "error" in result:
        print(f"Diff not applied. {result['error']}", file=sys.stderr)
    elif "reason" in result:
        print(f"Diff not applied. {result['reason']}")


def _print_run_summary(summary: RunSummary) -> None:
    """Print the call limit and the number of model requests attempted.
    Show the reason the harness stopped.
    """
    print("\nRun summary")
    print(f"  Model call limit: {summary.model_call_limit}")
    print(f"  Model calls made: {summary.model_calls_made}")
    print(f"  Stop reason: {summary.stop_reason}")


def _print_run_metrics(client: OpenRouterClient | None, elapsed: float) -> None:
    """Print the totals and wall-clock duration for this run.
    Label missing measurements and keep reported costs below one cent visible.
    """
    tokens, cost = client.usage_totals() if client is not None else (None, None)
    formatted_cost = "unavailable"
    if cost is not None:
        whole, _, fraction = format(cost, "f").partition(".")
        formatted_cost = f"${whole}.{fraction.ljust(2, '0')}"

    print("\nRun metrics")
    print(f"  Output tokens: {tokens if tokens is not None else 'unavailable'}")
    print(f"  Elapsed time: {elapsed:.2f} s")
    print(f"  Cost: {formatted_cost}")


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
        help="Write full files or preview and approve a unified diff. Defaults to full.",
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

    respan_key = os.environ.get("RESPAN_API_KEY", "").strip()
    trace = RespanTrace(respan_key) if respan_key else None
    exit_code = 1
    try:
        exit_code = _run_command(parser, args, workspace, api_key, trace)
    finally:
        if trace is not None:
            try:
                trace.export(succeeded=exit_code == 0)
            except RespanExportError as error:
                print(f"codepilot: warning: {error}", file=sys.stderr)
    return exit_code


def _run_command(
    parser: argparse.ArgumentParser,
    args: argparse.Namespace,
    workspace: Path,
    api_key: str,
    trace: RespanTrace | None,
) -> int:
    """Run the validated request and report its summary, tests, and metrics.
    Return a shell status that reflects the edit and test results.
    """
    diff_mode = args.edit_mode == "diff"
    client = None
    started_at = perf_counter()
    try:
        client = OpenRouterClient(api_key)
        result = run_harness(
            Workspace(workspace.resolve()),
            args.model,
            args.prompt,
            client,
            on_diff_preview=_confirm_diff if diff_mode else None,
            on_diff_result=_print_diff_result if diff_mode else None,
            trace=trace,
        )
    except (OSError, RuntimeError) as error:
        elapsed = perf_counter() - started_at
        print(f"{parser.prog}: error: {error}", file=sys.stderr)
        summary = (
            error.summary
            if isinstance(error, HarnessRunError)
            else RunSummary(DEFAULT_MODEL_CALL_LIMIT, 0, str(error))
        )
        _print_run_summary(summary)
        _print_run_metrics(client, elapsed)
        parser.exit(1)

    elapsed = perf_counter() - started_at
    print(result.response)
    for index, test_run in enumerate(result.test_runs, start=1):
        print(f"\nUnit test run {index} (exit code {test_run.returncode})")
        for output in (test_run.stdout, test_run.stderr):
            if output:
                print(output.rstrip("\n"))
    _print_run_summary(result.summary)
    _print_run_metrics(client, elapsed)

    if diff_mode and not result.diff_applied:
        return 1
    return int(bool(result.test_runs and result.test_runs[-1].returncode))
