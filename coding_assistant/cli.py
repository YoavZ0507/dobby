"""Terminal entry point for the coding assistant."""

import argparse
import os
import re
import sys
from collections.abc import Mapping
from contextlib import nullcontext
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from shlex import join
from subprocess import TimeoutExpired
from time import perf_counter

from .code_search import search_code
from .document_cli import run_docs
from .github_mcp import GitHubMCP
from .harness import (
    DEFAULT_MODEL_CALL_LIMIT,
    HarnessRunError,
    InteractiveWorkflow,
    RunSummary,
    TestRun,
    ToolCall,
    run_harness,
)
from .ollama_client import DEFAULT_EMBEDDING_MODEL, OllamaClient
from .openrouter_client import DEFAULT_OPENROUTER_MODEL, OpenRouterClient
from .replay_client import ReplayClient
from .respan_tracing import RespanExportError, RespanTrace
from .run_changes import RunChanges
from .suite_runner import SuiteResult, run_test_suite, snapshot_test_suite
from .undo_store import UndoStore, checked_file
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


def _confirm_creation(path: str, content: str) -> bool:
    """Preview the exact text proposed for a new file.
    Require an explicit confirmation before the harness writes it.
    """
    print(f"Proposed new file {path!r}")
    return _confirm_contents(content, "Create this file? [y/N] ")


def _confirm_replacement(path: str, content: str) -> bool:
    """Identify a full-file replacement and show the proposed contents.
    Require separate approval before the existing file is overwritten.
    """
    print(f"Proposed full replacement for {path!r}")
    return _confirm_contents(content, "Replace this file? [y/N] ")


def _confirm_contents(content: str, prompt: str) -> bool:
    """Print proposed file contents with terminal control characters escaped.
    Return whether the user explicitly accepted the write.
    """
    preview = re.sub(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]", lambda match: ascii(match[0])[1:-1], content)
    print(preview, end="" if preview.endswith("\n") else "\n", flush=True)
    try:
        return input(prompt).strip().lower() in ("y", "yes")
    except EOFError:
        return False


def _print_diff_result(result: Mapping[str, object], *, debug: bool = False) -> None:
    """Print the recorded outcome of a proposed edit.
    Show validation and application errors directly to the user.
    """
    if result.get("applied") is True:
        print(f"Applied changes to {result['path']}")
    elif "error" in result:
        print(f"Diff not applied. {result['error']}", file=sys.stderr)
        if debug and "rejected_diff" in result:
            print(
                f"Rejected diff for {result.get('path')!r} (escaped): "
                f"{result['rejected_diff']!r}",
                file=sys.stderr,
            )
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


def _test_suite_directory(value: str) -> Path:
    """Resolve the directory selected for the program's test suite.
    Report invalid selections as command-line usage errors.
    """
    if not value.strip():
        raise argparse.ArgumentTypeError("expected an existing test suite directory")
    try:
        directory = Path(value).expanduser().resolve()
        if directory.is_dir():
            return directory
    except (OSError, RuntimeError) as error:
        raise argparse.ArgumentTypeError(
            f"could not resolve test suite directory ({value})"
        ) from error
    raise argparse.ArgumentTypeError(
        f"expected an existing test suite directory ({value})"
    )


def _run_selected_suite(workspace: Path, suite: Path) -> int:
    """Run the selected suite and print its shell command and test report.
    Return a failure status when tests fail or the run cannot be verified.
    """
    print(f"Test suite: {suite}")
    result = run_test_suite(workspace.resolve(), suite)
    _print_suite_result(result)
    return int(not result.verified)


def _print_suite_result(result: SuiteResult) -> None:
    """Display the selected suite's command and outcome.
    Include unittest's named failure diagnostics when available.
    """
    print(f"Test command: {join(result.command)}")
    print(f"Timeout: {result.timeout} s")
    print(
        f"Exit code: {result.returncode if result.returncode is not None else 'unavailable'}"
    )
    print(f"Passed: {result.passed if result.passed is not None else 'unavailable'}")
    print(f"Failed: {result.failed if result.failed is not None else 'unavailable'}")
    for output in (result.stdout, result.stderr):
        if output:
            print(output.rstrip("\n"))
    if result.unverified_reason is not None:
        print(f"Unverified: {result.unverified_reason}")


def _print_test_runs(test_runs: tuple[TestRun, ...]) -> None:
    """Display test results in the order the harness ran them.
    Use the isolated suite report when a developer-selected suite is active.
    """
    for index, test_run in enumerate(test_runs, start=1):
        if isinstance(test_run, SuiteResult):
            print(f"\nTest suite run {index}")
            _print_suite_result(test_run)
        else:
            print(f"\nUnit test run {index} (exit code {test_run.returncode})")
            for output in (test_run.stdout, test_run.stderr):
                if output:
                    print(output.rstrip("\n"))


def _print_run_changes(changes: RunChanges, test_runs: tuple[TestRun, ...] | None = None) -> None:
    """Print net applied changes alongside the latest available test result.
    Keep the file list visible even if Git cannot render the unified diff.
    """
    print("\nChanges applied in this run")
    files = changes.files()
    if not files:
        print("  No net file changes.")
    for path, (before, _) in files.items():
        status = "Created" if before is None else "Modified"
        print(f"  {status}: {path.as_posix()!r}")
    try:
        diff = changes.diff()
    except (OSError, RuntimeError, TimeoutExpired) as error:
        print(f"  Diff unavailable: {error}")
    else:
        if diff:
            print(diff, end="")
    if test_runs is None:
        return
    if not test_runs:
        print("Last test run: no tests ran.")
        return
    last_test = test_runs[-1]
    if isinstance(last_test, SuiteResult):
        if last_test.unverified_reason:
            print(f"Last test run: unverified ({last_test.unverified_reason}).")
        else:
            print(f"Last test run: {last_test.passed} passed, {last_test.failed} failed.")
    else:
        print(f"Last test run: exit code {last_test.returncode}.")


def _run_undo(arguments: list[str]) -> int:
    """Preview and undo the latest workspace edit after user approval.
    Keep the operation local and report any conflicting file edits.
    """
    parser = argparse.ArgumentParser(prog="dobby undo", description="Undo Dobby's latest edits in a workspace.")
    parser.add_argument("--workspace", type=Path, default=Path("."), help="Defaults to the current directory.")
    args = parser.parse_args(arguments)
    try:
        workspace = Workspace(args.workspace)
        store = UndoStore(workspace.root)
        with store.locked():
            entries = store.load()
            if not entries:
                print("No Dobby run to undo in this workspace.")
                return 1
            for entry in entries:
                checked_file(workspace, entry)
            for entry in entries:
                action = "Remove" if entry.before is None else "Restore"
                print(f"{action}: {entry.path.as_posix()!r}")
            if input("Undo these changes? [y/N] ").strip().lower() not in ("y", "yes"):
                print("Undo cancelled.")
                return 1
            store.restore(workspace, entries)
            print(f"Undid Dobby's changes in {len(entries)} files.")
            return 0
    except EOFError:
        print("Undo cancelled.")
        return 1
    except KeyboardInterrupt:
        return 130
    except (OSError, RuntimeError, ValueError) as error:
        print(f"{parser.prog}: error: {error}", file=sys.stderr)
        return 1


@dataclass(frozen=True)
class _CodeSettings:
    """Keep the selected workspace, model and tests between chat turns."""

    workspace: Path
    model: str
    suite: Path | None


_EDIT_REQUEST = re.compile(
    r"^(?:(?:please|can you|could you|would you|i want to)\s+)*"
    r"(?:add|change|create|fix|implement|modify|remove|rename|replace|refactor|update)\b", re.IGNORECASE,
)


def _ask_code_settings(previous: _CodeSettings | None) -> _CodeSettings:
    """Read and validate code settings at the terminal.
    Retain the previous workspace and model when their inputs are blank.
    """
    default_root = previous.workspace if previous is not None else Path.cwd()
    root = Workspace(input(f"Workspace directory [{default_root}] > ").strip() or default_root).root
    default_model = previous.model if previous is not None else DEFAULT_OPENROUTER_MODEL
    model = input(f"OpenRouter model [{default_model}] > ").strip() or default_model
    suite_input = input("Test suite directory (Enter to skip) > ").strip()
    suite = _test_suite_directory(suite_input) if suite_input else None
    if suite is not None and (suite.is_relative_to(root) or root.is_relative_to(suite)):
        raise ValueError("The test suite must be separate from the editable workspace.")
    return _CodeSettings(root, model, suite)


def _print_code_progress(call: ToolCall, result: Mapping[str, object]) -> None:
    """Show verified discovery actions without printing source contents.
    Reuse the existing preview and result output for patches.
    """
    if call.name in ("create_file", "write_file"):
        verb = "Created" if call.name == "create_file" else "Replaced"
        if result.get("written") is True:
            print(f"{verb} {call.arguments.get('path')!r}.")
        elif "error" in result:
            print(f"Write failed. {result['error']}", file=sys.stderr)
        elif result.get("applied") is False:
            print("User declined the change.")
        return
    if "error" in result or call.name == "propose_diff":
        return
    if call.name in ("search_lines", "search_code", "list_files"):
        items = result.get("files" if call.name == "list_files" else "matches")
        if isinstance(items, list):
            print(f"  {call.name} returned {len(items)} results.", flush=True)
    elif call.name in ("read_file", "read_lines"):
        print(f"  Read {call.arguments.get('path')!r}.", flush=True)


class _CodeSession:
    def __init__(self) -> None:
        """Start a code session with no workspace or model selected.
        Keep the latest settings and changes for when the user returns from documents.
        """
        self._settings: _CodeSettings | None = None
        self._latest: RunChanges | None = None

    def run(self, first_request: str) -> bool:
        """Handle code chat requests using the CLI's existing harness runner.
        Return true to exit Dobby or false to return to document chat.
        """
        parser = argparse.ArgumentParser(prog="dobby code")
        if self._settings is None and not self._configure():
            return False
        print("Code mode. Type a request, /settings, /changes, /undo, /docs or /exit.")
        while True:
            settings = self._settings
            if settings is None:
                return False
            if first_request:
                question, first_request = first_request, ""
                print(f"Code > {question}")
            else:
                question = input("Code > ").strip()
            if question == "/exit":
                return True
            if question == "/docs":
                return False
            if question == "/settings":
                self._configure()
            elif question.casefold().rstrip("?.") in ("/changes", "show me what changed"):
                if self._latest is None:
                    print("No code changes recorded in this session.")
                else:
                    _print_run_changes(self._latest)
            elif question == "/undo":
                if _run_undo(["--workspace", str(settings.workspace)]) == 0:
                    self._latest = None
            elif question.startswith("/"):
                print("Available commands: /settings, /changes, /undo, /docs, /exit.")
            elif question:
                api_key = os.environ.get("OPENROUTER_API_KEY", "")
                if not api_key.strip():
                    print("Code mode requires OPENROUTER_API_KEY. Launch Dobby with your key loaded.", file=sys.stderr)
                    continue
                args = argparse.Namespace(
                    model=settings.model, replay=None, edit_mode="diff", test_suite=settings.suite,
                    prompt=question, max_model_calls=DEFAULT_MODEL_CALL_LIMIT,
                    debug_diffs=False, show_changes=True, mcp_config=None,
                )
                print("Dobby: Inspecting the project…", flush=True)
                changes = RunChanges()
                workflow = InteractiveWorkflow(
                    _EDIT_REQUEST.match(question) is not None, _print_code_progress, _confirm_creation,
                    _confirm_replacement,
                )
                _execute_run(parser, args, settings.workspace, api_key, changes=changes, workflow=workflow)
                if changes.files():
                    self._latest = changes

    def _configure(self) -> bool:
        """Prompt for code settings and show the selected values.
        Keep any previous settings if the new values are invalid.
        """
        try:
            settings = _ask_code_settings(self._settings)
        except (OSError, RuntimeError, ValueError, argparse.ArgumentTypeError) as error:
            print(f"dobby code: {error}", file=sys.stderr)
            return False
        self._settings = settings
        self._latest = None
        print(f"Code workspace: {str(settings.workspace)!r}")
        print(f"OpenRouter model: {settings.model!r}")
        print(f"Test suite: {str(settings.suite)!r}" if settings.suite else "Test suite: not configured")
        return True


def main() -> int:
    """Validate the terminal request and run it through the harness.
    Display the model response and tests, and return the command's status.
    """
    if len(sys.argv) == 1:
        return run_docs([], code_mode=_CodeSession().run)
    if sys.argv[1:2] == ["docs"]:
        return run_docs(sys.argv[2:])
    if sys.argv[1:2] == ["undo"]:
        return _run_undo(sys.argv[2:])

    parser = argparse.ArgumentParser(
        prog="dobby",
        description="Accept a coding request for a project workspace.",
        epilog="Run 'dobby' to chat, 'dobby docs --help' to search, or 'dobby undo --help' to undo edits.",
    )
    model_source = parser.add_mutually_exclusive_group()
    model_source.add_argument("--model", help="Model ID to use when running the agent.")
    model_source.add_argument(
        "--replay",
        type=Path,
        metavar="FILE",
        help="Run with model replies from a local JSON file.",
    )
    parser.add_argument(
        "--workspace",
        type=Path,
        default=Path("."),
        help="Project directory. Defaults to the current directory.",
    )
    parser.add_argument(
        "--test-suite",
        metavar="PATH",
        type=_test_suite_directory,
        help="Directory containing the test suite selected for this program.",
    )
    parser.add_argument(
        "--mcp-config", type=Path, metavar="PATH",
        help="Workspace JSON file with the GitHub MCP repository.",
    )
    parser.add_argument(
        "--test-only",
        action="store_true",
        help="Run the selected test suite in isolation without contacting the model.",
    )
    parser.add_argument(
        "--edit-mode",
        choices=("full", "diff"),
        default="full",
        help="Write full files or preview and approve a unified diff. Defaults to full.",
    )
    parser.add_argument(
        "--max-model-calls",
        type=int,
        default=DEFAULT_MODEL_CALL_LIMIT,
        metavar="N",
        help="Maximum model calls for the run (default: %(default)s).",
    )
    parser.add_argument(
        "--debug-diffs",
        action="store_true",
        help="Print rejected diff text and its validation error in the terminal.",
    )
    parser.add_argument(
        "--show-changes",
        action="store_true",
        help="Show the net changes applied during the run and the last test result.",
    )
    parser.add_argument(
        "prompt", nargs="?", help="What you want the assistant to build or change."
    )
    args = parser.parse_args()

    if args.max_model_calls < 1:
        parser.error("--max-model-calls must be a positive integer")
    if args.mcp_config is not None and (args.test_only or args.replay is not None):
        parser.error("--mcp-config requires a model run without --replay or --test-only")

    if args.test_only:
        if args.test_suite is None:
            parser.error("--test-only requires --test-suite")
        if args.replay is not None:
            parser.error("--test-only cannot be combined with --replay")
    else:
        missing = []
        if args.model is None and args.replay is None:
            missing.append("--model")
        if args.prompt is None:
            missing.append("prompt")
        if missing:
            parser.error(f"the following arguments are required: {', '.join(missing)}")
        if args.model is not None and not args.model.strip():
            parser.error("--model must be a non-empty model ID")
        if not args.prompt.strip():
            parser.error("prompt must be non-empty")

    workspace = args.workspace.expanduser()
    if not workspace.is_dir():
        parser.error(f"workspace must be an existing directory ({workspace})")

    if args.test_only:
        return _run_selected_suite(workspace, args.test_suite)

    workspace = workspace.resolve()
    if args.test_suite is not None and (
        args.test_suite.is_relative_to(workspace)
        or workspace.is_relative_to(args.test_suite)
    ):
        parser.error("--test-suite must be separate from the editable workspace")

    api_key = os.environ.get("OPENROUTER_API_KEY", "") if args.replay is None else ""
    if args.replay is None and not api_key.strip():
        parser.exit(1, f"{parser.prog}: error: set OPENROUTER_API_KEY before running\n")

    if args.test_suite is not None:
        print(f"Test suite: {args.test_suite}")

    return _execute_run(parser, args, workspace, api_key)


def _execute_run(
    parser: argparse.ArgumentParser, args: argparse.Namespace, workspace: Path, api_key: str,
    *, changes: RunChanges | None = None, workflow: InteractiveWorkflow | None = None,
) -> int:
    """Use the same edit lock, undo history, and tracing for CLI and chat.
    Record successful writes even if the run is interrupted.
    """
    respan_key = (
        os.environ.get("RESPAN_API_KEY", "").strip() if args.replay is None else ""
    )
    trace = RespanTrace(respan_key) if respan_key else None
    exit_code = 1
    if changes is None:
        changes = RunChanges()
    try:
        store = UndoStore(workspace)
        with store.locked():
            try:
                exit_code = _run_command(parser, args, workspace, api_key, trace, changes, workflow=workflow)
            finally:
                try:
                    store.save(changes.files())
                except (OSError, ValueError) as error:
                    print(f"{parser.prog}: warning: could not save undo record: {error}", file=sys.stderr)
    except KeyboardInterrupt:
        exit_code = 130
    except (OSError, RuntimeError, ValueError) as error:
        print(f"{parser.prog}: error: {error}", file=sys.stderr)
    finally:
        if trace is not None:
            try:
                trace.export(succeeded=exit_code == 0)
            except RespanExportError as error:
                print(f"{parser.prog}: warning: {error}", file=sys.stderr)
    return exit_code


def _run_command(
    parser: argparse.ArgumentParser,
    args: argparse.Namespace,
    workspace: Path,
    api_key: str,
    trace: RespanTrace | None,
    changes: RunChanges,
    *,
    workflow: InteractiveWorkflow | None = None,
) -> int:
    """Run the validated request and report its summary, tests, and metrics.
    Return a shell status that reflects the edit and test results.
    """
    diff_mode = args.edit_mode == "diff"
    client = None
    started_at = perf_counter()
    try:
        active_workspace = Workspace(workspace, on_change=changes.record)
        github_mcp = (
            GitHubMCP(
                active_workspace.resolve_path(args.mcp_config.expanduser()),
                os.environ.get("GITHUB_MCP_TOKEN", "").strip(),
            )
            if args.mcp_config is not None
            else None
        )
        replay = ReplayClient(args.replay) if args.replay is not None else None
        if replay is None:
            client = OpenRouterClient(api_key)
            model_id, model_client = args.model, client
            semantic_search = partial(
                search_code, embed=OllamaClient().embed, model_id=DEFAULT_EMBEDDING_MODEL
            )
        else:
            model_id, model_client = "replay", replay
            semantic_search = None
        suite_context = (
            snapshot_test_suite(args.test_suite)
            if args.test_suite is not None
            else nullcontext()
        )
        github_context = github_mcp.connected() if github_mcp is not None else nullcontext()
        with suite_context as suite, github_context:
            result = run_harness(
                active_workspace,
                model_id,
                args.prompt,
                model_client,
                max_turns=args.max_model_calls,
                on_diff_preview=_confirm_diff if diff_mode else None,
                on_diff_result=partial(_print_diff_result, debug=args.debug_diffs)
                if diff_mode
                else None,
                trace=trace,
                run_suite=partial(run_test_suite, workspace, suite)
                if suite is not None
                else None,
                semantic_search=semantic_search,
                **({"workflow": workflow} if workflow is not None else {}),
                **({"github_mcp": github_mcp} if github_mcp is not None else {}),
            )
        if replay is not None and not replay.finished and not result.diff_declined:
            reason = "The harness finished before consuming every replay step"
            raise HarnessRunError(
                reason,
                RunSummary(
                    result.summary.model_call_limit,
                    result.summary.model_calls_made,
                    reason,
                ),
                result.test_runs,
            )
    except (OSError, RuntimeError) as error:
        elapsed = perf_counter() - started_at
        print(f"{parser.prog}: error: {error}", file=sys.stderr)
        test_runs = error.test_runs if isinstance(error, HarnessRunError) else ()
        _print_test_runs(test_runs)
        summary = (
            error.summary
            if isinstance(error, HarnessRunError)
            else RunSummary(args.max_model_calls, 0, str(error))
        )
        _print_run_summary(summary)
        _print_run_metrics(client, elapsed)
        if args.show_changes:
            _print_run_changes(changes, test_runs)
        if workflow is None:
            parser.exit(1)
        return 1

    elapsed = perf_counter() - started_at
    last_test = result.test_runs[-1] if result.test_runs else None
    suite_failed = isinstance(last_test, SuiteResult) and not last_test.verified
    if suite_failed:
        print(
            "Verification: unverified."
            if last_test.unverified_reason
            else "Verification: tests failed."
        )
    elif workflow is not None and (result.diff_applied or result.file_written) and last_test is None:
        reason = "no test file or suite ran" if args.test_suite is None else "no test result available"
        print(f"Verification: unverified ({reason}).")
    elif result.response and (workflow is None or not (result.diff_applied or result.file_written)):
        print(result.response)
    _print_test_runs(result.test_runs)
    _print_run_summary(result.summary)
    _print_run_metrics(client, elapsed)
    if args.show_changes:
        _print_run_changes(changes, result.test_runs)

    if result.diff_declined or (
        diff_mode and not (result.diff_applied or result.file_written) and (workflow is None or workflow.expects_edit)
    ):
        return 1
    return int(suite_failed or bool(last_test and last_test.returncode))
