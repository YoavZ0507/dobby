"""Run the milestone 7 model comparison and save a human-readable report."""

import argparse
import codecs
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from shlex import join
from shutil import copytree
from tempfile import mkdtemp

from coding_assistant.suite_runner import SuiteResult, run_test_suite
from coding_assistant.workspace import Workspace

REPO = Path(__file__).resolve().parents[1]
REQUEST = (
    "Add a mi-to-km command that converts miles to kilometers. "
    "Running mi-to-km 1 should print 1.609344. Keep km-to-mi working as before. "
    "Use search_lines to find the conversion logic and the command-line code, "
    "and update both. Leave the tests unchanged."
)
METRICS = {"Model calls made", "Elapsed time", "Output tokens", "Cost", "Stop reason"}


@dataclass(frozen=True)
class ComparisonRun:
    model: str
    directory: Path
    exit_code: int
    metrics: dict[str, str]


def _snapshot(revision: str, destination: Path) -> None:
    """Extract the demo and visible test suite from one Git revision.
    Keep all other repository files outside the candidate workspaces.
    """
    archive = subprocess.run(
        ["git", "archive", revision, "demo", "verification/converter"],
        cwd=REPO,
        capture_output=True,
        check=True,
    ).stdout
    destination.mkdir()
    subprocess.run(
        ["tar", "-xf", "-", "-C", str(destination)],
        input=archive,
        capture_output=True,
        check=True,
    )


def _run_model(
    model: str, directory: Path, visible_suite: Path, call_limit: int
) -> ComparisonRun:
    """Stream Dobby's output to the terminal and a persistent log.
    Leave stdin attached to the terminal for interactive diff approvals.
    """
    print(f"\n=== Model run: {model} ===", flush=True)
    log = directory / "model.log"
    command = [
        "uv", "run", "--no-sync", "--env-file", ".env", "dobby",
        "--model", model,
        "--workspace", str(directory / "demo"),
        "--edit-mode", "diff",
        "--max-model-calls", str(call_limit),
        "--debug-diffs",
        "--test-suite", str(visible_suite),
        REQUEST,
    ]
    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    with log.open("wb") as output:
        try:
            with subprocess.Popen(
                command,
                cwd=REPO,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                env={**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONDONTWRITEBYTECODE": "1"},
            ) as process:
                assert process.stdout is not None
                while chunk := process.stdout.read1(8192):
                    output.write(chunk)
                    print(decoder.decode(chunk), end="", flush=True)
                print(decoder.decode(b"", final=True), end="", flush=True)
                exit_code = process.wait()
        except OSError as error:
            message = f"Stop reason: Could not run Dobby: {error}\n"
            output.write(message.encode("utf-8"))
            print(message, end="", flush=True)
            exit_code = 127

    transcript = log.read_text(encoding="utf-8", errors="replace")
    metrics = {}
    for line in transcript.rpartition("\nRun summary\n")[2].splitlines():
        label, _, value = line.strip().partition(": ")
        if label in METRICS:
            metrics[label] = value
    if "Stop reason" not in metrics:
        reason = next(
            (line for line in reversed(transcript.splitlines())
             if line.startswith(("dobby: error:", "error:", "Stop reason:"))),
            "unavailable; see model.log",
        )
        metrics["Stop reason"] = reason.removeprefix("Stop reason: ")
    return ComparisonRun(model, directory, exit_code, metrics)


def _verify(workspace: Path, suite: Path, log: Path) -> SuiteResult:
    """Run a saved candidate through Dobby's isolated suite runner.
    Save the command, diagnostics and test counts alongside the candidate.
    """
    print(f"  {workspace.parent.name}: running {suite.name} suite in Docker.", flush=True)
    result = run_test_suite(workspace, suite)
    lines = [
        f"Suite: {suite}",
        f"Command: {join(result.command)}",
        f"Timeout: {result.timeout}s",
        f"Exit code: {result.returncode}",
        f"Passed: {result.passed}",
        f"Failed: {result.failed}",
    ]
    if result.unverified_reason:
        lines.append(f"Unverified: {result.unverified_reason}")
    log.write_text("\n".join([*lines, result.stdout, result.stderr]), encoding="utf-8")
    return result


def _suite_summary(result: SuiteResult) -> str:
    """Describe a verification result for the comparison table.
    Separate an unverified run from a suite that reported failures.
    """
    if result.unverified_reason:
        return "UNVERIFIED"
    outcome = "PASS" if result.verified else "FAIL"
    return f"{outcome} ({result.passed} passed, {result.failed} failed)"


def _changed_sources(baseline: Workspace, candidate: Workspace) -> list[str]:
    """Compare saved Python source files with the common baseline.
    Report added, removed or changed files while ignoring generated artifacts.
    """
    originals = {path for path in baseline.list_files() if path.endswith(".py")}
    current = {path for path in candidate.list_files() if path.endswith(".py")}
    changed = originals ^ current
    for path in originals & current:
        original = (baseline.root / path).resolve()
        saved = (candidate.root / path).resolve()
        if not original.is_relative_to(baseline.root) or not saved.is_relative_to(candidate.root):
            raise ValueError(f"Source path is outside the workspace ({path})")
        if original.read_bytes() != saved.read_bytes():
            changed.add(path)
    return sorted(changed)


def run_comparison(models: list[str], revision: str, call_limit: int) -> int:
    """Run two models before verifying either candidate against held-out input.
    Save both workspace snapshots, all logs and a report with one row per model.
    """
    held_out_suite = REPO / "verification" / "acceptance"
    if not held_out_suite.is_dir():
        raise ValueError(f"Held-out test directory is missing ({held_out_suite})")
    revision = subprocess.run(
        ["git", "rev-parse", "--verify", "--end-of-options", f"{revision}^{{commit}}"],
        cwd=REPO, capture_output=True, text=True, check=True,
    ).stdout.strip()
    output = Path(mkdtemp(prefix="dobby-ms7-")).resolve()
    print(f"Results directory: {output}", flush=True)
    baseline = output / "baseline"
    _snapshot(revision, baseline)
    candidate_dirs = [output / "model-a", output / "model-b"]
    for directory in candidate_dirs:
        directory.mkdir()
        copytree(baseline / "demo", directory / "demo", symlinks=True)
    visible_suite = baseline / "verification" / "converter"

    print(f"Baseline revision: {revision}")
    print(f"Call limit per model: {call_limit}")
    runs = [
        _run_model(model, directory, visible_suite, call_limit)
        for model, directory in zip(models, candidate_dirs, strict=True)
    ]
    print("\nBoth model runs have stopped. Verifying the saved programs.", flush=True)

    rows = [
        "Model | Run exit | Visible tests | Held-out test | Calls | Time | Output tokens | Cost",
    ]
    details = []
    succeeded = True
    for run in runs:
        demo = run.directory / "demo"
        visible = _verify(demo, visible_suite, run.directory / "visible.log")
        held_out = _verify(demo, held_out_suite, run.directory / "acceptance.log")
        try:
            changed = _changed_sources(Workspace(baseline / "demo"), Workspace(demo))
            changed_count = len(changed)
            change_note = f"Changed Python files ({changed_count}): {', '.join(changed) or 'none'}"
        except (OSError, RuntimeError, ValueError) as error:
            changed_count = None
            change_note = f"Changed Python files: unavailable ({error})"
        metrics = run.metrics
        rows.append(" | ".join([
            run.model, str(run.exit_code), _suite_summary(visible), _suite_summary(held_out),
            *(metrics.get(key, "unavailable") for key in (
                "Model calls made", "Elapsed time", "Output tokens", "Cost"
            )),
        ]))
        details.extend([
            f"\n{run.model}",
            f"  Stop reason: {metrics.get('Stop reason', 'unavailable; see model.log')}",
            f"  {change_note}",
            f"  Saved code and logs: {run.directory}",
        ])
        if changed_count is not None and changed_count < 2:
            details.append("  Multi-file requirement: incomplete (fewer than two Python files changed).")
        for label, result in (("Visible tests", visible), ("Held-out test", held_out)):
            if result.unverified_reason:
                details.append(f"  {label}: {result.unverified_reason}")
            for line in result.stderr.splitlines():
                if line.startswith(("FAIL: ", "ERROR: ")):
                    details.append(f"  {label}: {line}")
        succeeded &= (
            run.exit_code == 0 and visible.verified and held_out.verified
            and changed_count is not None and changed_count >= 2
        )

    report = "\n".join([
        "Milestone 7 model comparison",
        f"Baseline: {revision}",
        f"Shared call limit: {call_limit}",
        f"Shared request: {REQUEST}",
        "",
        *rows,
        *details,
        f"\nReport and logs: {output}",
    ])
    (output / "summary.txt").write_text(report + "\n", encoding="utf-8")
    print(f"\n{report}")
    return 0 if succeeded else 1


def main() -> int:
    """Read the experiment settings and run the comparison.
    Report setup failures without losing the location of any saved work.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs=2, required=True, metavar=("MODEL_A", "MODEL_B"),
                        help="Two tool-capable OpenRouter models from different families.")
    parser.add_argument("--baseline", default="aad18a4", help="Common starting Git revision.")
    parser.add_argument("--max-model-calls", type=int, default=20, help="Shared call limit.")
    args = parser.parse_args()
    if args.models[0] == args.models[1]:
        parser.error("--models requires two different model IDs")
    if args.max_model_calls < 1:
        parser.error("--max-model-calls must be a positive integer")
    try:
        return run_comparison(args.models, args.baseline, args.max_model_calls)
    except subprocess.CalledProcessError as error:
        detail = error.stderr
        if isinstance(detail, bytes):
            detail = detail.decode("utf-8", errors="replace")
        print(f"Comparison setup failed: {detail.strip() if detail else error}", file=sys.stderr)
    except (OSError, RuntimeError, ValueError) as error:
        print(f"Comparison failed: {error}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
