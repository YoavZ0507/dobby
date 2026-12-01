"""Manually compare ripgrep and local semantic code search on the demo."""

import sys
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from coding_assistant.code_index import IndexedBlock, refresh_code_index
from coding_assistant.code_search import CodeMatch, rank_code_blocks
from coding_assistant.ollama_client import DEFAULT_EMBEDDING_MODEL, OllamaClient
from coding_assistant.workspace import Workspace


@dataclass(frozen=True)
class Lookup:
    kind: str
    question: str
    rg_query: str
    path: str
    name: str


LOOKUPS = (
    Lookup(
        "exact name", "Where is km_to_mi defined?", "def km_to_mi(",
        "distance_conversion.py", "km_to_mi",
    ),
    Lookup(
        "exact name", "Where is mi_to_km defined?", "def mi_to_km(",
        "distance_conversion.py", "mi_to_km",
    ),
    Lookup(
        "plain English", "Where does the command-line program check the number of arguments?",
        "len(args)", "converter.py", "main",
    ),
    Lookup(
        "plain English", "Which test checks that an unknown command shows usage?",
        "unknown", "converter.py", "ConverterTests.test_invalid_command_shows_usage",
    ),
)


def rg_blocks(
    workspace: Workspace, blocks: list[IndexedBlock], query: str
) -> list[CodeMatch]:
    """Map literal ripgrep matches to their innermost indexed function.
    Keep the first three distinct functions in ripgrep result order.
    """
    matches: list[CodeMatch] = []
    seen: set[tuple[str, int, int]] = set()
    for hit in workspace.search_lines(query):
        line = int(hit["line_number"])
        owners = [
            block for block in blocks
            if block.path == hit["path"] and block.start_line <= line <= block.end_line
        ]
        if not owners:
            continue
        block = min(owners, key=lambda item: item.end_line - item.start_line)
        key = (block.path, block.start_line, block.end_line)
        if key in seen:
            continue
        seen.add(key)
        matches.append(
            {
                "name": block.name,
                "path": block.path,
                "start_line": block.start_line,
                "end_line": block.end_line,
            }
        )
        if len(matches) == 3:
            break
    return matches


def _print_results(
    method: str, query: str, matches: list[CodeMatch], elapsed_ms: float
) -> None:
    """Print the query, elapsed time and ranked locations for a lookup.
    State explicitly when the method returned no code blocks.
    """
    print(f"  {method} query: {query!r}")
    print(f"  Lookup time: {elapsed_ms:.2f} ms")
    for rank, match in enumerate(matches, 1):
        print(
            f"    {rank}. {match['path']}:{match['start_line']}-{match['end_line']} "
            f"{match['name']}"
        )
    if not matches:
        print("    No matching functions.")


def run_experiment() -> bool:
    """Compare the top three results from two methods on a copy of the demo.
    Shift a known function and verify that index and search return its new lines.
    """
    demo = Workspace(Path(__file__).resolve().parents[1] / "demo")
    client = OllamaClient()
    hits = {"rg": 0, "semantic": 0}
    total_ms = {"rg": 0.0, "semantic": 0.0}

    print("Milestone 6 — code search comparison")
    print(f"Embedding model: {DEFAULT_EMBEDDING_MODEL} via local Ollama")
    print("Workspace: temporary copy of the demo's discoverable Python files")
    print("Scoring: one hit per question if the expected function is in the top three.")
    with TemporaryDirectory() as directory:
        workspace = Workspace(directory)
        for path in demo.list_files():
            if Path(path).suffix == ".py":
                (workspace.root / path).parent.mkdir(parents=True, exist_ok=True)
                workspace.write_file(path, demo.read_file(path))

        started = perf_counter()
        blocks = refresh_code_index(workspace, client.embed, model_id=DEFAULT_EMBEDDING_MODEL)
        index_ms = (perf_counter() - started) * 1000
        locations = {(block.path, block.name): block for block in blocks}
        for lookup in LOOKUPS:
            if (lookup.path, lookup.name) not in locations:
                raise ValueError(f"Expected function {lookup.name} is absent from {lookup.path}")

        print(f"Built initial index: {len(blocks)} functions in {index_ms:.2f} ms.")
        print("Lookup timings exclude indexing.")
        print("  rg time includes searching and mapping lines to functions.")
        print("  Semantic time includes embedding the query and ranking functions.")
        for number, lookup in enumerate(LOOKUPS, 1):
            expected = locations[lookup.path, lookup.name]
            print(f"\nQuestion {number}/{len(LOOKUPS)} ({lookup.kind}): {lookup.question}")
            print(
                f"  Expected: {lookup.path}:{expected.start_line}-{expected.end_line} {lookup.name}"
            )

            started = perf_counter()
            lexical = rg_blocks(workspace, blocks, lookup.rg_query)
            lexical_ms = (perf_counter() - started) * 1000

            started = perf_counter()
            (query_vector,) = client.embed([lookup.question])
            semantic = rank_code_blocks(blocks, query_vector)
            semantic_ms = (perf_counter() - started) * 1000

            for method, query, matches, elapsed in (
                ("rg", lookup.rg_query, lexical, lexical_ms),
                ("semantic", lookup.question, semantic, semantic_ms),
            ):
                hit = any(
                    match["path"] == lookup.path and match["name"] == lookup.name
                    for match in matches
                )
                hits[method] += hit
                total_ms[method] += elapsed
                _print_results(method, query, matches, elapsed)
                print(f"  Outcome: {'HIT' if hit else 'MISS'}")

        print("\nSummary")
        for method, count in hits.items():
            print(
                f"  {method}: {count}/{len(LOOKUPS)} hits "
                f"in {total_ms[method]:.2f} ms total lookup time"
            )

        return _check_refresh(workspace, client, locations)


def _check_refresh(
    workspace: Workspace, client: OllamaClient, locations: dict[tuple[str, str], IndexedBlock]
) -> bool:
    """Insert two lines and repeat a predefined semantic lookup after refreshing.
    Check that both the index and the lookup report the expected new range.
    """
    lookup = LOOKUPS[0]
    before = locations[lookup.path, lookup.name]
    source = workspace.read_file(lookup.path)
    workspace.write_file(lookup.path, "# Shift the source range\n\n" + source, overwrite=True)
    refreshed = refresh_code_index(workspace, client.embed, model_id=DEFAULT_EMBEDDING_MODEL)
    after = next(
        (block for block in refreshed if (block.path, block.name) == (lookup.path, lookup.name)),
        None,
    )
    expected_range = (before.start_line + 2, before.end_line + 2)
    indexed_range = (after.start_line, after.end_line) if after else None
    print("\nIndex refresh check")
    print(f"  Edit: inserted two lines at the top of the temporary {lookup.path}.")
    print(f"  Before: {before.start_line}-{before.end_line}")
    print(f"  Expected after refresh: {expected_range[0]}-{expected_range[1]}")
    print(f"  Indexed range: {indexed_range}")

    started = perf_counter()
    (query_vector,) = client.embed([lookup.question])
    results = rank_code_blocks(refreshed, query_vector)
    elapsed_ms = (perf_counter() - started) * 1000
    _print_results("Repeated semantic", lookup.question, results, elapsed_ms)
    found = any(
        (match["path"], match["name"]) == (lookup.path, lookup.name)
        and (match["start_line"], match["end_line"]) == expected_range
        for match in results
    )
    if indexed_range != expected_range:
        print("  Refresh check: FAIL — the index did not record the expected new range.")
        return False
    if not found:
        print("  Refresh check: FAIL — the lookup did not return the expected function and range.")
        return False
    print("  Refresh check: PASS — the repeated lookup returned the current source range.")
    return True


def main() -> int:
    """Run the manual benchmark and report any setup or execution error.
    Return a nonzero status when the refresh check fails or the run cannot finish.
    """
    try:
        return 0 if run_experiment() else 1
    except (OSError, RuntimeError, ValueError) as error:
        print(f"Benchmark failed: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
