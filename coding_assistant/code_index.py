"""Persist and refresh embeddings for the current workspace's code blocks."""

import json
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from hashlib import sha256
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory

from .code_blocks import collect_code_blocks
from .workspace import Workspace

_CACHE_VERSION = 1


@dataclass(frozen=True)
class IndexedBlock:
    """The current location of a code block and its cached embedding."""

    path: str
    name: str
    start_line: int
    end_line: int
    content_hash: str
    vector: list[float]


def refresh_code_index(
    workspace: Workspace,
    embed: Callable[[Sequence[str]], list[list[float]]],
    *,
    model_id: str,
) -> list[IndexedBlock]:
    """Refresh the workspace index and embed blocks missing from the model's cache.
    Replace the cache atomically with only the current blocks and line ranges.
    """
    cache = workspace.root / ".dobby" / "code-index.json"
    if cache.resolve() != cache:
        raise ValueError("The code index cache must not use a symbolic link")

    previous = _read_cache(cache, model_id)
    vectors = {entry["content_hash"]: entry["vector"] for entry in previous.get("blocks", [])}
    blocks = [
        (block, sha256(block.text.encode("utf-8")).hexdigest())
        for block in collect_code_blocks(workspace)
    ]
    pending = {digest: block.text for block, digest in blocks if digest not in vectors}
    if pending:
        new_vectors = embed(list(pending.values()))
        if len(new_vectors) != len(pending) or not all(map(_valid_vector, new_vectors)):
            raise ValueError("Expected one finite embedding vector per code block")
        vectors.update(zip(pending, new_vectors, strict=True))

    entries = [
        IndexedBlock(
            block.path, block.name, block.start_line, block.end_line, digest, vectors[digest]
        )
        for block, digest in blocks
    ]
    if len({len(entry.vector) for entry in entries}) > 1:
        raise ValueError("Code index vectors have different dimensions for the selected model")

    current = {
        "version": _CACHE_VERSION,
        "model": model_id,
        "blocks": [asdict(entry) for entry in entries],
    }
    if current != previous:
        cache.parent.mkdir(exist_ok=True)
        if cache.resolve() != cache:
            raise ValueError("The code index cache must not use a symbolic link")
        with TemporaryDirectory(dir=cache.parent) as directory:
            staged = Path(directory) / cache.name
            staged.write_text(json.dumps(current, allow_nan=False), encoding="utf-8")
            staged.replace(cache)
    return entries


def _read_cache(path: Path, model_id: str) -> dict:
    """Load a compatible, complete cache for the selected model.
    Treat missing, malformed or incompatible data as a cache miss.
    """
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, UnicodeDecodeError, ValueError):
        return {}
    if (
        not isinstance(payload, dict)
        or payload.get("version") != _CACHE_VERSION
        or payload.get("model") != model_id
        or not isinstance(entries := payload.get("blocks"), list)
    ):
        return {}
    for entry in entries:
        if (
            not isinstance(entry, dict)
            or not isinstance(entry.get("content_hash"), str)
            or not _valid_vector(entry.get("vector"))
        ):
            return {}
    if len({len(entry["vector"]) for entry in entries}) > 1:
        return {}
    return payload


def _valid_vector(vector: object) -> bool:
    """Check that a cached or generated embedding has finite numeric entries.
    Reject empty vectors and boolean values before reusing them.
    """
    if not isinstance(vector, list) or not vector:
        return False
    try:
        return all(type(value) in (int, float) and isfinite(value) for value in vector)
    except OverflowError:
        return False
