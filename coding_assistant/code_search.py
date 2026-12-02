"""Find indexed Python functions by similarity to a natural-language query."""

from collections.abc import Callable, Sequence
from typing import TypedDict

from .code_index import IndexedBlock, refresh_code_index
from .embedding_similarity import cosine_score, unit_vector
from .workspace import Workspace


class CodeMatch(TypedDict):
    name: str
    path: str
    start_line: int
    end_line: int


def search_code(
    workspace: Workspace,
    query: str,
    *,
    embed: Callable[[Sequence[str]], list[list[float]]],
    model_id: str,
) -> list[CodeMatch]:
    """Refresh the index and embed the query with the same model.
    Return up to three matching source ranges without including source text.
    """
    query = query.strip()
    if not query:
        raise ValueError("Code search query must not be blank")
    blocks = refresh_code_index(workspace, embed, model_id=model_id)
    if not blocks:
        return []
    (query_vector,) = embed([query])
    return rank_code_blocks(blocks, query_vector)


def rank_code_blocks(
    blocks: Sequence[IndexedBlock], query_vector: Sequence[float]
) -> list[CodeMatch]:
    """Rank indexed blocks by cosine similarity to the query vector.
    Use source location to break ties and omit vectors with zero magnitude.
    """
    query = unit_vector(query_vector)
    if not query:
        raise ValueError("Code search query embedding must have nonzero magnitude")

    ranked: list[tuple[float, IndexedBlock]] = []
    for block in blocks:
        similarity = cosine_score(query, block.vector)
        if similarity is not None:
            ranked.append((similarity, block))

    ranked.sort(key=lambda item: (-item[0], item[1].path, item[1].start_line))
    return [
        {
            "name": block.name,
            "path": block.path,
            "start_line": block.start_line,
            "end_line": block.end_line,
        }
        for _, block in ranked[:3]
    ]
