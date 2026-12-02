"""Vector operations shared by code and document search."""

from collections.abc import Sequence
from math import fsum, hypot, isfinite


def is_valid_vector(vector: object) -> bool:
    """Check that an embedding has finite numeric entries.
    Reject empty vectors and boolean values before using them.
    """
    if not isinstance(vector, list) or not vector:
        return False
    try:
        return all(type(value) in (int, float) and isfinite(value) for value in vector)
    except OverflowError:
        return False


def unit_vector(vector: Sequence[float]) -> list[float]:
    """Normalize a vector after scaling large or small entries.
    Return an empty list if the vector has no direction.
    """
    scale = max(map(abs, vector), default=0)
    if not scale:
        return []
    scaled = [value / scale for value in vector]
    length = hypot(*scaled)
    return [value / length for value in scaled]


def cosine_score(query_unit: Sequence[float], vector: Sequence[float]) -> float | None:
    """Compare a normalized query with an embedding of the same dimension.
    Return no score for an embedding with zero magnitude.
    """
    if len(query_unit) != len(vector):
        raise ValueError("Query and candidate embeddings have different dimensions")
    candidate = unit_vector(vector)
    if not candidate:
        return None
    score = fsum(left * right for left, right in zip(query_unit, candidate, strict=True))
    return max(-1.0, min(1.0, score))
