"""Find literal and semantic matches in a local document."""

import re
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

from .document_text import DocumentSection, DocumentText, extract_document
from .embedding_similarity import cosine_score, unit_vector
from .workspace import Workspace

_CONTEXT_CHARS = 60
_PASSAGE_CHARS = 600
_PASSAGE_OVERLAP = 100
_EMBED_BATCH_SIZE = 32
DEFAULT_MIN_SIMILARITY = 0.55
Embedder = Callable[[Sequence[str]], list[list[float]]]


@dataclass(frozen=True)
class DocumentMatch:
    """One occurrence and a short excerpt from its source section."""

    matched_text: str | None
    excerpt: str
    page: int | None = None
    start_line: int | None = None
    end_line: int | None = None
    similarity: float | None = None


@dataclass(frozen=True)
class DocumentSearchResult:
    """Matches in source order, with any pages that could not be searched."""

    path: str
    matches: tuple[DocumentMatch, ...]
    pages_without_text: tuple[int, ...]
    pages_searched: tuple[int, ...] = ()


@dataclass(frozen=True)
class _Span:
    """An occurrence or a scored passage within one extracted section."""

    start: int
    end: int
    similarity: float | None = None


@dataclass(frozen=True)
class EmbeddedPassage:
    """A source span and its reusable document embedding."""

    section: int
    start: int
    end: int
    vector: list[float]


def find_in_document(
    workspace: Workspace,
    path: str | Path,
    query: str,
    *,
    embed: Embedder | None = None,
    min_similarity: float = DEFAULT_MIN_SIMILARITY,
) -> DocumentSearchResult:
    """Find literal occurrences and optionally add related semantic passages.
    Keep source order and report PDF pages with and without searchable text.
    """
    pattern = compile_document_query(query, min_similarity)
    document = extract_document(workspace, path)
    query_unit = []
    passages = []
    if embed is not None and document.sections:
        query_unit = embed_document_query(query, embed)
        passages = embed_passages(document, embed, exclude=pattern)
    return search_document_text(document, pattern, query_unit, passages, min_similarity)


def compile_document_query(query: str, min_similarity: float) -> re.Pattern[str]:
    """Build a literal, case-insensitive pattern for a document query.
    Validate the query and semantic similarity cutoff before scanning files.
    """
    terms = query.split()
    if not terms:
        raise ValueError("Document search query must not be blank")
    if not 0 <= min_similarity <= 1:
        raise ValueError("Minimum document similarity must be between 0 and 1")
    return re.compile(r"\s+".join(map(re.escape, terms)), re.IGNORECASE)


def search_document_text(
    document: DocumentText,
    pattern: re.Pattern[str],
    query_unit: Sequence[float],
    passages: Sequence[EmbeddedPassage],
    min_similarity: float,
) -> DocumentSearchResult:
    """Find literal and semantic matches using extracted text and cached vectors.
    Keep occurrences in source order with PDF page coverage.
    """
    literal = [
        [_Span(match.start(), match.end()) for match in pattern.finditer(section.text)]
        for section in document.sections
    ]
    semantic = _semantic_spans(passages, literal, query_unit, min_similarity) if query_unit else {}
    matches = tuple(
        match
        for index, section in enumerate(document.sections)
        for match in _format_matches(
            section,
            sorted([*literal[index], *semantic.get(index, ())], key=lambda span: span.start),
        )
    )
    pages_searched = tuple(section.page for section in document.sections if section.page is not None)
    return DocumentSearchResult(document.path, matches, document.pages_without_text, pages_searched)


def embed_document_query(query: str, embed: Embedder) -> list[float]:
    """Embed a search query using the document retrieval instruction.
    Normalize once so the vector can be compared with every candidate.
    """
    (query_vector,) = embed([f"task: search result | query: {query.strip()}"])
    query_unit = unit_vector(query_vector)
    if not query_unit:
        raise ValueError("Document search query embedding must have nonzero magnitude")
    return query_unit


def embed_passages(
    document: DocumentText, embed: Embedder, *, exclude: re.Pattern[str] | None = None
) -> list[EmbeddedPassage]:
    """Embed source windows in bounded batches for reuse across searches.
    Optionally skip windows already containing an exact match for a one-off search.
    """
    passages = [
        (index, span)
        for index, section in enumerate(document.sections)
        for span in _passages(section.text)
        if exclude is None or not exclude.search(section.text, span.start, span.end)
    ]
    title = Path(document.path).name
    embedded = []
    for offset in range(0, len(passages), _EMBED_BATCH_SIZE):
        batch = passages[offset : offset + _EMBED_BATCH_SIZE]
        vectors = embed([
            f"title: {title} | text: {document.sections[index].text[span.start:span.end]}"
            for index, span in batch
        ])
        embedded.extend(
            EmbeddedPassage(index, span.start, span.end, vector)
            for (index, span), vector in zip(batch, vectors, strict=True)
        )
    return embedded


def _semantic_spans(
    passages: Sequence[EmbeddedPassage],
    literal: list[list[_Span]],
    query_unit: Sequence[float],
    minimum: float,
) -> dict[int, list[_Span]]:
    """Score cached passages and discard results below the similarity cutoff.
    Skip overlaps with exact hits and merge overlapping semantic passages.
    """
    matches: dict[int, list[_Span]] = {}
    for passage in passages:
        index, start, end = passage.section, passage.start, passage.end
        if any(start < hit.end and hit.start < end for hit in literal[index]):
            continue
        score = cosine_score(query_unit, passage.vector)
        if score is None or score < minimum:
            continue
        found = matches.setdefault(index, [])
        if found and start < found[-1].end:
            previous = found[-1]
            found[-1] = _Span(previous.start, end, max(score, previous.similarity or 0))
        else:
            found.append(_Span(start, end, score))
    return matches


def _passages(text: str) -> Iterator[_Span]:
    """Split a section into bounded windows with overlapping edges.
    Preserve source offsets for citations and keep windows within one section.
    """
    for start in range(0, len(text), _PASSAGE_CHARS - _PASSAGE_OVERLAP):
        end = min(len(text), start + _PASSAGE_CHARS)
        if text[start:end].strip():
            yield _Span(start, end)
        if end == len(text):
            break


def _format_matches(
    section: DocumentSection, spans: list[_Span]
) -> Iterator[DocumentMatch]:
    """Convert matched offsets into bounded excerpts and source locations.
    Use the original page or the inclusive line range in a text document.
    """
    text = section.text
    previous_end = 0
    line = section.start_line
    for span in spans:
        start_line = end_line = None
        if line is not None:
            start_line = line + text.count("\n", previous_end, span.start)
            end_line = start_line + text.count("\n", span.start, span.end)
            line, previous_end = end_line, span.end

        if span.similarity is None:
            matched_text = text[span.start:span.end]
            left = max(0, span.start - _CONTEXT_CHARS)
            right = min(len(text), span.end + _CONTEXT_CHARS)
        else:
            matched_text = None
            left = span.start
            right = min(span.end, left + _PASSAGE_CHARS)
        excerpt = ("…" if left else "") + text[left:right] + ("…" if right < len(text) else "")
        yield DocumentMatch(matched_text, excerpt, section.page, start_line, end_line, span.similarity)
