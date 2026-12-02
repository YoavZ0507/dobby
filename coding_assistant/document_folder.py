"""Search a workspace of local documents and cache their extracted contents."""

import json
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path
from re import Pattern
from subprocess import TimeoutExpired
from tempfile import TemporaryDirectory
from time import monotonic

from .document_search import (
    DEFAULT_MIN_SIMILARITY,
    DocumentMatch,
    EmbeddedPassage,
    Embedder,
    compile_document_query,
    embed_document_query,
    embed_passages,
    search_document_text,
)
from .document_text import (
    DOCUMENT_SUFFIXES,
    DocumentSection,
    DocumentText,
    extract_document_bytes,
)
from .embedding_similarity import is_valid_vector
from .ollama_client import DEFAULT_EMBEDDING_MODEL
from .workspace import Workspace

_CACHE_VERSION = 1
_CONTENT_LIMIT_MESSAGE = "Content search stopped at its limit; results may be incomplete."


@dataclass(frozen=True)
class FoundDocument:
    """One source file and the evidence that explains its inclusion."""

    path: str
    file_uri: str
    name_match: bool
    matches: tuple[DocumentMatch, ...]


@dataclass(frozen=True)
class DocumentIssue:
    """A source file or pages that the search could not cover."""

    path: str
    reason: str
    pages: tuple[int, ...] = ()


@dataclass(frozen=True)
class FolderSearchResult:
    """Matching files, coverage gaps and the number of documents examined."""

    documents: tuple[FoundDocument, ...]
    issues: tuple[DocumentIssue, ...]
    documents_examined: int
    filenames_only: bool = False


def find_documents(
    workspace: Workspace,
    query: str,
    *,
    embed: Embedder | None = None,
    model_id: str = DEFAULT_EMBEDDING_MODEL,
    min_similarity: float = DEFAULT_MIN_SIMILARITY,
    exact_filename: bool = False,
    filenames_only: bool = False,
    max_documents: int | None = None,
    deadline: float | None = None,
) -> FolderSearchResult:
    """Find documents by file name, literal content or optional semantic similarity.
    Refresh their local index and report one result per path with coverage gaps.
    """
    pattern = compile_document_query(query, min_similarity)
    paths = _list_documents(workspace)
    if exact_filename or filenames_only:
        documents = []
        issues = []
        for path in paths:
            match = (
                Path(path).name.casefold() == query.casefold().strip()
                if exact_filename else _matches_filename(path, pattern)
            )
            if not match:
                continue
            try:
                target = workspace.resolve_path(path)
            except (OSError, ValueError) as error:
                issues.append(DocumentIssue(path, str(error)))
                continue
            documents.append(FoundDocument(path, target.as_uri(), True, ()))
        return FolderSearchResult(tuple(documents), tuple(issues), len(paths), filenames_only=True)
    cache = workspace.root / ".dobby" / "document-index.json"
    _check_cache_path(cache)
    previous = _read_cache(cache)
    current = {}
    documents = []
    issues = []
    query_unit = []

    def embed_before_deadline(texts: list[str]) -> list[list[float]]:
        """Check the time limit before sending another embedding batch.
        Let the caller retain matches already gathered when the limit expires.
        """
        if deadline is not None and monotonic() >= deadline:
            raise TimeoutError(_CONTENT_LIMIT_MESSAGE)
        if embed is None:
            return []
        return embed(texts)

    examined = 0
    for path in paths:
        if (max_documents is not None and examined >= max_documents) or (
            deadline is not None and monotonic() >= deadline
        ):
            issues.append(DocumentIssue(".", _CONTENT_LIMIT_MESSAGE))
            break
        examined += 1
        try:
            target = workspace.resolve_path(path)
        except (OSError, ValueError) as error:
            issues.append(DocumentIssue(path, str(error)))
            continue
        name_match = _matches_filename(path, pattern)
        try:
            content = target.read_bytes()
            digest = sha256(content).hexdigest()
            entry = previous.get(path)
            document = _cached_document(path, entry, digest)
            if document is None:
                document = extract_document_bytes(path, content)
                entry = {"digest": digest, "document": asdict(document)}
        except (OSError, ValueError) as error:
            issues.append(DocumentIssue(path, str(error)))
            if name_match:
                documents.append(FoundDocument(path, target.as_uri(), True, ()))
            continue

        if document.pages_without_text:
            issues.append(DocumentIssue(path, "PDF pages without searchable text", document.pages_without_text))
        passages = []
        timed_out = False
        if embed is not None and document.sections:
            try:
                passages = _cached_passages(entry, model_id, document)
                if passages is None:
                    passages = embed_passages(document, embed_before_deadline)
                    entry = {**entry, "model": model_id, "passages": [asdict(item) for item in passages]}
                if passages and not query_unit:
                    query_unit = embed_document_query(query, embed_before_deadline)
            except TimeoutError:
                timed_out = True
                issues.append(DocumentIssue(path, _CONTENT_LIMIT_MESSAGE))
                passages = []
        current[path] = entry
        result = search_document_text(document, pattern, query_unit, passages, min_similarity)
        if name_match or result.matches:
            documents.append(FoundDocument(path, target.as_uri(), name_match, result.matches))
        if timed_out:
            break

    if examined == len(paths) and (deadline is None or monotonic() < deadline) and current != previous:
        _write_cache(cache, current)
    return FolderSearchResult(tuple(documents), tuple(issues), examined)


def _matches_filename(path: str, pattern: Pattern[str]) -> bool:
    """Match a query against the document name without opening the file.
    Treat hyphens and underscores as word separators as well.
    """
    name = Path(path).stem
    plain_name = name.replace("_", " ").replace("-", " ")
    return bool(pattern.search(Path(path).name) or pattern.search(plain_name))


def _list_documents(workspace: Workspace) -> list[str]:
    """List supported files using the workspace's discovery rules.
    Identify the folder if filesystem permissions prevent a complete scan.
    """
    try:
        files = workspace.list_files()
    except TimeoutExpired as error:
        raise TimeoutError(f"Listing files timed out in {workspace.root}") from error
    except RuntimeError as error:
        detail = str(error).casefold()
        if "operation not permitted" in detail or "permission denied" in detail:
            raise PermissionError(f"Cannot scan {workspace.root}: {error}") from error
        raise
    return [path for path in files if Path(path).suffix.lower() in DOCUMENT_SUFFIXES]


def _check_cache_path(path: Path) -> None:
    """Check the index remains at its intended workspace path.
    Reject symbolic links so cache operations cannot redirect document data.
    """
    if path.resolve() != path:
        raise ValueError("The document index cache must not use a symbolic link")


def _read_cache(path: Path) -> dict:
    """Load the current cache format without trusting invalid JSON.
    Treat absent or incompatible cache files as empty indexes.
    """
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, ValueError):
        return {}
    if isinstance(payload, dict) and payload.get("version") == _CACHE_VERSION:
        entries = payload.get("files")
        if isinstance(entries, dict):
            return entries
    return {}


def _cached_document(path: str, entry: object, digest: str) -> DocumentText | None:
    """Restore extracted text for an unchanged document.
    Treat records with missing or malformed fields as cache misses.
    """
    if not isinstance(entry, dict) or entry.get("digest") != digest:
        return None
    try:
        data = entry["document"]
        sections = tuple(DocumentSection(**section) for section in data["sections"])
        if not all(isinstance(section.text, str) for section in sections):
            return None
        return DocumentText(path, sections, tuple(data["pages_without_text"]))
    except (TypeError, KeyError):
        return None


def _cached_passages(entry: dict, model_id: str, document: DocumentText) -> list[EmbeddedPassage] | None:
    """Restore cached embeddings for the selected model.
    Check that passage offsets still refer to existing section text.
    """
    if entry.get("model") != model_id:
        return None
    try:
        passages = [EmbeddedPassage(**item) for item in entry["passages"]]
        if not all(
            0 <= item.section < len(document.sections)
            and 0 <= item.start < item.end <= len(document.sections[item.section].text)
            and is_valid_vector(item.vector)
            for item in passages
        ):
            return None
        return passages
    except (KeyError, TypeError):
        return None


def _write_cache(path: Path, files: dict) -> None:
    """Atomically store extracted documents and vectors in the local cache.
    Keep the file owner-readable and owner-writable because it contains text.
    """
    path.parent.mkdir(mode=0o700, exist_ok=True)
    _check_cache_path(path)
    with TemporaryDirectory(dir=path.parent) as directory:
        staged = Path(directory) / path.name
        payload = {"version": _CACHE_VERSION, "files": files}
        staged.write_text(json.dumps(payload, ensure_ascii=False, allow_nan=False), encoding="utf-8")
        staged.chmod(0o600)
        staged.replace(path)
