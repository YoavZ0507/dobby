"""Read local document text with source locations."""

from dataclasses import dataclass
from io import BytesIO
from itertools import groupby
from pathlib import Path

from pypdf import PdfReader
from pypdf.errors import PdfReadError

from .workspace import Workspace

DOCUMENT_SUFFIXES = {".pdf", ".txt", ".md", ".markdown"}


@dataclass(frozen=True)
class DocumentSection:
    """Text from one PDF page or an inclusive range of text-file lines."""

    text: str
    page: int | None = None
    start_line: int | None = None
    end_line: int | None = None


@dataclass(frozen=True)
class DocumentText:
    """Extracted text and coverage information for one workspace file."""

    path: str
    sections: tuple[DocumentSection, ...]
    pages_without_text: tuple[int, ...] = ()


def extract_document(workspace: Workspace, path: str | Path) -> DocumentText:
    """Read a PDF, UTF-8 text file, or Markdown file within the workspace.
    Return text with one-based page or line locations and PDF coverage gaps.
    """
    target = workspace.resolve_path(path)
    relative = target.relative_to(workspace.root).as_posix()
    if target.suffix.lower() not in DOCUMENT_SUFFIXES:
        raise ValueError(f"Unsupported document format ({relative}). Use PDF, TXT, or Markdown.")
    return extract_document_bytes(relative, target.read_bytes())


def extract_document_bytes(path: str, content: bytes) -> DocumentText:
    """Extract text from an already-read document snapshot.
    Keep the supplied relative path and preserve original source locations.
    """
    suffix = Path(path).suffix.lower()
    if suffix == ".pdf":
        sections, pages_without_text = _read_pdf(path, content)
        return DocumentText(path, sections, pages_without_text)
    if suffix not in DOCUMENT_SUFFIXES:
        raise ValueError(f"Unsupported document format ({path}). Use PDF, TXT, or Markdown.")
    source = content.decode("utf-8-sig").replace("\r\n", "\n").replace("\r", "\n")
    return DocumentText(path, _text_sections(source))


def _read_pdf(path: str, content: bytes) -> tuple[tuple[DocumentSection, ...], tuple[int, ...]]:
    """Extract one section per PDF page with a usable text layer.
    Keep original page numbers and report which pages had no extractable text.
    """
    sections = []
    pages_without_text = []
    try:
        with BytesIO(content) as stream:
            reader = PdfReader(stream)
            if reader.is_encrypted:
                raise ValueError(f"Cannot extract text from encrypted PDF ({path})")
            for number, page in enumerate(reader.pages, 1):
                text = page.extract_text().strip()
                if text:
                    sections.append(DocumentSection(text, page=number))
                else:
                    pages_without_text.append(number)
    except PdfReadError as error:
        raise ValueError(f"Cannot extract text from PDF ({path}): {error}") from error
    return tuple(sections), tuple(pages_without_text)


def _text_sections(source: str) -> tuple[DocumentSection, ...]:
    """Group consecutive nonblank lines into searchable text sections.
    Keep inclusive line ranges from the original document.
    """
    sections = []
    lines = enumerate(source.split("\n"), 1)
    for has_text, group in groupby(lines, key=lambda item: bool(item[1].strip())):
        if has_text:
            numbered = list(group)
            sections.append(
                DocumentSection(
                    "\n".join(line for _, line in numbered),
                    start_line=numbered[0][0],
                    end_line=numbered[-1][0],
                )
            )
    return tuple(sections)
