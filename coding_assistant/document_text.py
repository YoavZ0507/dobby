"""Read local document text with source locations."""

from dataclasses import dataclass
from itertools import groupby
from pathlib import Path

from pypdf import PdfReader
from pypdf.errors import PdfReadError

from .workspace import Workspace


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
    match target.suffix.lower():
        case ".pdf":
            sections, pages_without_text = _read_pdf(target)
            return DocumentText(relative, sections, pages_without_text)
        case ".txt" | ".md" | ".markdown":
            source = workspace.read_file(target).removeprefix("\ufeff")
            return DocumentText(relative, _text_sections(source))
        case _:
            raise ValueError(f"Unsupported document format ({relative}). Use PDF, TXT, or Markdown.")


def _read_pdf(target: Path) -> tuple[tuple[DocumentSection, ...], tuple[int, ...]]:
    """Extract one section per PDF page with a usable text layer.
    Keep original page numbers and report which pages had no extractable text.
    """
    sections = []
    pages_without_text = []
    try:
        with target.open("rb") as stream:
            reader = PdfReader(stream)
            if reader.is_encrypted:
                raise ValueError(f"Cannot extract text from encrypted PDF ({target.name})")
            for number, page in enumerate(reader.pages, 1):
                text = page.extract_text().strip()
                if text:
                    sections.append(DocumentSection(text, page=number))
                else:
                    pages_without_text.append(number)
    except PdfReadError as error:
        raise ValueError(f"Cannot extract text from PDF ({target.name}): {error}") from error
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
