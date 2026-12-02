import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from coding_assistant.document_text import (
    DocumentSection,
    DocumentText,
    extract_document,
)
from coding_assistant.workspace import Workspace


class DocumentTextTests(unittest.TestCase):
    def test_extracts_pdf_text_with_original_page_numbers(self) -> None:
        """Read a real PDF containing two text pages and a blank page.
        Check that empty pages are reported without renumbering later pages.
        """
        with TemporaryDirectory() as directory:
            target = Path(directory) / "Lecture.PDF"
            writer = PdfWriter()
            for content in ("First page: Time complexity", "", "Third page: Space complexity"):
                page = writer.add_blank_page(width=300, height=200)
                if not content:
                    continue
                font = DictionaryObject({
                    NameObject("/Type"): NameObject("/Font"),
                    NameObject("/Subtype"): NameObject("/Type1"),
                    NameObject("/BaseFont"): NameObject("/Helvetica"),
                })
                page[NameObject("/Resources")] = DictionaryObject({
                    NameObject("/Font"): DictionaryObject({NameObject("/F1"): font}),
                })
                stream = DecodedStreamObject()
                stream.set_data(f"BT /F1 12 Tf 20 150 Td ({content}) Tj ET".encode("ascii"))
                page.replace_contents(stream)
            writer.write(target)

            self.assertEqual(
                extract_document(Workspace(directory), target.name),
                DocumentText(
                    "Lecture.PDF",
                    (
                        DocumentSection("First page: Time complexity", page=1),
                        DocumentSection("Third page: Space complexity", page=3),
                    ),
                    pages_without_text=(2,),
                ),
            )

    def test_extracts_text_line_ranges_and_checks_workspace_boundaries(self) -> None:
        """Read text and Markdown and preserve line numbers across blank lines.
        Reject unsupported formats, corrupt PDFs and external paths.
        """
        with TemporaryDirectory() as directory:
            parent = Path(directory)
            root = parent / "documents"
            root.mkdir()
            workspace = Workspace(root)
            for name in ("notes.txt", "notes.md"):
                with self.subTest(name=name):
                    (root / name).write_bytes(
                        "\ufeff# סיבוכיות\r\nשורת הסבר\r\n\r\nקטע שני".encode("utf-8")
                    )
                    self.assertEqual(
                        extract_document(workspace, name),
                        DocumentText(
                            name,
                            (
                                DocumentSection("# סיבוכיות\nשורת הסבר", start_line=1, end_line=2),
                                DocumentSection("קטע שני", start_line=4, end_line=4),
                            ),
                        ),
                    )
            (root / "bad.pdf").write_bytes(b"not a PDF")
            with self.assertRaisesRegex(ValueError, "Cannot extract text from PDF"):
                extract_document(workspace, "bad.pdf")
            with self.assertRaisesRegex(ValueError, "Unsupported document format"):
                extract_document(workspace, "notes.docx")
            outside = parent / "outside.txt"
            outside.write_text("outside", encoding="utf-8")
            (root / "linked.txt").symlink_to(outside)
            for path in ("../outside.txt", "linked.txt"):
                with self.subTest(path=path), self.assertRaisesRegex(ValueError, "outside the workspace"):
                    extract_document(workspace, path)
