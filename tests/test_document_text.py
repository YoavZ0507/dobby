import unittest
from collections.abc import Sequence
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from coding_assistant.document_search import find_in_document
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
            found = find_in_document(Workspace(directory), target.name, "COMPLEXITY")
            self.assertEqual(found.path, "Lecture.PDF")
            self.assertEqual(found.pages_searched, (1, 3))
            self.assertEqual(found.pages_without_text, (2,))
            self.assertEqual(
                [(match.page, match.matched_text, match.excerpt) for match in found.matches],
                [
                    (1, "complexity", "First page: Time complexity"),
                    (3, "complexity", "Third page: Space complexity"),
                ],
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

    def test_finds_all_literal_matches_with_line_locations(self) -> None:
        """Find repeated and wrapped text in a Markdown document.
        Keep exact line locations and distinguish absent or invalid queries.
        """
        with TemporaryDirectory() as directory:
            root = Path(directory)
            workspace = Workspace(root)
            workspace.write_file(
                "notes.md", "# אלצהיימר\nTime\ncomplexity and x+y x+y\n\nTIME COMPLEXITY\n"
            )
            result = find_in_document(workspace, "notes.md", "time complexity")
            self.assertEqual(result.path, "notes.md")
            self.assertEqual(result.pages_without_text, ())
            self.assertEqual(
                [(hit.matched_text, hit.start_line, hit.end_line) for hit in result.matches],
                [("Time\ncomplexity", 2, 3), ("TIME COMPLEXITY", 5, 5)],
            )
            repeated = find_in_document(workspace, "notes.md", "x+y").matches
            self.assertEqual([hit.start_line for hit in repeated], [3, 3])
            self.assertIn("and x+y x+y", repeated[0].excerpt)
            self.assertEqual(find_in_document(workspace, "notes.md", "אלצהיימר").matches[0].start_line, 1)
            self.assertEqual(find_in_document(workspace, "notes.md", "not found").matches, ())
            with self.assertRaisesRegex(ValueError, "must not be blank"):
                find_in_document(workspace, "notes.md", "  ")
            with self.assertRaisesRegex(ValueError, "outside the workspace"):
                find_in_document(workspace, "../private.md", "x+y")

    def test_adds_related_passages_and_merges_overlapping_windows(self) -> None:
        """Search a document in Hebrew and retrieve a related English passage.
        Preserve literal matches and merge overlapping results from the same paragraph.
        """
        related = "Algorithm costs scale with the input size. " * 35
        with TemporaryDirectory() as directory:
            workspace = Workspace(directory)
            workspace.write_file(
                "notes.md", f"סיבוכיות\n\nTime complexity\n{related}\n\nKitchen recipes\n"
            )

            def fake_vectors(texts: Sequence[str]) -> list[list[float]]:
                """Assign known directions to queries and passages.
                Keep unrelated content orthogonal to the search query.
                """
                return [
                    [1.0, 0.0] if text.startswith("task: ") else
                    [0.8, 0.6] if "Algorithm costs" in text else [0.0, 1.0]
                    for text in texts
                ]

            embed = Mock(side_effect=fake_vectors)
            result = find_in_document(workspace, "notes.md", "סיבוכיות", embed=embed)
            self.assertEqual(len(result.matches), 2)
            exact, semantic = result.matches
            self.assertEqual((exact.matched_text, exact.start_line, exact.similarity), ("סיבוכיות", 1, None))
            self.assertIsNone(semantic.matched_text)
            self.assertAlmostEqual(semantic.similarity, 0.8)
            self.assertEqual((semantic.start_line, semantic.end_line), (3, 4))
            self.assertIn("Time complexity", semantic.excerpt)
            self.assertEqual(embed.call_args_list[0].args[0], ["task: search result | query: סיבוכיות"])
            passages = embed.call_args_list[1].args[0]
            self.assertGreater(len(passages), 2)
            self.assertTrue(all(text.startswith("title: notes.md | text: ") for text in passages))
            self.assertFalse(any("סיבוכיות" in text for text in passages))

            strict = find_in_document(
                workspace, "notes.md", "סיבוכיות", embed=embed, min_similarity=0.9
            )
            self.assertEqual(strict.matches, (exact,))
