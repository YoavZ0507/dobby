import json
import unittest
from collections.abc import Sequence
from pathlib import Path
from stat import S_IMODE
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from coding_assistant.document_chat import DocumentChat
from coding_assistant.document_folder import find_documents
from coding_assistant.workspace import Workspace


class DocumentFolderTests(unittest.TestCase):
    def test_content_deadline_keeps_matches_from_already_examined_files(self) -> None:
        """Expire the deadline after examining the first document.
        Keep its match and report the scan as partial.
        """
        with TemporaryDirectory() as directory:
            workspace = Workspace(Path(directory))
            workspace.write_file("a.md", "Dijkstra starts from a source vertex.")
            workspace.write_file("b.md", "Dijkstra uses a priority queue.")
            with patch("coding_assistant.document_folder.monotonic", side_effect=[1.0, 15.0]):
                result = find_documents(workspace, "Dijkstra", deadline=15.0)
            self.assertEqual(result.documents_examined, 1)
            self.assertEqual([item.path for item in result.documents], ["a.md"])
            self.assertIn("results may be incomplete", result.issues[0].reason)

    def test_chat_search_uses_names_first_and_limits_content_fallback(self) -> None:
        """Search first for a matching filename and then for a topic found only in text.
        Verify the fast path opens no files and the fallback reports partial coverage.
        """
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "algorithms.pdf").write_bytes(b"not a PDF")
            (root / "b.md").write_text("Dijkstra uses a priority queue.", encoding="utf-8")
            (root / "c.md").write_text("More about Dijkstra.", encoding="utf-8")
            workspace = Workspace(root)
            model = Mock()
            embed = Mock(return_value=[[1.0, 0.0]])
            session = DocumentChat((workspace,), model, embed)
            for query in ("algorithms", "Dijkstra"):
                model.side_effect = [
                    {"role": "assistant", "tool_calls": [{"function": {
                        "name": "find_documents", "arguments": {"query": query},
                    }}]},
                    {"role": "assistant", "content": "Search finished."},
                ]
                with patch("coding_assistant.document_chat._MAX_CONTENT_FILES", 2):
                    reply = session.ask(f"Find documents about {query}")
                self.assertFalse(reply.errors)
                _, result = reply.sources[0]
                if query == "algorithms":
                    self.assertTrue(result.filenames_only)
                    self.assertEqual([item.path for item in result.documents], ["algorithms.pdf"])
                    self.assertFalse(result.issues)
                    self.assertFalse((root / ".dobby").exists())
                    embed.assert_not_called()
                else:
                    self.assertFalse(result.filenames_only)
                    self.assertEqual(result.documents_examined, 2)
                    self.assertEqual([item.path for item in result.documents], ["b.md"])
                    self.assertTrue(any("stopped at its limit" in issue.reason for issue in result.issues))

    def test_finds_unique_files_and_refreshes_only_changed_embeddings(self) -> None:
        """Search file names and content, then edit, add and delete documents.
        Check grouping, persisted vectors, private cache permissions and coverage.
        """
        with TemporaryDirectory() as directory:
            root = Path(directory)
            workspace = Workspace(root)
            workspace.write_file("Time-complexity.md", "Example material.")
            workspace.write_file("lecture.md", "Time complexity explained. Time complexity again.")
            workspace.write_file("related.txt", "Running time grows with the input size.")
            workspace.write_file("unrelated.txt", "Lunch menu.")
            (root / "broken.pdf").write_bytes(b"not a PDF")
            (root / "build").mkdir()
            workspace.write_file("build/generated.md", "Time complexity.")

            def vectors(texts: Sequence[str]) -> list[list[float]]:
                """Provide deterministic fake query and passage directions.
                Match the related explanation and keep all other examples orthogonal.
                """
                return [
                    [1.0, 0.0] if text.startswith("task: ") or "Running time" in text else [0.0, 1.0]
                    for text in texts
                ]

            embed = Mock(side_effect=vectors)
            result = find_documents(workspace, "time complexity", embed=embed)
            self.assertEqual(result.documents_examined, 5)
            self.assertEqual(
                [item.path for item in result.documents],
                ["Time-complexity.md", "lecture.md", "related.txt"],
            )
            filename, literal, semantic = result.documents
            self.assertTrue(filename.name_match)
            self.assertEqual(filename.file_uri, (root.resolve() / filename.path).as_uri())
            self.assertEqual(len(literal.matches), 2)
            self.assertEqual(semantic.matches[0].similarity, 1.0)
            self.assertEqual([issue.path for issue in result.issues], ["broken.pdf"])

            cache = root / ".dobby" / "document-index.json"
            self.assertEqual(S_IMODE(cache.stat().st_mode), 0o600)
            embed.reset_mock()
            self.assertEqual(find_documents(Workspace(root), "time complexity", embed=embed), result)
            embed.assert_called_once_with(["task: search result | query: time complexity"])

            (root / "Time-complexity.md").unlink()
            workspace.write_file("lecture.md", "Lunch menu.", overwrite=True)
            workspace.write_file("new.md", "\nTime complexity in algorithms.")
            embed.reset_mock()
            refreshed = find_documents(workspace, "time complexity", embed=embed)
            self.assertEqual([item.path for item in refreshed.documents], ["new.md", "related.txt"])
            self.assertEqual(refreshed.documents[0].matches[0].start_line, 2)
            embedded = [
                text for call in embed.call_args_list for text in call.args[0]
                if text.startswith("title:")
            ]
            self.assertEqual(
                embedded, ["title: lecture.md | text: Lunch menu.", "title: new.md | text: Time complexity in algorithms."]
            )
            self.assertNotIn("Time-complexity.md", json.loads(cache.read_text())["files"])
