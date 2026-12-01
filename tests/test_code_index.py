import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

from coding_assistant.code_index import refresh_code_index
from coding_assistant.workspace import Workspace


class CodeIndexTests(unittest.TestCase):
    def test_refresh_reuses_vectors_and_updates_current_blocks(self) -> None:
        """Index files and refresh after moving, editing, adding and deleting code.
        Verify persistent reuse, current line ranges and recovery from a failed refresh.
        """
        steady = "def steady():\n    return 1"
        old_changed = "def changed():\n    return 2"
        new_changed = "def changed():\n    return 20"
        obsolete = "def obsolete():\n    return 3"
        added = "def added():\n    return 4"

        with TemporaryDirectory() as directory:
            workspace = Workspace(directory)
            workspace.write_file("conversion.py", f"{steady}\n\n{old_changed}\n")
            workspace.write_file("obsolete.py", f"{obsolete}\n")
            embed = Mock(return_value=[[1.0, 0.0], [2.0, 0.0], [3.0, 0.0]])
            initial = refresh_code_index(workspace, embed, model_id="test-model")
            embed.assert_called_once_with([steady, old_changed, obsolete])
            self.assertEqual([entry.name for entry in initial], ["steady", "changed", "obsolete"])

            no_embed = Mock(side_effect=AssertionError("Unchanged code should use the cache"))
            self.assertEqual(
                refresh_code_index(Workspace(directory), no_embed, model_id="test-model"),
                initial,
            )
            no_embed.assert_not_called()

            workspace.write_file(
                "conversion.py", f"# New header\n\n{steady}\n\n{new_changed}\n", overwrite=True
            )
            (Path(directory) / "obsolete.py").unlink()
            workspace.write_file("second.py", f"{added}\n")
            embed = Mock(return_value=[[20.0, 0.0], [4.0, 0.0]])
            updated = refresh_code_index(Workspace(directory), embed, model_id="test-model")

            embed.assert_called_once_with([new_changed, added])
            self.assertEqual(
                [(entry.path, entry.name, entry.start_line, entry.end_line) for entry in updated],
                [
                    ("conversion.py", "steady", 3, 4),
                    ("conversion.py", "changed", 6, 7),
                    ("second.py", "added", 1, 2),
                ],
            )
            self.assertEqual([entry.vector for entry in updated], [[1.0, 0.0], [20.0, 0.0], [4.0, 0.0]])
            cache = Path(directory) / ".dobby" / "code-index.json"
            saved = cache.read_text(encoding="utf-8")
            self.assertEqual(
                [entry["name"] for entry in json.loads(saved)["blocks"]],
                ["steady", "changed", "added"],
            )
            self.assertNotIn("def steady()", saved)

            failure = Mock(side_effect=RuntimeError("Model unavailable"))
            with self.assertRaisesRegex(RuntimeError, "Model unavailable"):
                refresh_code_index(workspace, failure, model_id="new-model")
            failure.assert_called_once_with([steady, new_changed, added])
            self.assertEqual(cache.read_text(encoding="utf-8"), saved)

    def test_refresh_recovers_from_an_invalid_cache(self) -> None:
        """Refresh from unreadable or invalid cached data.
        Verify the index recovers and rejects a mismatched embedding batch.
        """
        with TemporaryDirectory() as directory:
            workspace = Workspace(directory)
            workspace.write_file("conversion.py", "def convert():\n    return 1\n")
            cache = Path(directory) / ".dobby" / "code-index.json"
            cache.parent.mkdir()
            cache.write_text("invalid JSON", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "one finite embedding vector per code block"):
                refresh_code_index(workspace, Mock(return_value=[]), model_id="test-model")
            self.assertEqual(cache.read_text(encoding="utf-8"), "invalid JSON")

            embed = Mock(return_value=[[0.5, 0.5]])
            entries = refresh_code_index(workspace, embed, model_id="test-model")
            embed.assert_called_once_with(["def convert():\n    return 1"])
            self.assertEqual(entries[0].vector, [0.5, 0.5])
            self.assertEqual(json.loads(cache.read_text(encoding="utf-8"))["model"], "test-model")
