import json
import os
import stat
import sys
import unittest
from contextlib import ExitStack, redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from coding_assistant.cli import main
from coding_assistant.undo_store import UndoStore


class UndoTests(unittest.TestCase):
    def setUp(self) -> None:
        """Create isolated workspace and state directories.
        Detect any attempt to instantiate an online client in these scenarios.
        """
        context = ExitStack()
        self.addCleanup(context.close)
        temp = Path(context.enter_context(TemporaryDirectory()))
        self.workspace = temp / "workspace"
        self.workspace.mkdir()
        self.state = temp / "state"
        self.replay = temp / "replay.json"
        context.enter_context(patch.dict(os.environ, {"XDG_STATE_HOME": str(self.state)}))
        for client in ("OpenRouterClient", "RespanTrace"):
            context.enter_context(patch(f"coding_assistant.cli.{client}", side_effect=AssertionError(client)))

    def _edit(self, writes: tuple[tuple[str, str], ...], *, limit: int = 10) -> None:
        """Feed scripted write requests through the same CLI used in a live run.
        Omit the final reply when intentionally testing the model call limit.
        """
        steps = [
            {"tool_calls": [{
                "id": f"edit-{index}", "name": "write_file",
                "arguments": {"path": path, "content": text, "overwrite": (self.workspace / path).exists()},
            }]}
            for index, (path, text) in enumerate(writes)
        ]
        if len(steps) < limit:
            steps.append({"content": "Done."})
        self.replay.write_text(json.dumps({"replies": steps}), encoding="utf-8")
        command = [
            "dobby", "--workspace", str(self.workspace), "--replay", str(self.replay),
            "--max-model-calls", str(limit), "Edit the workspace.",
        ]
        with patch.object(sys, "argv", command), redirect_stdout(StringIO()), redirect_stderr(StringIO()):
            if len(writes) < limit:
                self.assertEqual(main(), 0)
            else:
                with self.assertRaises(SystemExit) as stopped:
                    main()
                self.assertEqual(stopped.exception.code, 1)

    def _undo(self, answer: str = "yes") -> tuple[int, str, str]:
        """Invoke undo through the CLI and capture its separate output streams.
        Provide the requested confirmation in place of a terminal user.
        """
        argv = ["dobby", "undo", "--workspace", str(self.workspace)]
        with (
            patch.object(sys, "argv", argv), patch("builtins.input", return_value=answer),
            redirect_stdout(StringIO()) as stdout, redirect_stderr(StringIO()) as stderr,
        ):
            code = main()
        return code, stdout.getvalue(), stderr.getvalue()

    def test_restores_multiple_files_and_removes_only_files_created_by_dobby(self) -> None:
        """Persist a run with repeated updates and a newly created empty file.
        Keep the record on refusal or no-op runs and consume it after approval.
        """
        first = self.workspace / "first.py"
        second = self.workspace / "second.py"
        created = self.workspace / "new.py"
        first.write_bytes(b"# personal edit\r\nfirst = 1\r\n")
        second.write_bytes(b"second = 1")
        second.chmod(0o751)
        self._edit((("first.py", "first = 2\n"), ("first.py", "first = 3\n"), ("second.py", "second = 2\n"), ("new.py", "")))
        self._edit(())
        record, = (self.state / "dobby" / "undo").glob("*.json")
        self.assertEqual(stat.S_IMODE(record.stat().st_mode), 0o600)
        status, output, _ = self._undo("no")
        self.assertEqual(status, 1)
        self.assertIn("Restore: 'first.py'", output)
        self.assertIn("Remove: 'new.py'", output)
        self.assertTrue(record.exists())
        self.assertEqual(first.read_bytes(), b"first = 3\n")
        self.assertTrue(created.exists())

        self.assertEqual(self._undo()[0], 0)
        self.assertEqual(first.read_bytes(), b"# personal edit\r\nfirst = 1\r\n")
        self.assertEqual(second.read_bytes(), b"second = 1")
        self.assertEqual(stat.S_IMODE(second.stat().st_mode), 0o751)
        self.assertFalse(created.exists())
        self.assertFalse(record.exists())
        self.assertIn("No Dobby run to undo", self._undo()[1])

    def test_undo_detects_manual_edits_before_and_during_confirmation(self) -> None:
        """Introduce both an existing conflict and a change during approval.
        Leave all files intact and preserve the record for another attempt.
        """
        first = self.workspace / "a.py"
        second = self.workspace / "b.py"
        for path in (first, second):
            path.write_text("old\n", encoding="utf-8")
        self._edit((("a.py", "new\n"), ("b.py", "new\n")))
        second.write_text("manual\n", encoding="utf-8")
        status, output, error = self._undo()
        self.assertEqual(status, 1)
        self.assertEqual(output, "")
        self.assertIn("File changed since Dobby edited it: b.py", error)
        self.assertEqual(first.read_text(encoding="utf-8"), "new\n")
        second.write_text("new\n", encoding="utf-8")

        def change_then_confirm(_prompt: str) -> str:
            """Edit the second file while the confirmation prompt is open.
            Return approval so the CLI must detect the change itself.
            """
            second.write_text("manual during preview\n", encoding="utf-8")
            return "yes"

        with (
            patch.object(sys, "argv", ["dobby", "undo", "--workspace", str(self.workspace)]),
            patch("builtins.input", side_effect=change_then_confirm),
            redirect_stdout(StringIO()), redirect_stderr(StringIO()) as stderr,
        ):
            self.assertEqual(main(), 1)
            self.assertIn("b.py", stderr.getvalue())
        self.assertEqual(first.read_text(encoding="utf-8"), "new\n")
        self.assertEqual(second.read_text(encoding="utf-8"), "manual during preview\n")
        self.assertTrue(tuple((self.state / "dobby" / "undo").glob("*.json")))

    def test_restores_after_a_run_stops_at_its_call_limit(self) -> None:
        """Stop an edit run after it creates a file.
        Allow that partial run to be undone with an ordinary undo command.
        """
        self._edit((("partial.py", "value = 1\n"),), limit=1)
        self.assertTrue((self.workspace / "partial.py").is_file())
        self.assertEqual(self._undo()[0], 0)
        self.assertFalse((self.workspace / "partial.py").exists())

    def test_restore_failure_rolls_back_completed_steps(self) -> None:
        """Fail the second restore after the first one was applied.
        Restore the pre-undo state and allow retry with the same record.
        """
        for name in ("a.py", "b.py"):
            (self.workspace / name).write_text("old\n", encoding="utf-8")
        self._edit((("a.py", "new\n"), ("b.py", "new\n")))
        replace = Path.replace

        def fail_second(source: Path, target: Path) -> Path:
            """Simulate a filesystem failure at the second replacement.
            Let rollback replacements and all other writes use the real filesystem.
            """
            if source.name == "before" and target.name == "b.py":
                raise OSError("simulated loss of write access")
            return replace(source, target)

        with patch.object(Path, "replace", autospec=True, side_effect=fail_second):
            status, _, error = self._undo()
        self.assertEqual(status, 1)
        self.assertIn("simulated loss of write access", error)
        self.assertEqual((self.workspace / "a.py").read_bytes(), b"new\n")
        self.assertEqual((self.workspace / "b.py").read_bytes(), b"new\n")
        self.assertEqual(self._undo()[0], 0)

    def test_refuses_an_escaping_symlink_and_a_concurrent_undo(self) -> None:
        """Keep the edit locked, then replace its target with an external link.
        Refuse both the overlapping undo command and the path outside the workspace.
        """
        self._edit((("a.py", "new\n"),))
        with UndoStore(self.workspace).locked():
            self.assertIn("Another Dobby edit or undo", self._undo()[2])
        external = self.workspace.parent / "external.py"
        external.write_bytes(b"new\n")
        target = self.workspace / "a.py"
        target.unlink()
        target.symlink_to(external)
        status, _, error = self._undo()
        self.assertEqual(status, 1)
        self.assertIn("outside the workspace", error)
        self.assertTrue(target.is_symlink())
        self.assertEqual(external.read_bytes(), b"new\n")
