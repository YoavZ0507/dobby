import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from coding_assistant.workspace import Workspace


class WorkspaceTests(unittest.TestCase):
    def setUp(self) -> None:
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.parent = Path(directory.name)
        self.root = self.parent / "demo"
        self.root.mkdir()
        self.workspace = Workspace(self.root)

    def test_list_files_returns_only_discoverable_relative_paths(self) -> None:
        """List an empty workspace and then a mix of visible and excluded files.
        Verify sorted relative paths and file names containing whitespace.
        """
        self.assertEqual(self.workspace.list_files(), [])
        for relative in (
            "z.py",
            "pkg/a b.py",
            "notes\ncontinued.txt",
            ".env",
            ".git/config",
            "pkg/credentials.json",
            "pkg/cert.PEM",
            "pkg/node_modules/library.js",
            "pkg/build/generated.py",
            "project.egg-info/PKG-INFO",
            "ignored.txt",
            ".rgignore",
            ".gitignore",
        ):
            target = self.root / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.touch()
        (self.root / ".gitignore").write_text("ignored.txt\n!.env\n", encoding="utf-8")
        outside = self.parent / "outside.py"
        outside.touch()
        (self.root / "symlink.py").symlink_to(outside)

        self.assertEqual(
            self.workspace.list_files(), ["notes\ncontinued.txt", "pkg/a b.py", "z.py"]
        )

    def test_search_lines_returns_literal_matches_only_from_discoverable_files(self) -> None:
        """Search across workspace files and verify relative paths and matching lines.
        Cover exclusions, no matches and malformed queries in the same workspace.
        """
        query = "--meter[1]"
        (self.root / "a notes.txt").write_bytes(
            b"header\r\n  --meter[1] and --meter[1]  \r\n--METER[1]\r\n"
        )
        (self.root / "z\nnotes.txt").write_text(f"distance {query}", encoding="utf-8")
        (self.root / ".gitignore").write_text("ignored.txt\n!.env\n", encoding="utf-8")
        for relative in (
            ".env", ".git/config", "credentials.json", "vendor/helper.py",
            "dist/generated.py", "bundle.min.js", "ignored.txt",
        ):
            target = self.root / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(query, encoding="utf-8")
        outside = self.parent / "outside.txt"
        outside.write_text(query, encoding="utf-8")
        (self.root / "external.txt").symlink_to(outside)

        self.assertEqual(
            self.workspace.search_lines(query),
            [
                {"path": "a notes.txt", "line_number": 2, "text": f"  {query} and {query}  "},
                {"path": "z\nnotes.txt", "line_number": 1, "text": f"distance {query}"},
            ],
        )
        self.assertEqual(self.workspace.search_lines("absent"), [])
        for invalid in ("", "  ", "two\nlines", "nul\0character"):
            with self.subTest(query=invalid), self.assertRaisesRegex(ValueError, "Search query"):
                self.workspace.search_lines(invalid)

    def test_read_file_returns_utf8_text(self) -> None:
        (self.root / "demo.py").write_text("# קילומטר\n", encoding="utf-8")

        self.assertEqual(self.workspace.read_file("demo.py"), "# קילומטר\n")

    def test_read_file_reports_missing_file(self) -> None:
        with self.assertRaises(FileNotFoundError):
            self.workspace.read_file("missing.py")

    def test_read_file_rejects_invalid_utf8(self) -> None:
        (self.root / "demo.py").write_bytes(b"\xff")

        with self.assertRaises(UnicodeDecodeError):
            self.workspace.read_file("demo.py")

    def test_write_file_creates_a_new_file(self) -> None:
        self.workspace.write_file("demo.py", "# new file\n")

        self.assertEqual(
            (self.root / "demo.py").read_text(encoding="utf-8"), "# new file\n"
        )

    def test_write_file_refuses_existing_filename(self) -> None:
        target = self.root / "demo.py"
        target.write_bytes(b"# original contents\n")

        with self.assertRaises(FileExistsError):
            self.workspace.write_file("demo.py", "# attempted replacement\n")

        self.assertEqual(target.read_bytes(), b"# original contents\n")

    def test_write_file_allows_explicit_full_replacement(self) -> None:
        target = self.root / "demo.py"
        target.write_text("# original contents\n", encoding="utf-8")

        self.workspace.write_file("demo.py", "# updated\n", overwrite=True)

        self.assertEqual(target.read_text(encoding="utf-8"), "# updated\n")

    def test_diff_applies_when_only_another_file_changed(self) -> None:
        """Apply a patch with a valid snapshot while a different file changes.
        Preserve both the unrelated change and the target's executable bit.
        """
        target = self.root / "demo.py"
        target.write_bytes(b"value = 1\n")
        target.chmod(0o755)
        path, content, _ = self.workspace.read_file_version("demo.py")
        unrelated = self.root / "other.py"
        unrelated.write_bytes(b"other = True\n")
        diff = "--- a/demo.py\n+++ b/demo.py\n@@ -1 +1 @@\n-value = 1\n+value = 2\n"

        self.workspace.apply_diff("demo.py", diff, {path: content})

        self.assertEqual(target.read_bytes(), b"value = 2\n")
        self.assertEqual(target.stat().st_mode & 0o777, 0o755)
        self.assertEqual(unrelated.read_bytes(), b"other = True\n")

    def test_diff_rejects_an_unread_or_changed_target(self) -> None:
        """Try to patch a file without a matching read snapshot.
        Verify that the newer content survives both attempts.
        """
        target = self.root / "demo.py"
        target.write_bytes(b"value = 1\n")
        path, content, _ = self.workspace.read_file_version("demo.py")
        target.write_bytes(b"value = 3\n")
        diff = "--- a/demo.py\n+++ b/demo.py\n@@ -1 +1 @@\n-value = 1\n+value = 2\n"

        with self.assertRaisesRegex(ValueError, "Read demo.py"):
            self.workspace.apply_diff("demo.py", diff, {})
        with self.assertRaisesRegex(ValueError, "File changed since it was read"):
            self.workspace.apply_diff("demo.py", diff, {path: content})
        self.assertEqual(target.read_bytes(), b"value = 3\n")

        def approve_after_external_edit(_path: str, _diff: str) -> bool:
            """Simulate another editor saving while approval is pending.
            Approve the original preview after the file has changed.
            """
            self.assertEqual(target.read_bytes(), content)
            target.write_bytes(b"value = 4\n")
            return True

        target.write_bytes(content)
        with self.assertRaisesRegex(ValueError, "File changed since it was read"):
            self.workspace.apply_diff(
                "demo.py", diff, {path: content}, on_preview=approve_after_external_edit
            )
        self.assertEqual(target.read_bytes(), b"value = 4\n")

    def test_diff_leaves_original_intact_when_a_later_hunk_fails(self) -> None:
        """Propose two hunks with one matching and one incompatible.
        Verify that neither changes the original file when the full patch fails.
        """
        target = self.root / "demo.py"
        target.write_bytes(b"one\ntwo\nthree\n")
        path, content, _ = self.workspace.read_file_version("demo.py")
        diff = (
            "--- a/demo.py\n+++ b/demo.py\n"
            "@@ -1 +1 @@\n-one\n+first\n"
            "@@ -3 +3 @@\n-wrong\n+last\n"
        )

        with self.assertRaisesRegex(ValueError, "patch does not apply"):
            self.workspace.apply_diff("demo.py", diff, {path: content})
        self.assertEqual(target.read_bytes(), content)

    def test_diff_diagnoses_invalid_unified_diff_formats(self) -> None:
        """Submit malformed diff variants against a valid file snapshot.
        Verify each diagnostic and preserve the original file.
        """
        filename = "demo.py"
        original = b"before\n"
        self.workspace.write_file(filename, original.decode())
        target, _, _ = self.workspace.read_file_version(filename)
        diff = "--- a/demo.py\n+++ b/demo.py\n@@ -1 +1 @@\n-before\n+after\n"
        for rejected, error in (
            ("*** Begin Patch\n*** Update File: demo.py\n@@\n-before\n+after\n", "remove the"),
            (diff.replace("\n", "\\n"), "actual line breaks"),
            (diff.split("\n", 2)[-1], "Missing consecutive file headers"),
            (diff.replace("@@ -1 +1 @@\n", ""), "Missing hunk header"),
            (diff.replace("@@ -1 +1 @@", "@@"), "Line 3: invalid hunk header"),
        ):
            with self.subTest(error=error):
                with self.assertRaisesRegex(ValueError, error):
                    self.workspace.apply_diff(filename, rejected, {target: original})
                self.assertEqual(target.read_bytes(), original)

    def test_diff_rejects_a_patch_targeting_more_than_one_file(self) -> None:
        """Propose changes to the requested file and another file.
        Verify that both files keep their original content.
        """
        target = self.root / "demo.py"
        other = self.root / "other.py"
        target.write_bytes(b"one\n")
        other.write_bytes(b"one\n")
        path, content, _ = self.workspace.read_file_version("demo.py")
        single = "--- a/demo.py\n+++ b/demo.py\n@@ -1 +1 @@\n-one\n+two\n"

        with self.assertRaisesRegex(ValueError, "only the requested existing file"):
            self.workspace.apply_diff(
                "demo.py",
                single + single.replace("demo.py", "other.py"),
                {path: content},
            )
        self.assertEqual(target.read_bytes(), b"one\n")
        self.assertEqual(other.read_bytes(), b"one\n")

    def test_run_tests_reports_success_and_output(self) -> None:
        (self.root / "demo.py").write_text(
            "import unittest\n"
            "from pathlib import Path\n"
            "\n"
            "class DemoTest(unittest.TestCase):\n"
            "    def test_example(self):\n"
            "        print('demo test ran')\n"
            "        self.assertTrue(Path('demo.py').is_file())\n",
            encoding="utf-8",
        )

        result = self.workspace.run_tests("demo.py")

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("demo test ran", result.stdout)
        self.assertIn("Ran 1 test", result.stderr)

    def test_run_tests_reports_a_failed_assertion(self) -> None:
        (self.root / "demo.py").write_text(
            "import unittest\n"
            "\n"
            "class DemoTest(unittest.TestCase):\n"
            "    def test_example(self):\n"
            "        self.assertEqual(1, 2)\n",
            encoding="utf-8",
        )

        result = self.workspace.run_tests("demo.py")

        self.assertEqual(result.returncode, 1)
        self.assertIn("AssertionError", result.stderr)

    def test_run_tests_reports_zero_tests_as_failure(self) -> None:
        """Run a valid Python file that defines no unit tests.
        Check that the runner reports why the command failed.
        """
        (self.root / "demo.py").write_text("value = 42\n", encoding="utf-8")

        result = self.workspace.run_tests("demo.py")

        self.assertEqual(result.returncode, 1)
        self.assertEqual(result.stderr.strip(), "No unit tests ran.")

    def test_run_tests_reports_malformed_python(self) -> None:
        (self.root / "demo.py").write_text("def invalid(\n", encoding="utf-8")

        result = self.workspace.run_tests("demo.py")

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("SyntaxError", result.stderr)

    def test_run_tests_rejects_non_python_files(self) -> None:
        (self.root / "demo.txt").write_text("Some text\n", encoding="utf-8")

        with self.assertRaisesRegex(ValueError, "existing Python file"):
            self.workspace.run_tests("demo.txt")

    def test_tools_reject_paths_outside_the_workspace(self) -> None:
        outside = self.parent / "outside.py"
        outside.write_bytes(b"# outside the workspace\n")
        (self.root / "external.py").symlink_to(outside)

        for path in ("../outside.py", str(outside), "external.py"):
            with self.subTest(path=path):
                with self.assertRaisesRegex(ValueError, "outside the workspace"):
                    self.workspace.read_file(path)
                with self.assertRaisesRegex(ValueError, "outside the workspace"):
                    self.workspace.write_file(path, "# attempted replacement\n", overwrite=True)
                with self.assertRaisesRegex(ValueError, "outside the workspace"):
                    self.workspace.run_tests(path)

        self.assertEqual(outside.read_bytes(), b"# outside the workspace\n")
