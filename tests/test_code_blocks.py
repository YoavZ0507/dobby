import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from coding_assistant.code_blocks import (
    CodeBlock,
    collect_code_blocks,
    extract_code_blocks,
)
from coding_assistant.workspace import Workspace


class CodeBlockTests(unittest.TestCase):
    def test_extracts_qualified_functions_and_inclusive_ranges(self) -> None:
        """Extract decorated, nested and conditional definitions from one source file.
        Check their names, line ranges and exact source slices.
        """
        source = (
            "@(\n"
            "    decorate\n"
            ")\n"
            "def outer():\n"
            "    async def nested():\n"
            "        return 1\n"
            "    return nested\n"
            "\n"
            "class Handler:\n"
            "    @staticmethod\n"
            '    def method(): return "first\u2028second"\n'
            "\n"
            "if True:\n"
            "    def conditional():\n"
            "        return 2"
        )
        lines = source.split("\n")
        self.assertEqual(
            extract_code_blocks("pkg/sample.py", source),
            [
                CodeBlock("pkg/sample.py", name, start, end, "\n".join(lines[start - 1 : end]))
                for name, start, end in (
                    ("outer", 1, 7),
                    ("outer.nested", 5, 6),
                    ("Handler.method", 10, 11),
                    ("conditional", 14, 15),
                )
            ],
        )

    def test_collects_only_discoverable_valid_python_files(self) -> None:
        """Collect blocks across visible files in the selected workspace.
        Verify that ignored, non-Python, malformed and external files are excluded.
        """
        with TemporaryDirectory() as directory:
            parent = Path(directory)
            root = parent / "workspace"
            root.mkdir()
            samples = {
                "app.py": b"def main():\r\n    return 1\r\n",
                "pkg/logic.py": b"# module\n\ndef convert():\n    return 2\n",
                "bad.py": b"def invalid(:\n",
                "encoded.py": b"\xff",
                "notes.txt": b"def invisible(): pass\n",
                "ignored.py": b"def invisible(): pass\n",
                ".gitignore": b"ignored.py\n",
                "build/generated.py": b"def invisible(): pass\n",
            }
            for path, content in samples.items():
                target = root / path
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(content)
            outside = parent / "outside.py"
            outside.write_bytes(b"def invisible(): pass\n")
            (root / "external.py").symlink_to(outside)

            self.assertEqual(
                collect_code_blocks(Workspace(root)),
                [
                    CodeBlock("app.py", "main", 1, 2, "def main():\n    return 1"),
                    CodeBlock("pkg/logic.py", "convert", 3, 4, "def convert():\n    return 2"),
                ],
            )
