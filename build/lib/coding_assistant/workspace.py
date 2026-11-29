"""File and test operations for the selected workspace."""

import os
import subprocess
import sys
from pathlib import Path

_UNITTEST_RUNNER = """\
import io
import sys
import unittest

output = io.StringIO()
runner = unittest.TextTestRunner(stream=output, verbosity=2)
result = unittest.main(module=None, testRunner=runner, exit=False).result
if result.testsRun == 0 and result.wasSuccessful():
    sys.exit("No unit tests ran.")

sys.stderr.write(output.getvalue())
sys.exit(0 if result.wasSuccessful() else 1)
"""


class Workspace:
    def __init__(self, root: str | Path) -> None:
        self._root = Path(root).expanduser().resolve()
        if not self._root.is_dir():
            raise NotADirectoryError(self._root)

    def read_file(self, path: str | Path) -> str:
        """Read UTF-8 text from a file inside the workspace.
        Normalize line endings to match Python text-mode reads.
        """
        _, _, text = self.read_file_version(path)
        return text

    def read_file_version(self, path: str | Path) -> tuple[Path, bytes, str]:
        """Read a workspace file once and keep its original bytes.
        Return the resolved path, exact bytes, and text from that same read.
        """
        target = self._resolve_path(path)
        content = target.read_bytes()
        text = content.decode("utf-8").replace("\r\n", "\n").replace("\r", "\n")
        return target, content, text

    def write_file(
        self, path: str | Path, content: str, *, overwrite: bool = False
    ) -> None:
        """Create a UTF-8 file, or explicitly allow full replacement."""
        target = self._resolve_path(path)
        mode = "w" if overwrite else "x"
        with target.open(mode, encoding="utf-8", newline="") as file:
            file.write(content)

    def run_tests(self, path: str | Path) -> subprocess.CompletedProcess[str]:
        """Run unittest on an existing Python file with the workspace as cwd.
        Treat zero tests as failure. The file runs with the caller's permissions.
        """
        test_file = self._resolve_path(path)
        if test_file.suffix != ".py" or not test_file.is_file():
            raise ValueError("Test path must point to an existing Python file")

        relative_path = test_file.relative_to(self._root).as_posix()
        environment = os.environ.copy()
        environment.pop("OPENROUTER_API_KEY", None)
        return subprocess.run(
            [sys.executable, "-B", "-c", _UNITTEST_RUNNER, f"./{relative_path}"],
            cwd=self._root,
            env=environment,
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
        )

    def _resolve_path(self, path: str | Path) -> Path:
        target = (self._root / path).resolve()
        if not target.is_relative_to(self._root):
            raise ValueError(f"Path is outside the workspace ({path})")
        return target
