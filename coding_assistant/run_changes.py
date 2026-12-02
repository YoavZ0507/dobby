"""Collect and render edits applied during a single harness run."""

import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory


class RunChanges:
    def __init__(self) -> None:
        """Start an empty record of writes for this run.
        Keep source snapshots in memory until the report is generated.
        """
        self._files: dict[Path, tuple[bytes | None, bytes]] = {}

    def record(self, path: Path, before: bytes | None, after: bytes) -> None:
        """Record an applied write using its canonical workspace-relative path.
        Keep the first baseline across subsequent edits to the same file.
        """
        original = self._files[path][0] if path in self._files else before
        self._files[path] = (original, after)

    def files(self) -> dict[Path, tuple[bytes | None, bytes]]:
        """Return net changes ordered by workspace-relative path.
        Include newly created files even when their content is empty.
        """
        return {
            path: (before, after)
            for path, (before, after) in sorted(self._files.items())
            if before != after
        }

    def diff(self) -> str:
        """Compare only the recorded versions using Git's unified diff format.
        Stage the snapshots privately without using the workspace Git index.
        """
        changes = self.files()
        if not changes:
            return ""
        with TemporaryDirectory(prefix="dobby-changes-") as directory:
            staging = Path(directory)
            before_root = staging / "before"
            after_root = staging / "after"
            before_root.mkdir()
            after_root.mkdir()
            for path, (before, after) in changes.items():
                if before is not None:
                    old_file = before_root / path
                    old_file.parent.mkdir(parents=True, exist_ok=True)
                    old_file.write_bytes(before)
                new_file = after_root / path
                new_file.parent.mkdir(parents=True, exist_ok=True)
                new_file.write_bytes(after)
            result = subprocess.run(
                [
                    "git", "diff", "--no-index", "--no-color", "--no-ext-diff",
                    "--no-textconv", "--no-renames", "--no-prefix", "--", "before", "after",
                ],
                cwd=staging,
                env={
                    "PATH": os.environ.get("PATH", os.defpath),
                    "GIT_CONFIG_GLOBAL": os.devnull,
                    "GIT_CONFIG_NOSYSTEM": "1",
                    "GIT_CEILING_DIRECTORIES": str(staging.parent.resolve()),
                },
                capture_output=True,
                check=False,
                timeout=30,
            )
        if result.returncode not in (0, 1) or result.stderr:
            detail = result.stderr.decode("utf-8", errors="replace").strip()
            raise RuntimeError(detail or f"git diff exited with status {result.returncode}")
        return result.stdout.decode("utf-8", errors="replace")
