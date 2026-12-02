"""File and test operations for the selected workspace."""

import base64
import json
import os
import re
import stat
import subprocess
import sys
from collections.abc import Callable, Mapping
from itertools import pairwise
from pathlib import Path
from tempfile import TemporaryDirectory

_DISCOVERY_EXCLUSIONS = (
    "!.*",
    "!{node_modules,vendor,venv,site-packages,__pycache__,build,dist,coverage,target}",
    "!{secrets,credentials,*.egg-info}",
    "!{.env*,secrets.*,credentials.*,id_rsa,id_ed25519,*.pem,*.key,*.p12,*.pfx,*.keystore}",
    "!{*.pyc,*.pyo,*.min.js,*.min.css,*.map}",
)

_HUNK_HEADER = re.compile(
    r"@@ -(?P<old_start>[0-9]+)(?:,(?P<old_count>[0-9]+))? "
    r"\+[0-9]+(?:,(?P<new_count>[0-9]+))? @@(?:[ \t].*)?"
)
_NO_NEWLINE_MARKER = r"\ No newline at end of file"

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


def _git_apply(directory: Path, patch: bytes, *options: str) -> bytes:
    """Run Git's patch parser in an isolated staging directory.
    Return its output or raise an error with the reason the patch was rejected.
    """
    result = subprocess.run(
        ["git", "apply", "--whitespace=nowarn", "--unidiff-zero", *options],
        input=patch,
        cwd=directory,
        env={
            "PATH": os.environ.get("PATH", os.defpath),
            "GIT_CEILING_DIRECTORIES": str(directory.parent),
            "GIT_CONFIG_GLOBAL": os.devnull,
            "GIT_CONFIG_NOSYSTEM": "1",
        },
        capture_output=True,
        check=False,
        timeout=30,
    )
    if result.returncode:
        detail = result.stderr.decode("utf-8", errors="replace").strip()
        raise ValueError(detail or "Git could not apply the diff")
    return result.stdout


def _diff_format_issue(diff: str) -> str | None:
    """Diagnose recognizable format mistakes after Git rejects a patch.
    Leave other rejections to Git so its full parser remains authoritative.
    """
    if diff.lstrip().startswith("*** Begin Patch"):
        return "Line 1: remove the *** Begin Patch wrapper and use a Git unified diff."
    if "\n" not in diff.rstrip("\r\n") and "\\n" in diff:
        return r"Line 1: use actual line breaks in the diff, not literal \n sequences."

    lines = diff.splitlines()
    if not any(
        old.startswith("--- ") and new.startswith("+++ ")
        for old, new in pairwise(lines)
    ):
        return "Missing consecutive file headers: use --- a/<path> followed by +++ b/<path>."

    hunk_starts = [index for index, line in enumerate(lines) if line.startswith("@@")]
    if not hunk_starts:
        return "Missing hunk header: use @@ -old_start,old_count +new_start,new_count @@."
    for start, end in zip(hunk_starts, [*hunk_starts[1:], len(lines)], strict=True):
        header = _HUNK_HEADER.fullmatch(lines[start])
        if header is None:
            return (
                f"Line {start + 1}: invalid hunk header. "
                "Use @@ -old_start,old_count +new_start,new_count @@ with real line ranges."
            )
        old_count = new_count = 0
        for line in lines[start + 1 : end]:
            if line == _NO_NEWLINE_MARKER:
                continue
            if not line.startswith((" ", "-", "+")):
                break
            old_count += int(line[0] != "+")
            new_count += int(line[0] != "-")
        old_range = int(header["old_count"] or 1)
        new_range = int(header["new_count"] or 1)
        if (old_count, new_count) != (old_range, new_range):
            return (
                f"Line {start + 1}: hunk header declares {old_range} old and {new_range} new "
                f"lines, but the hunk contains {old_count} old and {new_count} new lines. "
                "Count context lines on both sides and use the entire hunk in the diff."
            )
    return None


def _diff_with_old_eof_marker(diff: str, original: bytes) -> bytes | None:
    """Build a diagnostic candidate when a hunk includes an unterminated old line.
    Match the original final line exactly and leave the proposed edit untouched.
    """
    if not original or original.endswith(b"\n"):
        return None
    old_eof = original.count(b"\n") + 1
    last_line = original.rsplit(b"\n", 1)[-1]
    lines = (diff if diff.endswith("\n") else diff + "\n").split("\n")
    old_line = 0
    for index, line in enumerate(lines[:-1]):
        if line.startswith("@@"):
            header = _HUNK_HEADER.fullmatch(line)
            old_line = int(header["old_start"]) if header else 0
        elif old_line and line.startswith((" ", "-")):
            if (
                old_line == old_eof
                and line[1:].encode("utf-8") == last_line
                and lines[index + 1] != _NO_NEWLINE_MARKER
            ):
                lines.insert(index + 1, _NO_NEWLINE_MARKER)
                return "\n".join(lines).encode("utf-8")
            old_line += 1
    return None


class Workspace:
    def __init__(
        self, root: str | Path, *, on_change: Callable[[Path, bytes | None, bytes], None] | None = None,
    ) -> None:
        """Resolve the workspace root and verify it is a directory.
        Optionally report each successful edit with its before and after contents.
        """
        self._root = Path(root).expanduser().resolve()
        if not self._root.is_dir():
            raise NotADirectoryError(self._root)
        self._on_change = on_change

    @property
    def root(self) -> Path:
        """Expose the resolved root of the selected workspace.
        Use it to associate local metadata with this workspace.
        """
        return self._root

    def list_files(self) -> list[str]:
        """List discoverable paths relative to the resolved workspace.
        Honor workspace ignore files and skip secrets, symlinks and generated files.
        """
        output = self._run_discovery("list_files", "--files", "--null")
        return sorted(os.fsdecode(path) for path in output.split(b"\0") if path)

    def search_lines(self, query: str) -> list[dict[str, str | int]]:
        """Find lines containing a literal, case-sensitive query in workspace files.
        Return relative paths, one-based line numbers and matching text in path order.
        """
        if not query.strip() or any(character in query for character in "\r\n\0"):
            raise ValueError("Search query must be non-blank single-line text without NUL")
        output = self._run_discovery(
            "search_lines",
            "--json",
            "--fixed-strings",
            "--case-sensitive",
            "--crlf",
            "--sort", "path",
            "--regexp", query,
            "--", ".",
        )
        matches: list[dict[str, str | int]] = []
        for record in output.splitlines():
            event = json.loads(record)
            if event["type"] != "match":
                continue
            data = event["data"]
            path = data["path"]
            filename = (
                path["text"] if "text" in path
                else os.fsdecode(base64.b64decode(path["bytes"]))
            )
            line = data["lines"]
            content = (
                line["text"] if "text" in line
                else base64.b64decode(line["bytes"]).decode("utf-8", errors="replace")
            )
            matches.append(
                {
                    "path": filename.removeprefix("./"),
                    "line_number": data["line_number"],
                    "text": content.removesuffix("\r\n").removesuffix("\n"),
                }
            )
        return matches

    def _run_discovery(self, tool_name: str, *arguments: str) -> bytes:
        """Run ripgrep with the same workspace exclusions for listing and searching.
        Return raw output or surface a failure in the calling tool.
        """
        command = [
            "rg",
            "--no-config",
            "--no-require-git",
            "--no-ignore-parent",
            "--no-ignore-global",
            "--no-ignore-exclude",
        ]
        for glob in _DISCOVERY_EXCLUSIONS:
            command.extend(("--iglob", glob))
        command.extend(arguments)
        try:
            result = subprocess.run(
                command,
                cwd=self._root,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                check=False,
                timeout=30,
            )
        except FileNotFoundError as error:
            raise RuntimeError(f"{tool_name} requires ripgrep (rg) on PATH") from error
        if result.returncode not in (0, 1):
            details = result.stderr.decode("utf-8", errors="replace").strip()
            raise RuntimeError(details or f"ripgrep could not complete {tool_name}")
        return result.stdout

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
        target = self.resolve_path(path)
        content = target.read_bytes()
        text = content.decode("utf-8").replace("\r\n", "\n").replace("\r", "\n")
        return target, content, text

    def write_file(
        self, path: str | Path, content: str, *, overwrite: bool = False
    ) -> None:
        """Create a UTF-8 file, or explicitly allow full replacement.
        Report successful writes when change tracking is enabled.
        """
        target = self.resolve_path(path)
        before = None
        if self._on_change is not None and overwrite:
            try:
                before = target.read_bytes()
            except FileNotFoundError:
                pass
        mode = "w" if overwrite else "x"
        with target.open(mode, encoding="utf-8", newline="") as file:
            file.write(content)
        if self._on_change is not None:
            self._on_change(target.relative_to(self._root), before, content.encode("utf-8"))

    def apply_diff(
        self,
        path: str,
        diff: str,
        file_versions: Mapping[Path, bytes],
        *,
        on_preview: Callable[[str, str], bool | None] | None = None,
    ) -> bool | None:
        """Validate one textual patch against the exact version the model read.
        Request approval when configured and replace the target only after approval.
        """
        target = self.resolve_path(path)
        expected = file_versions.get(target)
        if expected is None:
            raise ValueError(f"Read {path} before proposing a diff")
        if not target.is_file() or target.read_bytes() != expected:
            raise ValueError(f"File changed since it was read ({path})")

        relative = target.relative_to(self._root)
        patch = (diff if diff.endswith("\n") else diff + "\n").encode("utf-8")
        with TemporaryDirectory() as directory:
            staging = Path(directory).resolve()
            try:
                stats = _git_apply(staging, patch, "--numstat", "--summary", "-z")
            except ValueError as error:
                detail = _diff_format_issue(diff)
                if detail is not None:
                    raise ValueError(detail) from error
                raise
            fields = stats.removesuffix(b"\0").split(b"\t", 2)
            if (
                len(fields) != 3
                or not all(field.isdigit() for field in fields[:2])
                or fields[2] != os.fsencode(relative.as_posix())
            ):
                raise ValueError(
                    "The diff must modify only the requested existing file"
                )

            staged_file = staging / relative
            staged_file.parent.mkdir(parents=True, exist_ok=True)
            staged_file.write_bytes(expected)
            try:
                _git_apply(staging, patch)
            except ValueError as error:
                candidate = _diff_with_old_eof_marker(diff, expected)
                if candidate is not None:
                    try:
                        _git_apply(staging, candidate, "--check")
                    except ValueError:
                        pass
                    else:
                        raise ValueError(
                            "The original file's last line has no trailing newline. "
                            f"Add `{_NO_NEWLINE_MARKER}` immediately after its old-side "
                            "line in the diff and resubmit."
                        ) from error
                raise
            updated = staged_file.read_bytes()

        if on_preview is not None:
            approval = on_preview(path, diff)
            if approval is not True:
                return approval

        self._replace_if_current(path, target, expected, updated)
        return True

    def replace_file(
        self, path: str, content: str, file_versions: Mapping[Path, bytes],
        *, on_preview: Callable[[str, str], bool | None],
    ) -> bool:
        """Preview the complete replacement of a file already read by the model.
        Recheck the original bytes before installing the approved replacement.
        """
        target = self.resolve_path(path)
        expected = file_versions.get(target)
        if expected is None:
            raise ValueError(f"Read {path} before replacing it")
        if not target.is_file() or target.read_bytes() != expected:
            raise ValueError(f"File changed since it was read ({path})")
        updated = content.encode("utf-8")
        if on_preview(path, content) is not True:
            return False
        self._replace_if_current(path, target, expected, updated)
        return True

    def _replace_if_current(self, path: str, target: Path, expected: bytes, updated: bytes) -> None:
        """Stage replacement bytes and install them only over the expected version.
        Preserve the file mode and record the successful write for undo.
        """
        with TemporaryDirectory(dir=target.parent) as directory:
            replacement = Path(directory) / target.name
            replacement.write_bytes(updated)
            replacement.chmod(stat.S_IMODE(target.stat().st_mode))
            if self.resolve_path(path) != target or target.read_bytes() != expected:
                raise ValueError(f"File changed since it was read ({path})")
            replacement.replace(target)
        if self._on_change is not None:
            self._on_change(target.relative_to(self._root), expected, updated)

    def run_tests(self, path: str | Path) -> subprocess.CompletedProcess[str]:
        """Run unittest on an existing Python file with the workspace as cwd.
        Treat zero tests as failure. The file runs with the caller's permissions.
        """
        test_file = self.resolve_path(path)
        if test_file.suffix != ".py" or not test_file.is_file():
            raise ValueError("Test path must point to an existing Python file")

        relative_path = test_file.relative_to(self._root).as_posix()
        environment = os.environ.copy()
        environment.pop("OPENROUTER_API_KEY", None)
        environment.pop("RESPAN_API_KEY", None)
        return subprocess.run(
            [sys.executable, "-B", "-c", _UNITTEST_RUNNER, f"./{relative_path}"],
            cwd=self._root,
            env=environment,
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
        )

    def resolve_path(self, path: str | Path) -> Path:
        """Resolve a path against the current workspace.
        Reject paths whose resolved destination leaves the workspace.
        """
        target = (self._root / path).resolve()
        if not target.is_relative_to(self._root):
            raise ValueError(f"Path is outside the workspace ({path})")
        return target
