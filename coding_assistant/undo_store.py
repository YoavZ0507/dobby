"""Save and restore the last set of edits applied to a workspace."""

import base64
import json
import os
import stat
from collections.abc import Iterator, Mapping
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from fcntl import LOCK_EX, LOCK_NB, flock
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from .workspace import Workspace


@dataclass(frozen=True)
class UndoFile:
    """Store the original contents and the fingerprint of the applied edit."""

    path: Path
    before: bytes | None
    after_digest: str


class UndoStore:
    def __init__(self, root: Path) -> None:
        """Locate the last run's record by the canonical workspace path.
        Keep the record outside the editable workspace.
        """
        state_home = os.environ.get("XDG_STATE_HOME")
        base = Path(state_home) if state_home and Path(state_home).is_absolute() else Path.home() / ".local/state"
        self._directory = (base / "dobby/undo").resolve()
        self._root = root.resolve()
        if self._directory.is_relative_to(self._root):
            raise ValueError("Dobby's undo storage must be outside the workspace")
        key = sha256(os.fsencode(self._root)).hexdigest()
        self._record = self._directory / f"{key}.json"
        self._lock = self._directory / f"{key}.lock"

    @contextmanager
    def locked(self) -> Iterator[None]:
        """Serialize Dobby edit and undo commands for this workspace.
        Fail promptly when another process owns the lock.
        """
        self._directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        info = self._directory.stat()
        if info.st_uid != os.getuid() or stat.S_IMODE(info.st_mode) & 0o077:
            raise PermissionError(f"Undo storage requires private permissions: {self._directory}")
        fd = os.open(self._lock, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
        try:
            try:
                flock(fd, LOCK_EX | LOCK_NB)
            except BlockingIOError as error:
                raise RuntimeError("Another Dobby edit or undo is running in this workspace") from error
            yield
        finally:
            os.close(fd)

    def save(self, changes: Mapping[Path, tuple[bytes | None, bytes]]) -> None:
        """Atomically replace the workspace's latest undo record.
        Keep the previous record when this run made no net changes.
        """
        if not changes:
            return
        payload = {
            "workspace": str(self._root),
            "files": [
                {
                    "path": path.as_posix(),
                    "before": base64.b64encode(before).decode("ascii") if before is not None else None,
                    "after_digest": sha256(after).hexdigest(),
                }
                for path, (before, after) in changes.items()
            ],
        }
        with TemporaryDirectory(dir=self._directory) as directory:
            staged = Path(directory) / "record.json"
            fd = os.open(staged, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as output:
                json.dump(payload, output)
                output.flush()
                os.fsync(output.fileno())
            staged.replace(self._record)

    def load(self) -> tuple[UndoFile, ...]:
        """Load and validate the last undo record for this workspace.
        Reject malformed entries and ambiguous or escaping paths.
        """
        try:
            fd = os.open(self._record, os.O_RDONLY | os.O_NOFOLLOW)
            with os.fdopen(fd, encoding="utf-8") as source:
                payload = json.load(source)
        except FileNotFoundError:
            return ()
        except ValueError as error:
            raise ValueError("The Dobby undo record is invalid") from error
        if not isinstance(payload, dict) or payload.get("workspace") != str(self._root):
            raise ValueError("The undo record does not match this workspace")
        files = payload.get("files")
        if not isinstance(files, list) or not files:
            raise ValueError("The Dobby undo record contains no file entries")
        entries = {}
        try:
            for item in files:
                path = Path(item["path"])
                before = item["before"]
                digest = item["after_digest"]
                if path.is_absolute() or not path.parts or ".." in path.parts or path in entries:
                    raise ValueError("Invalid undo path")
                if len(digest) != 64 or any(character not in "0123456789abcdef" for character in digest):
                    raise ValueError("Invalid undo digest")
                version = base64.b64decode(before, validate=True) if before is not None else None
                entries[path] = UndoFile(path, version, digest)
        except (TypeError, KeyError, ValueError) as error:
            raise ValueError("The Dobby undo record contains an invalid file entry") from error
        return tuple(entries.values())

    def restore(self, workspace: Workspace, entries: tuple[UndoFile, ...]) -> None:
        """Stage every restore and recheck files before applying the undo.
        Roll back completed steps if a later step fails, retaining the record.
        """
        with ExitStack() as stack:
            pending = []
            for entry in entries:
                target, current, mode = checked_file(workspace, entry)
                directory = Path(stack.enter_context(TemporaryDirectory(prefix=".dobby-undo-", dir=target.parent)))
                backup = directory / "after"
                backup.write_bytes(current)
                backup.chmod(mode)
                replacement = directory / "before"
                if entry.before is not None:
                    replacement.write_bytes(entry.before)
                    replacement.chmod(mode)
                pending.append((entry, target, mode, backup, replacement))
            for entry in entries:
                checked_file(workspace, entry)
            applied = []
            try:
                for entry, target, mode, backup, replacement in pending:
                    _, _, current_mode = checked_file(workspace, entry)
                    if current_mode != mode:
                        raise ValueError(f"Permissions changed while preparing undo: {entry.path}")
                    if entry.before is None:
                        target.unlink()
                    else:
                        replacement.replace(target)
                    applied.append((entry, target, backup))
                self._record.unlink()
            except BaseException:
                failures = []
                for entry, target, backup in reversed(applied):
                    try:
                        if _target(workspace, entry.path) != target:
                            raise ValueError("Undo path changed")
                        if (entry.before is None and target.exists()) or (
                            entry.before is not None and target.read_bytes() != entry.before
                        ):
                            raise ValueError("File changed during undo")
                        backup.replace(target)
                    except (OSError, ValueError) as error:
                        failures.append(f"{entry.path}: {error}")
                if failures:
                    raise RuntimeError(f"Undo failed and rollback was incomplete: {', '.join(failures)}") from None
                raise


def _target(workspace: Workspace, path: Path) -> Path:
    """Resolve a recorded path without following a newly introduced alias.
    Require the original canonical workspace path to remain valid.
    """
    target = workspace.resolve_path(path)
    if target != workspace.root / path:
        raise ValueError(f"File path changed since Dobby edited it: {path}")
    return target


def checked_file(workspace: Workspace, entry: UndoFile) -> tuple[Path, bytes, int]:
    """Read a regular file and compare it with the version Dobby left behind.
    Return its contents and mode for staging and possible rollback.
    """
    target = _target(workspace, entry.path)
    try:
        fd = os.open(target, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(fd, "rb") as source:
            info = os.fstat(source.fileno())
            if not stat.S_ISREG(info.st_mode):
                raise ValueError(f"Expected a regular file: {entry.path}")
            current = source.read()
    except FileNotFoundError as error:
        raise ValueError(f"File is missing since Dobby edited it: {entry.path}") from error
    if sha256(current).hexdigest() != entry.after_digest:
        raise ValueError(f"File changed since Dobby edited it: {entry.path}")
    return target, current, stat.S_IMODE(info.st_mode)
