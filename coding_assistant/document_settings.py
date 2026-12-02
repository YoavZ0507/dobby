"""Load the ordered, local list of document search folders."""

import json
from pathlib import Path


def search_folders(home: Path) -> tuple[Path, ...]:
    """Read per-user search folders in priority order.
    Use the standard study, documents and downloads folders on first launch.
    """
    config = home / ".config" / "dobby" / "search.json"
    try:
        raw = config.read_text(encoding="utf-8")
    except FileNotFoundError:
        return (home / "Desktop" / "runi", home / "Documents", home / "Downloads")
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as error:
        raise ValueError(f"Invalid JSON in {config}: {error.msg}") from error
    folders = data.get("folders") if isinstance(data, dict) else None
    if not isinstance(folders, list) or not folders:
        raise ValueError(f"{config} requires a nonempty 'folders' list")
    paths = []
    for entry in folders:
        if not isinstance(entry, str) or not entry.strip():
            raise ValueError(f"Every folder in {config} must be a nonblank path")
        path = Path(entry).expanduser()
        if not path.is_absolute():
            path = home / path
        paths.append(path)
    return tuple(paths)
