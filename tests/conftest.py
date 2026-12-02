"""Keep persistent CLI state out of the developer's home during tests."""

from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def isolate_dobby_state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Use a disposable state directory for every test.
    Keep normal CLI persistence enabled without retaining fixture file contents.
    """
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
