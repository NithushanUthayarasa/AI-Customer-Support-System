"""Shared pytest fixtures ensuring test isolation from runtime SQLite storage."""

from __future__ import annotations

from pathlib import Path

import pytest

import src.api.main as api_main
import src.api.services.history_store as history_store_mod


@pytest.fixture(autouse=True)
def _isolate_default_history_db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Prevent any test calling create_app() without history_db_path from writing to data/runtime/."""
    isolated_db = tmp_path / "isolated_ticket_history.db"
    monkeypatch.setattr(history_store_mod, "DEFAULT_HISTORY_DB_PATH", isolated_db)
    monkeypatch.setattr(api_main, "DEFAULT_HISTORY_DB_PATH", isolated_db)
