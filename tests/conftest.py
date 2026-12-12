"""Session fixtures for clean-checkout CPU-only test execution."""

from __future__ import annotations

import pytest

from answer_moe.federation.inventory_store import DEFAULT_LIVING_DB, seed_from_starter_json


@pytest.fixture(scope="session", autouse=True)
def _ensure_starter_living_inventory() -> None:
    """Seed the local starter SQLite DB on a fresh clone without committing binary DBs."""
    if not DEFAULT_LIVING_DB.exists():
        seed_from_starter_json(db_path=DEFAULT_LIVING_DB)
