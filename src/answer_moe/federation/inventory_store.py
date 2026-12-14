"""Bi-temporal SQLite overlay store for data/living_inventory.db (M1/M5)."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from answer_moe.config import get_living_db, get_starter_json
from answer_moe.contracts import CANONICAL_TABU_MOE_RULES, PersonProfile

DEFAULT_LIVING_DB = get_living_db()
DEFAULT_STARTER_JSON = get_starter_json()

_SCHEMA_SQL = """
PRAGMA journal_mode = WAL;
PRAGMA busy_timeout = 15000;
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS people_profiles (
    entity_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    pillar TEXT NOT NULL,
    watch_urls_json TEXT NOT NULL,
    license TEXT NOT NULL,
    borrow_pattern TEXT NOT NULL,
    hardware_fit TEXT NOT NULL,
    target_modules_json TEXT NOT NULL,
    claim_truth TEXT NOT NULL DEFAULT 'not_assessed',
    epistemic_modality TEXT NOT NULL DEFAULT 'reported',
    valid_at TEXT NOT NULL,
    invalid_at TEXT,
    created_at TEXT NOT NULL,
    expired_at TEXT,
    ttl_days INTEGER NOT NULL
);

CREATE VIRTUAL TABLE IF NOT EXISTS people_fts USING fts5(
    entity_id UNINDEXED,
    name,
    pillar,
    borrow_pattern,
    hardware_fit,
    watch_urls,
    tokenize='porter unicode61'
);

CREATE TABLE IF NOT EXISTS verified_records (
    record_id TEXT PRIMARY KEY,
    record_type TEXT NOT NULL,
    memory_network TEXT NOT NULL,
    claim_truth TEXT NOT NULL DEFAULT 'not_assessed',
    epistemic_state TEXT NOT NULL,
    statement TEXT NOT NULL,
    scope TEXT NOT NULL,
    falsifier TEXT NOT NULL,
    caveats_json TEXT NOT NULL,
    entailment_verdict TEXT NOT NULL,
    entailment_verifier TEXT NOT NULL,
    source_uri TEXT NOT NULL,
    source_sha256 TEXT NOT NULL,
    verbatim_quote TEXT NOT NULL,
    valid_at TEXT NOT NULL,
    invalid_at TEXT,
    created_at TEXT NOT NULL,
    expired_at TEXT,
    superseded_by TEXT,
    ttl_days INTEGER NOT NULL,
    topic_key TEXT
);

CREATE VIRTUAL TABLE IF NOT EXISTS records_fts USING fts5(
    record_id UNINDEXED,
    record_type,
    statement,
    scope,
    falsifier,
    verbatim_quote,
    tokenize='porter unicode61'
);

CREATE TABLE IF NOT EXISTS tabu_rules (
    tabu_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    source_silo TEXT NOT NULL,
    severity TEXT NOT NULL,
    empirical_source TEXT NOT NULL,
    forbidden_pattern TEXT NOT NULL,
    forbidden_regex TEXT,
    mandatory_guardrail TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE VIRTUAL TABLE IF NOT EXISTS tabu_fts USING fts5(
    tabu_id UNINDEXED,
    name,
    forbidden_pattern,
    mandatory_guardrail,
    empirical_source,
    tokenize='porter unicode61'
);

CREATE TABLE IF NOT EXISTS relations (
    source_id TEXT NOT NULL,
    target_id TEXT NOT NULL,
    relation_type TEXT NOT NULL,
    valid_at TEXT NOT NULL,
    invalid_at TEXT,
    created_at TEXT NOT NULL,
    expired_at TEXT,
    metadata_json TEXT NOT NULL DEFAULT '{}',
    PRIMARY KEY (source_id, target_id, relation_type, valid_at)
);

CREATE TABLE IF NOT EXISTS retrieval_telemetry (
    record_id TEXT PRIMARY KEY,
    retrieval_count INTEGER NOT NULL DEFAULT 0,
    positive_nad_count INTEGER NOT NULL DEFAULT 0,
    last_retrieved_at TEXT
);
"""


def init_living_db(db_path: Path = DEFAULT_LIVING_DB) -> Path:
    """Create bi-temporal SQLite overlay tables and FTS5 indexes if missing."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(db_path)
    try:
        con.executescript(_SCHEMA_SQL)
        con.commit()
    finally:
        con.close()
    return db_path


def seed_from_starter_json(
    db_path: Path = DEFAULT_LIVING_DB,
    starter_json_path: Path = DEFAULT_STARTER_JSON,
) -> dict[str, int]:
    """Idempotently seed living_inventory.db with validated starter profiles and TABU-MOE rules."""
    init_living_db(db_path)
    raw: dict[str, Any] = json.loads(starter_json_path.read_text(encoding="utf-8"))
    now_iso = datetime.now(timezone.utc).isoformat()
    con = sqlite3.connect(db_path)
    try:
        con.execute("PRAGMA foreign_keys = ON;")
        people_count = 0
        for item in raw.get("researcher_and_lab_profiles", []):
            prof = PersonProfile(
                entity_id=item["entity_id"],
                name=item["name"],
                pillar=item["pillar"],
                watch_urls=item["watch_urls"],
                license=item["license"],
                borrow_pattern=item["borrow_pattern"],
                hardware_fit=item.get("hardware_fit") or item["hardware_fit_4070_super"],
                target_modules=item.get("target_modules") or item["target_module"],
                claim_truth="not_assessed",
                epistemic_modality=item.get("epistemic_modality", "reported"),
                valid_at=item["valid_at"],
                invalid_at=item.get("invalid_at"),
                created_at=item["created_at"],
                expired_at=item.get("expired_at"),
                ttl_days=item["ttl_days"],
            )
            con.execute(
                """
                INSERT OR REPLACE INTO people_profiles (
                    entity_id, name, pillar, watch_urls_json, license, borrow_pattern,
                    hardware_fit, target_modules_json, claim_truth, epistemic_modality,
                    valid_at, invalid_at, created_at, expired_at, ttl_days
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    prof.entity_id,
                    prof.name,
                    prof.pillar,
                    json.dumps(prof.watch_urls),
                    prof.license,
                    prof.borrow_pattern,
                    prof.hardware_fit,
                    json.dumps(prof.target_modules),
                    prof.claim_truth,
                    prof.epistemic_modality,
                    prof.valid_at.isoformat(),
                    prof.invalid_at.isoformat() if prof.invalid_at else None,
                    prof.created_at.isoformat(),
                    prof.expired_at.isoformat() if prof.expired_at else None,
                    prof.ttl_days,
                ),
            )
            for mod in prof.target_modules:
                con.execute(
                    """
                    INSERT OR IGNORE INTO relations (
                        source_id, target_id, relation_type, valid_at, created_at, metadata_json
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (prof.entity_id, f"MODULE-{mod}", "informs_module", prof.valid_at.isoformat(), now_iso, "{}"),
                )
            people_count += 1

        tabu_by_id = {r.tabu_id: r for r in CANONICAL_TABU_MOE_RULES}
        tabu_count = 0
        for item in raw.get("tabu_constraints", []):
            canonical = tabu_by_id.get(item["tabu_id"])
            con.execute(
                """
                INSERT OR REPLACE INTO tabu_rules (
                    tabu_id, name, source_silo, severity, empirical_source,
                    forbidden_pattern, forbidden_regex, mandatory_guardrail, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    item["tabu_id"],
                    item["name"],
                    "living_inventory",
                    item["severity"],
                    item["empirical_source"],
                    item["forbidden_pattern"],
                    canonical.forbidden_regex if canonical else None,
                    item["mandatory_guardrail"],
                    now_iso,
                ),
            )
            con.execute(
                """
                INSERT OR IGNORE INTO relations (
                    source_id, target_id, relation_type, valid_at, created_at, metadata_json
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (item["tabu_id"], "MODULE-M0", "governs_module", "2026-12-10", now_iso, "{}"),
            )
            tabu_count += 1

        # Recreate FTS tables cleanly so tokenizer upgrades apply idempotently
        con.executescript(
            """
            DROP TABLE IF EXISTS people_fts;
            DROP TABLE IF EXISTS records_fts;
            DROP TABLE IF EXISTS tabu_fts;
            """
        )
        con.executescript(_SCHEMA_SQL)
        con.execute(
            """
            INSERT INTO people_fts (entity_id, name, pillar, borrow_pattern, hardware_fit, watch_urls)
            SELECT entity_id, name, pillar, borrow_pattern, hardware_fit, watch_urls_json
            FROM people_profiles
            WHERE invalid_at IS NULL AND expired_at IS NULL;
            """
        )
        con.execute(
            """
            INSERT INTO tabu_fts (tabu_id, name, forbidden_pattern, mandatory_guardrail, empirical_source)
            SELECT tabu_id, name, forbidden_pattern, mandatory_guardrail, empirical_source
            FROM tabu_rules;
            """
        )
        con.execute(
            """
            INSERT INTO records_fts (record_id, record_type, statement, scope, falsifier, verbatim_quote)
            SELECT record_id, record_type, statement, scope, falsifier, verbatim_quote
            FROM verified_records
            WHERE invalid_at IS NULL AND expired_at IS NULL;
            """
        )
        con.commit()
        return {"people_profiles": people_count, "tabu_rules": tabu_count}
    finally:
        con.close()
