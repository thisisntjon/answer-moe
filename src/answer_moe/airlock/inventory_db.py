"""Single-writer bi-temporal SQLite engine with automatic conflict supersession (M5, TABU-MOE-01/08)."""

from __future__ import annotations

import json
import re
import sqlite3
import threading
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Optional

from answer_moe.contracts import VerifiedRecord
from answer_moe.federation.adapters import query_terms
from answer_moe.federation.inventory_store import DEFAULT_LIVING_DB, init_living_db

_WRITE_LOCK = threading.Lock()
_NUM_RE = re.compile(r"\b\d+(?:\.\d+)?%?\b")
_SUBJECT_ENTITY_RE = re.compile(r"\b(?:[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+|[A-Z][a-zA-Z0-9_-]{2,}|[A-Z]{2,}[0-9-]*)\b")
_BOILERPLATE_TOKENS = frozenset(
    {
        "active", "github", "builder", "org", "maintaining", "stars", "star", "last", "push",
        "pushed", "license", "mit", "apache", "bsd", "gpl", "mpl", "noassertion", "unknown",
        "python", "rust", "java", "javascript", "typescript", "jupyter", "notebook", "php",
        "release", "version", "paper", "preprint", "arxiv", "repo", "repository", "library",
        "tool", "framework", "system", "model", "source", "code", "open", "wrapper", "official",
    }
)


def _normalize_uri(uri: Optional[str]) -> str:
    if not uri:
        return ""
    return uri.strip().lower().rstrip("/")


def _extract_topic_tokens(text: str) -> set[str]:
    return {
        t
        for t in query_terms(text)
        if not t.isdigit() and len(t) >= 3 and t not in _BOILERPLATE_TOKENS
    }


def _extract_subject_entities(text: str) -> set[str]:
    """Extract the leading grammatical subject entity phrase (before the first lowercase verb).

    Prevents shared domain acronyms later in a sentence (e.g., 'PDF', 'GPU', 'LLM') from causing
    two distinct subjects ('Docling' vs 'Marker') to falsely supersede each other.
    """
    tokens = text.split()
    ents: set[str] = set()
    for idx, raw in enumerate(tokens[:6]):
        clean = raw.strip(".,:;()[]\"'")
        if not clean:
            continue
        low = clean.lower()
        # Stop once we hit a lowercase predicate/verb after reading at least one subject token
        if idx > 0 and clean[0].islower() and "/" not in clean:
            if low in ("of", "for", "and", "the"):
                continue
            break
        if _SUBJECT_ENTITY_RE.fullmatch(clean) and len(low) >= 3 and low not in _BOILERPLATE_TOKENS:
            ents.add(low)
    return ents


def _statements_conflict_on_same_topic(
    old_stmt: str,
    new_stmt: str,
    *,
    explicit_same_topic: bool = False,
    record_type: str = "CLAIM",
    old_source_uri: Optional[str] = None,
    new_source_uri: Optional[str] = None,
) -> bool:
    """Detect when a newer record updates or contradicts an active record on the SAME entity/topic.

    Requires explicit topic_key OR verified subject-entity / canonical URI match so distinct
    same-domain repos, people, or papers sharing template boilerplate never over-supersede.
    """
    if old_stmt.strip().lower() == new_stmt.strip().lower():
        return False
    if explicit_same_topic:
        return True

    old_uri = _normalize_uri(old_source_uri)
    new_uri = _normalize_uri(new_source_uri)
    same_uri = bool(old_uri and new_uri and old_uri == new_uri)

    # Distinct canonical repos or person profiles MUST NOT supersede each other without explicit topic_key
    if record_type in ("REPO_CARD", "PERSON_PROFILE"):
        if old_uri and new_uri and not same_uri:
            return False
        if same_uri:
            return True

    old_ents = _extract_subject_entities(old_stmt)
    new_ents = _extract_subject_entities(new_stmt)
    shared_subject = bool(old_ents and new_ents and (old_ents & new_ents))

    # Require either identical canonical source_uri OR shared named subject entity
    if not same_uri and not shared_subject:
        return False

    old_toks = _extract_topic_tokens(old_stmt)
    new_toks = _extract_topic_tokens(new_stmt)
    if not old_toks or not new_toks:
        return False
    overlap = len(old_toks & new_toks) / max(1, min(len(old_toks), len(new_toks)))
    if overlap < 0.55:
        return False

    # Check differing quantitative figures or explicit negation/supersession cues
    old_nums = set(_NUM_RE.findall(old_stmt))
    new_nums = set(_NUM_RE.findall(new_stmt))
    if old_nums and new_nums and old_nums != new_nums:
        return True
    neg_cues = ("deprecated", "archived", "retracted", "replaced", "superseded", "no longer", "failed", "worse", "not ", "never ")
    old_neg = any(c in old_stmt.lower() for c in neg_cues)
    new_neg = any(c in new_stmt.lower() for c in neg_cues)
    return overlap >= 0.72 or (old_neg != new_neg)


class BiTemporalInventoryWriter:
    """Strictly single-threaded bi-temporal writer enforcing Graphiti 4-timestamp supersession."""

    def __init__(self, db_path: Path = DEFAULT_LIVING_DB) -> None:
        self.db_path = db_path
        init_living_db(db_path)
        self._ensure_topic_column()

    def _ensure_topic_column(self) -> None:
        con = sqlite3.connect(self.db_path)
        try:
            cols = {r[1] for r in con.execute("PRAGMA table_info(verified_records)")}
            if "topic_key" not in cols:
                con.execute("ALTER TABLE verified_records ADD COLUMN topic_key TEXT;")
                con.commit()
        finally:
            con.close()

    def admit_record(
        self,
        record: VerifiedRecord,
        *,
        topic_key: Optional[str] = None,
    ) -> dict[str, Any]:
        """Atomically admit an entailed VerifiedRecord, superseding conflicting older active records."""
        if record.entailment_verdict != "ENTAILED":
            raise ValueError(f"TABU-MOE-05: refusing to admit non-entailed record ({record.entailment_verdict})")

        now_iso = datetime.now(timezone.utc).isoformat()
        norm_topic = topic_key.strip().lower() if topic_key else None
        superseded_ids: list[str] = []

        with _WRITE_LOCK:
            con = sqlite3.connect(self.db_path)
            con.row_factory = sqlite3.Row
            try:
                con.execute("PRAGMA foreign_keys = ON;")
                con.execute("BEGIN IMMEDIATE;")

                # 1. Identify conflicting active rows BEFORE mutating (insert new record first for FK safety)
                active_rows = con.execute(
                    """
                    SELECT record_id, statement, valid_at, topic_key, source_uri
                    FROM verified_records
                    WHERE record_type = ? AND invalid_at IS NULL AND expired_at IS NULL AND record_id != ?
                    """,
                    (record.record_type, record.record_id),
                ).fetchall()

                for row in active_rows:
                    old_valid = date.fromisoformat(str(row["valid_at"])[:10])
                    if record.valid_at < old_valid:
                        continue
                    same_topic = bool(norm_topic and row["topic_key"] and str(row["topic_key"]).lower() == norm_topic)
                    if _statements_conflict_on_same_topic(
                        str(row["statement"]),
                        record.statement,
                        explicit_same_topic=same_topic,
                        record_type=record.record_type,
                        old_source_uri=str(row["source_uri"]),
                        new_source_uri=record.provenance.source_uri,
                    ):
                        superseded_ids.append(str(row["record_id"]))

                # 2. Upsert canonical VerifiedRecord FIRST (ON CONFLICT DO UPDATE preserves FK children)
                con.execute(
                    """
                    INSERT INTO verified_records (
                        record_id, record_type, memory_network, claim_truth, epistemic_state,
                        statement, scope, falsifier, caveats_json, entailment_verdict,
                        entailment_verifier, source_uri, source_sha256, verbatim_quote,
                        valid_at, invalid_at, created_at, expired_at, superseded_by, ttl_days, topic_key
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(record_id) DO UPDATE SET
                        record_type = excluded.record_type,
                        memory_network = excluded.memory_network,
                        claim_truth = excluded.claim_truth,
                        epistemic_state = excluded.epistemic_state,
                        statement = excluded.statement,
                        scope = excluded.scope,
                        falsifier = excluded.falsifier,
                        caveats_json = excluded.caveats_json,
                        entailment_verdict = excluded.entailment_verdict,
                        entailment_verifier = excluded.entailment_verifier,
                        source_uri = excluded.source_uri,
                        source_sha256 = excluded.source_sha256,
                        verbatim_quote = excluded.verbatim_quote,
                        valid_at = excluded.valid_at,
                        invalid_at = excluded.invalid_at,
                        created_at = excluded.created_at,
                        expired_at = excluded.expired_at,
                        superseded_by = excluded.superseded_by,
                        ttl_days = excluded.ttl_days,
                        topic_key = excluded.topic_key
                    """,
                    (
                        record.record_id,
                        record.record_type,
                        record.memory_network,
                        record.claim_truth,
                        record.epistemic_state,
                        record.statement,
                        record.scope,
                        record.falsifier,
                        json.dumps(record.caveats),
                        record.entailment_verdict,
                        record.entailment_verifier,
                        record.provenance.source_uri,
                        record.provenance.source_sha256,
                        record.provenance.verbatim_quote,
                        record.valid_at.isoformat(),
                        record.invalid_at.isoformat() if record.invalid_at else None,
                        record.created_at.isoformat(),
                        record.expired_at.isoformat() if record.expired_at else None,
                        record.superseded_by,
                        record.ttl_days,
                        norm_topic,
                    ),
                )

                # 3. Supersede conflicting older rows AFTER new row exists (satisfies FK superseded_by -> record_id)
                for old_id in superseded_ids:
                    con.execute(
                        """
                        UPDATE verified_records
                        SET epistemic_state = 'SUPERSEDED',
                            invalid_at = ?,
                            expired_at = ?,
                            superseded_by = ?
                        WHERE record_id = ?
                        """,
                        (record.valid_at.isoformat(), now_iso, record.record_id, old_id),
                    )
                    con.execute(
                        """
                        INSERT OR IGNORE INTO relations (
                            source_id, target_id, relation_type, valid_at, created_at, metadata_json
                        ) VALUES (?, ?, 'supersedes', ?, ?, ?)
                        """,
                        (record.record_id, old_id, record.valid_at.isoformat(), now_iso, "{}"),
                    )

                # 4. Incremental O(1) active-only FTS5 sync (remove superseded/updated IDs, index new active row)
                for stale_id in (*superseded_ids, record.record_id):
                    con.execute("DELETE FROM records_fts WHERE record_id = ?;", (stale_id,))
                if record.invalid_at is None and record.expired_at is None:
                    con.execute(
                        """
                        INSERT INTO records_fts (record_id, record_type, statement, scope, falsifier, verbatim_quote)
                        VALUES (?, ?, ?, ?, ?, ?);
                        """,
                        (
                            record.record_id,
                            record.record_type,
                            record.statement,
                            record.scope,
                            record.falsifier,
                            record.provenance.verbatim_quote,
                        ),
                    )
                con.commit()
            except Exception:
                con.rollback()
                raise
            finally:
                con.close()

        return {"admitted_id": record.record_id, "superseded_ids": superseded_ids}

    def query_active(self, topic_key: Optional[str] = None) -> list[dict[str, Any]]:
        con = sqlite3.connect(f"file:{self.db_path.as_posix()}?mode=ro", uri=True)
        con.row_factory = sqlite3.Row
        try:
            if topic_key:
                rows = con.execute(
                    "SELECT * FROM verified_records WHERE invalid_at IS NULL AND expired_at IS NULL AND topic_key = ? ORDER BY valid_at DESC",
                    (topic_key.strip().lower(),),
                ).fetchall()
            else:
                rows = con.execute(
                    "SELECT * FROM verified_records WHERE invalid_at IS NULL AND expired_at IS NULL ORDER BY valid_at DESC"
                ).fetchall()
            return [dict(r) for r in rows]
        finally:
            con.close()

    def query_as_of(self, as_of: date, topic_key: Optional[str] = None) -> list[dict[str, Any]]:
        """Bi-temporal point-in-time query: what was valid in the real world on `as_of`?"""
        iso = as_of.isoformat()
        con = sqlite3.connect(f"file:{self.db_path.as_posix()}?mode=ro", uri=True)
        con.row_factory = sqlite3.Row
        try:
            sql = (
                "SELECT * FROM verified_records "
                "WHERE valid_at <= ? AND (invalid_at IS NULL OR invalid_at > ?)"
            )
            params: list[Any] = [iso, iso]
            if topic_key:
                sql += " AND topic_key = ?"
                params.append(topic_key.strip().lower())
            sql += " ORDER BY valid_at DESC"
            return [dict(r) for r in con.execute(sql, params).fetchall()]
        finally:
            con.close()
