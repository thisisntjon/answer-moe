"""Overnight sleep-time consolidation worker: TTL audit, GitHub watchlist sweep, contradiction scan, zero-NAD pruner (M6)."""

from __future__ import annotations

import json
import re
import sqlite3
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Optional

import httpx

from answer_moe.airlock.inventory_db import _statements_conflict_on_same_topic
from answer_moe.airlock.wiki_compiler import DEFAULT_WIKI_DIR, compile_wiki
from answer_moe.config import get_sleep_reports_dir
from answer_moe.federation.inventory_store import DEFAULT_LIVING_DB, init_living_db

DEFAULT_SLEEP_REPORTS_DIR = get_sleep_reports_dir()
_GH_REPO_RE = re.compile(r"https?://github\.com/([A-Za-z0-9_.-]+)/([A-Za-z0-9_.-]+)")


@dataclass
class SleepConsolidationReport:
    ran_at: str
    db_path: str
    stale_people: list[dict[str, Any]] = field(default_factory=list)
    stale_records: list[dict[str, Any]] = field(default_factory=list)
    watchlist_updates: list[dict[str, Any]] = field(default_factory=list)
    contradiction_pairs: list[dict[str, Any]] = field(default_factory=list)
    zero_nad_candidates: list[str] = field(default_factory=list)
    evicted_ids: list[str] = field(default_factory=list)
    wiki_counts: dict[str, int] = field(default_factory=dict)
    report_path: Optional[str] = None


def _ensure_telemetry_table(db_path: Path) -> None:
    init_living_db(db_path)
    con = sqlite3.connect(db_path)
    try:
        con.execute(
            """
            CREATE TABLE IF NOT EXISTS retrieval_telemetry (
                record_id TEXT PRIMARY KEY,
                retrieval_count INTEGER NOT NULL DEFAULT 0,
                positive_nad_count INTEGER NOT NULL DEFAULT 0,
                last_retrieved_at TEXT
            );
            """
        )
        con.commit()
    finally:
        con.close()


def record_retrieval_outcome(
    record_ids: list[str],
    *,
    positive_nad: bool,
    db_path: Path = DEFAULT_LIVING_DB,
) -> None:
    """Record retrieval utility so zero-NAD eviction candidates can be audited objectively (TABU-MOE-08)."""
    if not record_ids:
        return
    _ensure_telemetry_table(db_path)
    now_iso = datetime.now(timezone.utc).isoformat()
    delta_pos = 1 if positive_nad else 0
    con = sqlite3.connect(db_path)
    try:
        for rid in record_ids:
            con.execute(
                """
                INSERT INTO retrieval_telemetry (record_id, retrieval_count, positive_nad_count, last_retrieved_at)
                VALUES (?, 1, ?, ?)
                ON CONFLICT(record_id) DO UPDATE SET
                    retrieval_count = retrieval_count + 1,
                    positive_nad_count = positive_nad_count + excluded.positive_nad_count,
                    last_retrieved_at = excluded.last_retrieved_at
                """,
                (rid, delta_pos, now_iso),
            )
        con.commit()
    finally:
        con.close()


def _check_github_repo_activity(url: str, *, timeout: float = 8.0) -> Optional[dict[str, Any]]:
    m = _GH_REPO_RE.search(url)
    if not m:
        return None
    owner, repo = m.group(1), m.group(2).removesuffix(".git")
    api_url = f"https://api.github.com/repos/{owner}/{repo}"
    try:
        r = httpx.get(
            api_url,
            headers={"Accept": "application/vnd.github+json", "User-Agent": "answer-moe-sleep-worker/0.1"},
            timeout=timeout,
        )
        if r.status_code != 200:
            return {"repo": f"{owner}/{repo}", "status_code": r.status_code, "error": "api_unavailable"}
        d = r.json()
        return {
            "repo": f"{owner}/{repo}",
            "stars": int(d.get("stargazers_count") or 0),
            "pushed_at": str(d.get("pushed_at") or ""),
            "archived": bool(d.get("archived")),
            "license": str((d.get("license") or {}).get("spdx_id") or "UNKNOWN"),
            "open_issues": int(d.get("open_issues_count") or 0),
        }
    except Exception as exc:
        return {"repo": f"{owner}/{repo}", "error": str(exc)[:120]}


def run_sleep_consolidation(
    *,
    db_path: Path = DEFAULT_LIVING_DB,
    wiki_dir: Path = DEFAULT_WIKI_DIR,
    report_dir: Optional[Path] = DEFAULT_SLEEP_REPORTS_DIR,
    as_of_date: Optional[date] = None,
    live_watchlist_check: bool = False,
    prune_zero_nad_days: int = 30,
    apply_evictions: bool = False,
    rebuild_wiki: bool = True,
) -> SleepConsolidationReport:
    """Run idle-time consolidation: TTL audit, watchlist diff, contradiction sweep, zero-NAD pruner, wiki compile."""
    _ensure_telemetry_table(db_path)
    today = as_of_date or date.today()
    now_iso = datetime.now(timezone.utc).isoformat()
    report = SleepConsolidationReport(ran_at=now_iso, db_path=db_path.name)

    con = sqlite3.connect(db_path)
    con.row_factory = sqlite3.Row
    try:
        # 1. TTL staleness check on tracked people/labs
        people = [
            dict(r)
            for r in con.execute(
                "SELECT * FROM people_profiles WHERE invalid_at IS NULL AND expired_at IS NULL ORDER BY entity_id"
            ).fetchall()
        ]
        for p in people:
            v_date = date.fromisoformat(str(p["valid_at"])[:10])
            age = (today - v_date).days
            if age > int(p["ttl_days"]):
                report.stale_people.append(
                    {
                        "entity_id": p["entity_id"],
                        "name": p["name"],
                        "valid_at": p["valid_at"],
                        "age_days": age,
                        "ttl_days": int(p["ttl_days"]),
                    }
                )
            if live_watchlist_check:
                urls: list[str] = json.loads(p["watch_urls_json"] or "[]")
                for u in urls:
                    if "github.com/" in u:
                        gh = _check_github_repo_activity(u)
                        if gh:
                            gh["entity_id"] = p["entity_id"]
                            gh["name"] = p["name"]
                            gh["inventory_valid_at"] = p["valid_at"]
                            report.watchlist_updates.append(gh)
                        break  # Max 1 primary GitHub repo call per profile to keep rate limits clean

        # 2. TTL staleness + zero-NAD utility check on active verified_records
        active_records = [
            dict(r)
            for r in con.execute(
                """
                SELECT v.*, COALESCE(t.retrieval_count, 0) AS retrieval_count,
                       COALESCE(t.positive_nad_count, 0) AS positive_nad_count
                FROM verified_records v
                LEFT JOIN retrieval_telemetry t ON t.record_id = v.record_id
                WHERE v.invalid_at IS NULL AND v.expired_at IS NULL
                ORDER BY v.valid_at DESC
                """
            ).fetchall()
        ]
        for rec in active_records:
            v_date = date.fromisoformat(str(rec["valid_at"])[:10])
            age = (today - v_date).days
            if age > int(rec["ttl_days"]):
                report.stale_records.append(
                    {
                        "record_id": rec["record_id"],
                        "valid_at": rec["valid_at"],
                        "age_days": age,
                        "ttl_days": int(rec["ttl_days"]),
                    }
                )
            # Zero-NAD eviction candidate rule (TABU-MOE-08): old & never retrieved, or repeatedly retrieved with 0 lift
            rc = int(rec["retrieval_count"])
            pnc = int(rec["positive_nad_count"])
            if (age >= prune_zero_nad_days and rc == 0) or (rc >= 3 and pnc == 0):
                report.zero_nad_candidates.append(str(rec["record_id"]))

        # 3. Cross-record active contradiction sweep
        for i in range(len(active_records)):
            for j in range(i + 1, len(active_records)):
                a, b = active_records[i], active_records[j]
                if a["record_type"] != b["record_type"]:
                    continue
                same_topic = bool(a.get("topic_key") and a.get("topic_key") == b.get("topic_key"))
                if _statements_conflict_on_same_topic(
                    str(a["statement"]),
                    str(b["statement"]),
                    explicit_same_topic=same_topic,
                    record_type=str(a["record_type"]),
                    old_source_uri=str(a.get("source_uri") or ""),
                    new_source_uri=str(b.get("source_uri") or ""),
                ):
                    report.contradiction_pairs.append(
                        {
                            "record_a": a["record_id"],
                            "record_b": b["record_id"],
                            "statement_a": a["statement"],
                            "statement_b": b["statement"],
                        }
                    )

        # 4. Optional zero-NAD eviction (soft-expire via expired_at, preserving full audit history)
        if apply_evictions and report.zero_nad_candidates:
            con.execute("BEGIN IMMEDIATE;")
            for rid in report.zero_nad_candidates:
                con.execute(
                    "UPDATE verified_records SET expired_at = ?, epistemic_state = 'SUPERSEDED' WHERE record_id = ?",
                    (now_iso, rid),
                )
                report.evicted_ids.append(rid)
            con.execute("DELETE FROM records_fts;")
            con.execute(
                """
                INSERT INTO records_fts (record_id, record_type, statement, scope, falsifier, verbatim_quote)
                SELECT record_id, record_type, statement, scope, falsifier, verbatim_quote
                FROM verified_records
                WHERE invalid_at IS NULL AND expired_at IS NULL;
                """
            )
            con.commit()
    finally:
        con.close()

    if rebuild_wiki:
        report.wiki_counts = compile_wiki(db_path=db_path, wiki_dir=wiki_dir)

    if report_dir is not None:
        report_dir.mkdir(parents=True, exist_ok=True)
        fname = f"sleep_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}.json"
        out_path = report_dir / fname
        out_path.write_text(json.dumps(asdict(report), indent=2), encoding="utf-8")
        report.report_path = str(out_path)

    return report
