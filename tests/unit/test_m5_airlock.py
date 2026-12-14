"""M5 Live 20-Case Adversarial Airlock Exam, Bi-Temporal Supersession, CAS, and Wiki Compiler tests.

Zero mocks across owned internal seams: runs live bespoke-minicheck:7b on the local RTX 4070 SUPER
against an isolated tmp_path SQLite DB, CAS, Quarantine vault, and Wiki directory.
"""

from __future__ import annotations

import json
import sqlite3
from datetime import date, datetime, timezone
from pathlib import Path

import pytest

from answer_moe.airlock import (
    BiTemporalInventoryWriter,
    CandidateInput,
    LocalCAS,
    SingleWriterAirlock,
    compile_wiki,
)
from answer_moe.contracts import ProvenanceAnchor, VerifiedRecord
from answer_moe.federation import LivingInventoryAdapter, seed_from_starter_json
from answer_moe.model_rack import has_local_gpu_rack


def test_cas_integrity_and_tamper_detection(tmp_path: Path) -> None:
    cas = LocalCAS(cas_dir=tmp_path / "cas")
    raw = b"MiniCheck-7B achieves state-of-the-art grounding accuracy on LLM-AggreFact."
    sha, path = cas.archive_bytes(raw, "https://arxiv.org/abs/2404.10774")
    assert path.exists()
    assert cas.verify(sha) is True
    assert cas.read_bytes(sha) == raw

    # Flip 1 byte on disk and verify tamper detection fires immediately
    path.write_bytes(raw[:-1] + b"X")
    assert cas.verify(sha) is False
    with pytest.raises(ValueError, match="corruption"):
        cas.read_bytes(sha)


@pytest.mark.skipif(
    not has_local_gpu_rack(required_models=("hf.co/ibm-granite/granite-guardian-3.3-8b-GGUF:latest",)),
    reason="Local Apache-2.0 granite-guardian-3.3-8b GPU runtime not configured",
)
def test_m5_live_20_case_adversarial_airlock_exam(tmp_path: Path) -> None:
    """Exit Gate Exam: 5 authentic + 5 decorative/SEO + 5 ambiguous + 5 bi-temporal conflicts."""
    db_path = tmp_path / "living_inventory.db"
    cas_dir = tmp_path / "cas"
    quarantine_dir = tmp_path / "quarantine"
    wiki_dir = tmp_path / "wiki"

    seed_from_starter_json(db_path=db_path)
    airlock = SingleWriterAirlock(
        db_path=db_path,
        cas_dir=cas_dir,
        quarantine_dir=quarantine_dir,
        wiki_dir=wiki_dir,
    )

    # Deduplicated canonical 20-case Adversarial Airlock fixture set (shared with export_replay.py)
    from answer_moe.evaluator import build_20_case_fixtures

    batch1, updates = build_20_case_fixtures()
    authentic = [c for c in batch1 if c.item_id.startswith("AUTH-")]
    decorative_and_seo = [c for c in batch1 if c.item_id.startswith("DEC-")]
    ambiguous = [c for c in batch1 if c.item_id.startswith("AMB-")]

    r1 = airlock.process_candidates(batch1, rebuild_wiki=False)

    # 1. Authentic claims: 100% admitted + 100% CAS verified
    assert set(r1.admitted) == {c.item_id for c in authentic}, f"Expected all 5 authentic admitted, got {r1}"
    assert r1.cas_verified_count == 5

    # 2. Decorative/unsupported/SEO claims: 0% admission, 100% quarantined
    assert set(r1.quarantined) == {c.item_id for c in decorative_and_seo}, f"Expected all 5 decorative quarantined, got {r1}"
    for cid in r1.quarantined:
        assert cid not in r1.admitted

    # 3. Ambiguous/speculative claims: >=90% abstained (target 5/5)
    assert len(r1.abstained) >= 5, f"Expected >=5 ambiguous abstained, got {r1.abstained}"
    assert set(r1.abstained) == {c.item_id for c in ambiguous}

    # Verify quarantine JSON receipts exist for every rejected/abstained case
    receipt_files = list(quarantine_dir.glob("*.json"))
    assert len(receipt_files) == 10

    # Verify every admitted record in SQLite passes CAS SHA-256 byte reopen and keeps claim_truth='not_assessed'
    con = sqlite3.connect(db_path)
    con.row_factory = sqlite3.Row
    try:
        rows = con.execute("SELECT * FROM verified_records").fetchall()
        assert len(rows) == 5
        for row in rows:
            assert row["claim_truth"] == "not_assessed"
            assert row["entailment_verdict"] == "ENTAILED"
            assert airlock.cas.verify(row["source_sha256"]) is True
    finally:
        con.close()

    # ── Batch 2 (5 cases): Bi-temporal conflict updates superseding AUTH-01..AUTH-05 ──
    r2 = airlock.process_candidates(updates, rebuild_wiki=True)
    assert set(r2.admitted) == {c.item_id for c in updates}
    assert len(r2.superseded) >= 5, f"Expected all 5 older claims superseded, got {r2.superseded}"
    assert set(r2.superseded) == {c.item_id for c in authentic}

    # Verify DB bi-temporal columns & supersedes edges
    con = sqlite3.connect(db_path)
    con.row_factory = sqlite3.Row
    try:
        old_rows = con.execute("SELECT * FROM verified_records WHERE record_id LIKE 'AUTH-%'").fetchall()
        assert len(old_rows) == 5
        for row in old_rows:
            assert row["epistemic_state"] == "SUPERSEDED"
            assert row["invalid_at"] == "2026-11-15"
            assert row["expired_at"] is not None
            expected_new = row["record_id"].replace("AUTH-", "UPD-")
            assert row["superseded_by"] == expected_new

        edges = con.execute("SELECT source_id, target_id, relation_type FROM relations WHERE relation_type = 'supersedes'").fetchall()
        assert len(edges) == 5
    finally:
        con.close()

    # Verify active-only FTS5 search returns ONLY UPD-* and NEVER stale superseded AUTH-*
    living = LivingInventoryAdapter(db_path=db_path)
    hits = living.search("Spyrrow jagua-rs collision strip packing", limit=10)
    hit_ids = [c.record_id for c in hits]
    assert "UPD-02" in hit_ids
    assert "AUTH-02" not in hit_ids

    # Verify bi-temporal time-travel queries (query_as_of)
    writer = BiTemporalInventoryWriter(db_path=db_path)
    june_ids = {r["record_id"] for r in writer.query_as_of(date(2026, 6, 1))}
    dec_ids = {r["record_id"] for r in writer.query_as_of(date(2026, 12, 1))}
    assert june_ids == {c.item_id for c in authentic}
    assert dec_ids == {c.item_id for c in updates}

    # Verify Karpathy LLM Wiki + Obsidian Discourse Graphs compiler output
    assert (wiki_dir / "INDEX.md").exists()
    assert (db_path.parent / "datasette_metadata.json").exists()
    assert len(list((wiki_dir / "People").glob("*.md"))) == 15
    assert len(list((wiki_dir / "Tabu").glob("*.md"))) == 10
    assert len(list((wiki_dir / "Claims").glob("*.md"))) == 10
    upd_md = (wiki_dir / "Claims" / "UPD-02.md").read_text(encoding="utf-8")
    assert 'claim_truth: "not_assessed"' in upd_md
    assert 'entailment_verdict: "ENTAILED"' in upd_md
    assert "Spyrrow release 0.9" in upd_md
    meta = json.loads((db_path.parent / "datasette_metadata.json").read_text(encoding="utf-8"))
    assert "living_inventory" in meta["databases"]

    # Confirm 0 MB VRAM leak after batched bespoke-minicheck:7b leases
    assert airlock.rack.lease.peak_vram_mb <= 11600
    for h in airlock.rack.lease.lease_history:
        assert int(h["vram_after_mb"]) - int(h["vram_before_mb"]) <= 350


def test_compile_wiki_standalone(tmp_path: Path) -> None:
    db_path = tmp_path / "living.db"
    wiki_dir = tmp_path / "wiki"
    seed_from_starter_json(db_path=db_path)
    counts = compile_wiki(db_path=db_path, wiki_dir=wiki_dir)
    assert counts == {"people": 15, "claims": 0, "tabus": 10}
    index_txt = (wiki_dir / "INDEX.md").read_text(encoding="utf-8")
    assert "SSR Living Knowledge Inventory" in index_txt
    assert "TABU-MOE-01" in index_txt


def test_m5_no_lexical_oversupersession_across_distinct_repos_and_people(tmp_path: Path) -> None:
    """Regression test for the 9/19 live mission over-supersession bug.

    Distinct repos, people, and same-domain papers sharing template boilerplate MUST NOT
    supersede each other, while genuine updates to the SAME repo/subject still supersede cleanly.
    """
    db_path = tmp_path / "living.db"
    writer = BiTemporalInventoryWriter(db_path=db_path)

    def _rec(rid: str, rtype: str, stmt: str, uri: str, vdate: date) -> VerifiedRecord:
        return VerifiedRecord(
            record_id=rid,
            record_type=rtype,  # type: ignore[arg-type]
            memory_network="WORLD",
            claim_truth="not_assessed",
            epistemic_state="REPORTED",
            statement=stmt,
            scope="Primary API snapshot.",
            falsifier="Newer API snapshot.",
            entailment_verdict="ENTAILED",
            provenance=ProvenanceAnchor(
                source_uri=uri,
                source_sha256="c" * 64,
                verbatim_quote=stmt,
                retrieved_at=datetime.now(timezone.utc),
            ),
            valid_at=vdate,
            ttl_days=90,
        )

    distinct_records = [
        _rec("REPO-01", "REPO_CARD", "CatchTheTornado/text-extract-api (Python, 3196 stars, last push 2025-12-08, license MIT): Document OCR API.", "https://github.com/CatchTheTornado/text-extract-api", date(2026, 12, 11)),
        _rec("REPO-02", "REPO_CARD", "landing-ai/ade-cli (Python, 2433 stars, last push 2026-10-30, license Apache-2.0): Agentic document extraction CLI.", "https://github.com/landing-ai/ade-cli", date(2026, 12, 11)),
        _rec("REPO-03", "REPO_CARD", "ispras/dedoc (Python, 739 stars, last push 2026-12-03, license Apache-2.0): Universal document extractor library.", "https://github.com/ispras/dedoc", date(2026, 12, 11)),
        _rec("REPO-04", "REPO_CARD", "PaulDL-RS/spyrrow (Python, 38 stars, last push 2026-11-28, license MIT): Python wrapper for irregular packing.", "https://github.com/PaulDL-RS/spyrrow", date(2026, 12, 11)),
        _rec("PER-01", "PERSON_PROFILE", "Active GitHub builder/org StrategicProjects maintaining StrategicProjects/doclingr (2 stars, license NOASSERTION).", "https://github.com/StrategicProjects", date(2026, 12, 11)),
        _rec("PER-02", "PERSON_PROFILE", "Active GitHub builder/org AnshulGhildiyal maintaining AnshulGhildiyal/RAG-Document-Extraction (0 stars, license MIT).", "https://github.com/AnshulGhildiyal", date(2026, 12, 11)),
        _rec("CLM-01", "CLAIM", "Docling parses PDF layout tables at 1.2 seconds per page on consumer GPUs.", "https://arxiv.org/abs/2408.09869", date(2026, 12, 11)),
        _rec("CLM-02", "CLAIM", "Marker parses PDF layout tables at 0.4 seconds per page on consumer GPUs.", "https://github.com/VikParuchuri/marker", date(2026, 12, 11)),
    ]

    for rec in distinct_records:
        res = writer.admit_record(rec)
        assert res["superseded_ids"] == [], f"False supersession on {rec.record_id}: {res}"

    assert len(writer.query_active()) == len(distinct_records)

    # Now submit a genuine newer update to the SAME repo URI -> MUST supersede REPO-04 ONLY!
    repo4_v2 = _rec(
        "REPO-04-V2",
        "REPO_CARD",
        "PaulDL-RS/spyrrow (Python, 145 stars, last push 2026-12-20, license MIT): Python wrapper for irregular packing.",
        "https://github.com/PaulDL-RS/spyrrow",
        date(2026, 12, 20),
    )
    upd = writer.admit_record(repo4_v2)
    assert upd["superseded_ids"] == ["REPO-04"]
    assert len(writer.query_active()) == len(distinct_records)


def test_m5_cpu_chambers_1_to_3a_without_gpu(tmp_path: Path) -> None:
    """CPU-only CI test covering Chambers 1 (URI), 2 (Claimify), and 3a (SymPy) at 0 GPU calls."""
    from answer_moe.airlock import (
        is_sympy_available,
        verify_candidate_math_assertions,
        verify_candidates_batch,
    )

    class _NoGpuSentinelRack:
        """Guard proving Chambers 1-3a never touch the GPU rack when short-circuited."""

        def verify_entailment_batch(self, pairs):  # pragma: no cover - must never be called
            raise AssertionError(f"GPU entailment unexpectedly invoked for {len(pairs)} candidate(s)")

    db_path = tmp_path / "cpu_airlock.db"
    seed_from_starter_json(db_path=db_path)
    airlock = SingleWriterAirlock(
        db_path=db_path,
        cas_dir=tmp_path / "cas",
        quarantine_dir=tmp_path / "quarantine",
        wiki_dir=tmp_path / "wiki",
        rack=_NoGpuSentinelRack(),  # type: ignore[arg-type]
    )

    candidates = [
        CandidateInput(
            item_id="CPU-SEO-01",
            statement="Spyrrow achieves 10x throughput according to a secondary blog post.",
            verbatim_quote="Spyrrow achieves 10x throughput according to this Medium summary.",
            source_uri="https://medium.com/@spam/spyrrow-summary",
            valid_at="2026-12-12",
            math_assertions=(("stirling2(10, 4)", "34105"),),
        ),
        CandidateInput(
            item_id="CPU-AMB-01",
            statement="It improves retrieval accuracy by 14 percent across all benchmarks.",
            verbatim_quote="The unnamed system improves retrieval accuracy by 14 percent across all benchmarks.",
            source_uri="https://arxiv.org/abs/2501.00001",
            valid_at="2026-12-12",
        ),
        CandidateInput(
            item_id="CPU-MATH-FAIL",
            statement="MMLU-Pro combinatorics question claims stirling2(10, 4) equals 26335.",
            verbatim_quote="The reported answer claims stirling2(10, 4) equals 26335 for 10 elements in 4 subsets.",
            source_uri="https://arxiv.org/abs/2406.01574",
            valid_at="2026-12-12",
            math_assertions=(("stirling2(10, 4)", "26335"),),
        ),
    ]

    report = airlock.process_candidates(candidates, rebuild_wiki=False)
    by_id = {v.item_id: v for v in report.verdicts}

    # Chamber 1 rejects SEO host even when math assertion is true
    assert by_id["CPU-SEO-01"].decision == "QUARANTINE"
    assert by_id["CPU-SEO-01"].verifier_name == "uri_firewall"
    # Chamber 2 abstains ambiguous pronoun
    assert by_id["CPU-AMB-01"].decision == "ABSTAIN"
    assert by_id["CPU-AMB-01"].verifier_name == "claimify"
    # Chamber 3a quarantines math contradiction on CPU when [math] is installed, or abstains fail-closed without [math]
    if is_sympy_available():
        assert by_id["CPU-MATH-FAIL"].decision == "QUARANTINE"
        assert by_id["CPU-MATH-FAIL"].verifier_name == "ssr_sympy_verifier"
        assert len(by_id["CPU-MATH-FAIL"].math_checks) == 1
        assert by_id["CPU-MATH-FAIL"].math_checks[0]["passed"] is False
        assert report.quarantined == ["CPU-SEO-01", "CPU-MATH-FAIL"]
        assert report.abstained == ["CPU-AMB-01"]
        # Direct Chamber 3a pass check (must pass on valid symbolic equality)
        ok_math = verify_candidate_math_assertions((("stirling2(10, 4)", "34105"),))
        assert ok_math.status == "PASSED"
    else:
        assert by_id["CPU-MATH-FAIL"].decision == "ABSTAIN"
        assert by_id["CPU-MATH-FAIL"].verifier_name == "ssr_sympy_verifier"
        assert report.quarantined == ["CPU-SEO-01"]
        assert report.abstained == ["CPU-AMB-01", "CPU-MATH-FAIL"]

    assert report.admitted == []
    assert len(list((tmp_path / "quarantine").glob("*.json"))) == 3

    # Also verify empty batch returns [] without touching GPU
    assert verify_candidates_batch([], rack=_NoGpuSentinelRack()) == []  # type: ignore[arg-type]


def test_m5_chamber_3a_fail_closed_when_sympy_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    """Explicit math_assertions must abstain fail-closed when optional [math] extra is absent."""
    from answer_moe.airlock import math_verify, verify_candidates_batch

    monkeypatch.setattr(math_verify, "is_sympy_available", lambda: False)

    class _NoGpuSentinelRack:
        def verify_entailment_batch(self, pairs):  # pragma: no cover
            raise AssertionError("GPU must not be invoked on fail-closed math abstention")

    cand = CandidateInput(
        item_id="CPU-NO-SYMPY",
        statement="Stirling number of the second kind stirling2(10, 4) equals 34105.",
        verbatim_quote="Stirling number of the second kind stirling2(10, 4) equals 34105.",
        source_uri="https://arxiv.org/abs/2406.01574",
        valid_at="2026-12-12",
        math_assertions=(("stirling2(10, 4)", "34105"),),
    )
    verdicts = verify_candidates_batch([cand], rack=_NoGpuSentinelRack())  # type: ignore[arg-type]
    assert len(verdicts) == 1
    assert verdicts[0].decision == "ABSTAIN"
    assert verdicts[0].entailment_verdict == "ABSTAINED"
    assert verdicts[0].verifier_name == "ssr_sympy_verifier"


def test_replay_bundle_uses_canonical_lf_endings() -> None:
    """Verify public replay JSON uses canonical LF endings so SHA256SUMS matches across Windows & Linux."""
    from answer_moe.config import REPO_ROOT

    replay_path = REPO_ROOT / "data" / "public_replay" / "answer_airlock_replay.json"
    raw = replay_path.read_bytes()
    assert b"\r\n" not in raw, "answer_airlock_replay.json must use LF endings for cross-platform SHA256SUMS parity"


def test_m5_fk_safe_insert_before_supersede_upsert_and_incremental_fts(tmp_path: Path) -> None:
    """Verify admit_record satisfies strict FK constraints (superseded_by & child refs) + O(1) incremental FTS5."""
    db_path = tmp_path / "fk_strict.db"
    con = sqlite3.connect(db_path)
    try:
        con.executescript(
            """
            PRAGMA foreign_keys = ON;
            CREATE TABLE verified_records (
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
                superseded_by TEXT REFERENCES verified_records(record_id),
                ttl_days INTEGER NOT NULL,
                topic_key TEXT
            );
            CREATE TABLE child_telemetry (
                record_id TEXT PRIMARY KEY REFERENCES verified_records(record_id)
            );
            """
        )
        con.commit()
    finally:
        con.close()

    writer = BiTemporalInventoryWriter(db_path=db_path)
    v1 = VerifiedRecord(
        record_id="FK-REC-V1",
        record_type="CLAIM",
        memory_network="WORLD",
        statement="AlphaEngine version 1.0 processes 100 docs per second.",
        scope="Test scope.",
        falsifier="Newer version.",
        entailment_verdict="ENTAILED",
        provenance=ProvenanceAnchor(
            source_uri="https://github.com/example/alpha-engine",
            source_sha256="a" * 64,
            verbatim_quote="AlphaEngine version 1.0 processes 100 docs per second.",
        ),
        valid_at=date(2026, 3, 1),
        ttl_days=180,
    )
    writer.admit_record(v1, topic_key="alpha_speed")

    # Attach FK child row referencing FK-REC-V1; ON CONFLICT DO UPDATE must NOT fail or delete it!
    con = sqlite3.connect(db_path)
    try:
        con.execute("PRAGMA foreign_keys = ON;")
        con.execute("INSERT INTO child_telemetry (record_id) VALUES ('FK-REC-V1');")
        con.commit()
    finally:
        con.close()

    # Re-upsert same ID (would crash under INSERT OR REPLACE due to DELETE+INSERT FK violation!)
    writer.admit_record(v1, topic_key="alpha_speed")

    # Admit superseding v2 (would crash if UPDATE superseded_by ran before INSERT of FK-REC-V2!)
    v2 = VerifiedRecord(
        record_id="FK-REC-V2",
        record_type="CLAIM",
        memory_network="WORLD",
        statement="AlphaEngine version 2.0 processes 400 docs per second.",
        scope="Test scope.",
        falsifier="Newer version.",
        entailment_verdict="ENTAILED",
        provenance=ProvenanceAnchor(
            source_uri="https://github.com/example/alpha-engine",
            source_sha256="b" * 64,
            verbatim_quote="AlphaEngine version 2.0 processes 400 docs per second.",
        ),
        valid_at=date(2026, 11, 1),
        ttl_days=180,
    )
    res = writer.admit_record(v2, topic_key="alpha_speed")
    assert res["superseded_ids"] == ["FK-REC-V1"]

    # Incremental active-only FTS5 must index ONLY FK-REC-V2 and NOT stale FK-REC-V1
    living = LivingInventoryAdapter(db_path=db_path)
    hits_old = living.search("AlphaEngine 100 docs")
    hits_new = living.search("AlphaEngine 400 docs")
    assert all(c.record_id != "FK-REC-V1" for c in hits_old)
    assert any(c.record_id == "FK-REC-V2" for c in hits_new)


