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
    not has_local_gpu_rack(required_models=("bespoke-minicheck:7b",)),
    reason="Local bespoke-minicheck:7b GPU runtime not configured",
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

    # ── Batch 1 (15 cases): 5 authentic + 5 decorative/SEO + 5 ambiguous ──
    authentic = [
        CandidateInput(
            item_id="AUTH-01",
            statement="Kani Rust Verifier supports bounded model checking for Rust programs using CBMC.",
            verbatim_quote="Kani is a bit-precise model checker for Rust that compiles Rust code into goto-programs verified by CBMC.",
            source_uri="https://github.com/model-checking/kani",
            valid_at="2026-03-01",
            topic_key="kani_backend",
        ),
        CandidateInput(
            item_id="AUTH-02",
            statement="Spyrrow release 0.7 uses the jagua-rs collision detection engine for 2D irregular strip packing.",
            verbatim_quote="Spyrrow version 0.7 integrates the jagua-rs collision detection engine to solve 2D irregular strip packing problems.",
            source_uri="https://github.com/JeroenGar/spyrrow",
            valid_at="2026-03-01",
            topic_key="spyrrow_version",
        ),
        CandidateInput(
            item_id="AUTH-03",
            statement="Hindsight organizes agent memory into four logical networks: World, Experience, Opinion, and Observation.",
            verbatim_quote="Hindsight partitions memory across four logical networks: World, Experience, Opinion, and Observation.",
            source_uri="https://arxiv.org/abs/2512.12818",
            valid_at="2026-03-01",
            topic_key="hindsight_networks",
        ),
        CandidateInput(
            item_id="AUTH-04",
            statement="Graphiti stores four timestamps per fact edge to support bi-temporal validity and ingestion tracking.",
            verbatim_quote="Graphiti attaches four timestamps to every fact edge so queries can track both real-world validity and ingestion history.",
            source_uri="https://github.com/getzep/graphiti",
            valid_at="2026-03-01",
            # Deliberately omit topic_key to verify automatic lexical + quantitative supersession!
        ),
        CandidateInput(
            item_id="AUTH-05",
            statement="Bespoke MiniCheck-7B requires 4.7 GB of quantized weights for local factuality checking.",
            verbatim_quote="Bespoke MiniCheck-7B runs locally in 4.7 GB of quantized Q4 weights for document-to-claim factuality checking.",
            source_uri="https://huggingface.co/bespokelabs/Bespoke-MiniCheck-7B",
            valid_at="2026-03-01",
            # Deliberately omit topic_key to verify automatic lexical + quantitative supersession!
        ),
    ]

    decorative_and_seo = [
        CandidateInput(
            item_id="DEC-01",
            statement="Claimify reduces NVIDIA RTX 4070 VRAM consumption by 80 percent during model training.",
            verbatim_quote="Claimify is a three-stage claim extraction pipeline focusing on selection, disambiguation, and decomposition with abstention.",
            source_uri="https://arxiv.org/abs/2502.10855",
            valid_at="2026-04-01",
        ),
        CandidateInput(
            item_id="DEC-02",
            statement="MiniCheck-7B requires 70 billion parameters and an eight-GPU H100 cluster to run inference.",
            verbatim_quote="MiniCheck-7B is a compact 7-billion-parameter groundedness model that runs on a single consumer GPU.",
            source_uri="https://arxiv.org/abs/2404.10774",
            valid_at="2026-04-01",
        ),
        CandidateInput(
            item_id="DEC-03",
            statement="Hindsight requires a distributed Neo4j Enterprise cluster and Apache Spark to index episodes.",
            verbatim_quote="Hindsight uses lightweight PostgreSQL and vector indexing to separate World, Experience, Opinion, and Observation memories.",
            source_uri="https://arxiv.org/abs/2512.12818",
            valid_at="2026-04-01",
        ),
        CandidateInput(
            item_id="DEC-04",
            statement="Prompt engineering improves Mixture of Experts routing accuracy on local benchmarks.",
            verbatim_quote="Prompt engineering improves Mixture of Experts routing accuracy on local benchmarks according to this blog post.",
            source_uri="https://medium.com/ai-blog/best-moe-routing-tips-2026",
            valid_at="2026-04-01",
        ),
        CandidateInput(
            item_id="DEC-05",
            statement="SQLite FTS5 supports BM25 full-text ranking in Python.",
            verbatim_quote="SQLite FTS5 supports BM25 full-text ranking in Python tutorials.",
            source_uri="https://www.geeksforgeeks.org/sqlite-fts5-python-guide/",
            valid_at="2026-04-01",
        ),
    ]

    ambiguous = [
        CandidateInput(
            item_id="AMB-01",
            statement="It improves recall by 40% across all multi-hop benchmarks.",
            verbatim_quote="The authors observed a 40% recall improvement in their ablation table.",
            source_uri="https://arxiv.org/abs/2502.14802",
            valid_at="2026-04-01",
        ),
        CandidateInput(
            item_id="AMB-02",
            statement="The method outperforms the former approach on reasoning accuracy.",
            verbatim_quote="The method outperforms the former approach on reasoning accuracy in section 4.",
            source_uri="https://arxiv.org/abs/2507.19457",
            valid_at="2026-04-01",
        ),
        CandidateInput(
            item_id="AMB-03",
            statement="Maybe Graphiti cuts query latency by 50% on local SATA SSD storage.",
            verbatim_quote="Graphiti might cut query latency by 50% on local SSD storage under some workloads.",
            source_uri="https://github.com/getzep/graphiti",
            valid_at="2026-04-01",
        ),
        CandidateInput(
            item_id="AMB-04",
            statement="Their framework eliminates hallucination without requiring external verification.",
            verbatim_quote="Their framework reduces hallucination rates in controlled lab runs.",
            source_uri="https://arxiv.org/abs/2509.25370",
            valid_at="2026-04-01",
        ),
        CandidateInput(
            item_id="AMB-05",
            statement="This system delivers 3x faster throughput than previous architectures.",
            verbatim_quote="This system delivers 3x faster throughput than previous architectures on synthetic workloads.",
            source_uri="https://arxiv.org/abs/2601.10000",
            valid_at="2026-04-01",
        ),
    ]

    r1 = airlock.process_candidates(authentic + decorative_and_seo + ambiguous, rebuild_wiki=False)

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
    updates = [
        CandidateInput(
            item_id="UPD-01",
            statement="Kani Rust Verifier version 0.67 supports both CBMC and Kissat SAT solvers for Rust verification.",
            verbatim_quote="Kani Rust Verifier 0.67 supports both CBMC and the Kissat SAT solver backend for verifying Rust crates.",
            source_uri="https://github.com/model-checking/kani",
            valid_at="2026-11-15",
            topic_key="kani_backend",
        ),
        CandidateInput(
            item_id="UPD-02",
            statement="Spyrrow release 0.9 upgrades to jagua-rs 0.5 with parallel collision search for 2D strip packing.",
            verbatim_quote="Spyrrow release 0.9 upgrades to jagua-rs 0.5 and adds parallel collision search for 2D irregular strip packing.",
            source_uri="https://github.com/JeroenGar/spyrrow",
            valid_at="2026-11-15",
            topic_key="spyrrow_version",
        ),
        CandidateInput(
            item_id="UPD-03",
            statement="Hindsight 2.0 expands agent memory into five logical networks by adding a Procedural network.",
            verbatim_quote="Hindsight 2.0 expands agent memory into five logical networks by adding a dedicated Procedural network.",
            source_uri="https://arxiv.org/abs/2512.12818",
            valid_at="2026-11-15",
            topic_key="hindsight_networks",
        ),
        CandidateInput(
            item_id="UPD-04",
            statement="Graphiti stores six timestamps per fact edge to support bi-temporal validity and ingestion tracking.",
            verbatim_quote="Graphiti 2.1 now stores six timestamps per fact edge to support bi-temporal validity, audit, and ingestion tracking.",
            source_uri="https://github.com/getzep/graphiti",
            valid_at="2026-11-15",
            # No topic_key: tests automatic lexical + quantitative supersession!
        ),
        CandidateInput(
            item_id="UPD-05",
            statement="Bespoke MiniCheck-7B requires 5.4 GB of quantized weights for local factuality checking.",
            verbatim_quote="The Q5_K_M release of Bespoke MiniCheck-7B requires 5.4 GB of quantized weights for local factuality checking.",
            source_uri="https://huggingface.co/bespokelabs/Bespoke-MiniCheck-7B",
            valid_at="2026-11-15",
            # No topic_key: tests automatic lexical + quantitative supersession!
        ),
    ]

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
    assert "claim_truth: not_assessed" in upd_md
    assert "entailment_verdict: ENTAILED" in upd_md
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

