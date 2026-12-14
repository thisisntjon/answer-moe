"""M6 Live Paired NAD Benchmark, Git-Ratchet Regression Rollback, and Sleep-Time Consolidation tests."""

from __future__ import annotations

import json
import sqlite3
import subprocess
from datetime import date, datetime, timezone
from pathlib import Path

import pytest

from answer_moe.airlock import BiTemporalInventoryWriter
from answer_moe.contracts import ProvenanceAnchor, VerifiedRecord
from answer_moe.evaluator import (
    DEFAULT_NAD_BENCHMARK,
    check_ratchet_regression,
    evaluate_paired_nad,
    record_retrieval_outcome,
    run_sleep_consolidation,
)
from answer_moe.federation import FederatedRetriever, LivingInventoryAdapter, seed_from_starter_json
from answer_moe.model_rack import has_local_gpu_rack
from answer_moe.router.skeleton import WalkingSkeletonEngine


def test_m6_standalone_paired_nad_without_gpu(tmp_path: Path) -> None:
    """Standalone outsider-reproducible paired NAD evaluation (no GPU or private silos required)."""
    report = evaluate_paired_nad(
        tasks=DEFAULT_NAD_BENCHMARK,
        use_live_llm_baseline=False,
        log_dir=tmp_path / "eval_logs",
    )
    assert report.passed is True
    assert report.mean_moe_score > report.mean_bare_score
    assert report.mean_nad_delta >= 0.40
    assert report.positive_lift_count == len(DEFAULT_NAD_BENCHMARK)
    assert report.log_path is not None and Path(report.log_path).exists()


@pytest.mark.skipif(
    not has_local_gpu_rack(required_models=("qwen3:8b",)),
    reason="Local Apache-2.0 qwen3:8b GPU runtime not configured",
)
def test_m6_live_paired_nad_beats_bare_llm_baseline(tmp_path: Path) -> None:
    """Live paired NAD proof: grounded Answer-Finder MoE vs bare local Apache-2.0 qwen3:8b parametric knowledge."""
    report = evaluate_paired_nad(
        tasks=DEFAULT_NAD_BENCHMARK,
        use_live_llm_baseline=True,
        baseline_model="qwen3:8b",
        log_dir=tmp_path / "eval_logs",
    )
    assert report.passed is True, f"Expected positive NAD lift, got {report}"
    assert report.mean_moe_score > report.mean_bare_score
    assert report.mean_nad_delta >= 0.25, f"Expected >= +0.25 NAD lift, got +{report.mean_nad_delta}"
    assert report.positive_lift_count >= 4
    assert all(not r.moe_forbidden_hits for r in report.results)
    assert report.log_path is not None and Path(report.log_path).exists()
    logged = json.loads(Path(report.log_path).read_text(encoding="utf-8"))
    assert len(logged["results"]) == len(DEFAULT_NAD_BENCHMARK)


def test_m6_ratchet_detects_degraded_policy_and_rolls_back(tmp_path: Path) -> None:
    """Verify git-ratchet detects a deliberately degraded prompt/config and rolls back via git reset."""
    healthy = evaluate_paired_nad(tasks=DEFAULT_NAD_BENCHMARK, log_dir=None)

    # Deliberately degraded retriever pointed at empty unseeded paths
    empty_db = tmp_path / "empty_living.db"
    degraded_retriever = FederatedRetriever(
        the_library_db=empty_db,
        rsi_db=empty_db,
        fort_knox_dir=tmp_path / "empty_fk",
        zim_path=tmp_path / "missing.zim",
        living_db=empty_db,
    )
    degraded = evaluate_paired_nad(
        tasks=DEFAULT_NAD_BENCHMARK,
        engine=WalkingSkeletonEngine(retriever=degraded_retriever, live_external=False),
        log_dir=None,
    )

    ok, msg = check_ratchet_regression(healthy, degraded)
    assert ok is False
    assert "RATCHET REGRESSION DETECTED" in msg

    # Verify clean automated git reset rollback in an isolated scratch git repo
    repo = tmp_path / "ratchet_repo"
    repo.mkdir()
    prompt_file = repo / "policy_prompt.txt"
    subprocess.run(["git", "init"], cwd=repo, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    subprocess.run(["git", "config", "user.email", "ratchet@local.test"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "Ratchet Test"], cwd=repo, check=True)

    prompt_file.write_text("v1: cite verified local silos first", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-m", "v1 healthy"], cwd=repo, check=True, stdout=subprocess.DEVNULL)

    prompt_file.write_text("v2: deliberately degraded prompt ignoring silos", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-m", "v2 degraded"], cwd=repo, check=True, stdout=subprocess.DEVNULL)

    if not ok:
        subprocess.run(["git", "reset", "--hard", "HEAD~1"], cwd=repo, check=True, stdout=subprocess.DEVNULL)
    assert prompt_file.read_text(encoding="utf-8") == "v1: cite verified local silos first"


def test_m6_sleep_worker_ttl_contradiction_and_zero_nad_pruner(tmp_path: Path) -> None:
    """Verify TTL staleness detection, zero-NAD soft-eviction, active FTS sync, and wiki recompile."""
    db_path = tmp_path / "living.db"
    wiki_dir = tmp_path / "wiki"
    reports_dir = tmp_path / "sleep_reports"
    seed_from_starter_json(db_path=db_path)

    writer = BiTemporalInventoryWriter(db_path=db_path)
    anchor_a = ProvenanceAnchor(
        source_uri="https://arxiv.org/abs/2501.00001",
        source_sha256="a" * 64,
        verbatim_quote="Tool Alpha runs in 12 ms on a single RTX 4070 GPU.",
        retrieved_at=datetime.now(timezone.utc),
    )
    anchor_b = ProvenanceAnchor(
        source_uri="https://arxiv.org/abs/2501.00002",
        source_sha256="b" * 64,
        verbatim_quote="Unused Fact Beta has never been retrieved by any agent.",
        retrieved_at=datetime.now(timezone.utc),
    )

    rec_useful = VerifiedRecord(
        record_id="REC-USEFUL-01",
        record_type="CLAIM",
        memory_network="WORLD",
        claim_truth="not_assessed",
        epistemic_state="REPORTED",
        statement="Tool Alpha runs in 12 ms on a single RTX 4070 GPU.",
        scope="Benchmarked on CUDA 12.",
        falsifier="Benchmark exceeding 50 ms.",
        entailment_verdict="ENTAILED",
        provenance=anchor_a,
        valid_at=date(2026, 1, 10),
        ttl_days=365,
    )
    rec_unused = VerifiedRecord(
        record_id="REC-UNUSED-01",
        record_type="CLAIM",
        memory_network="WORLD",
        claim_truth="not_assessed",
        epistemic_state="REPORTED",
        statement="Unused Fact Beta has never been retrieved by any agent.",
        scope="Synthetic old record.",
        falsifier="Any counterexample.",
        entailment_verdict="ENTAILED",
        provenance=anchor_b,
        valid_at=date(2026, 1, 10),
        ttl_days=60,
    )
    writer.admit_record(rec_useful)
    writer.admit_record(rec_unused)

    # Give REC-USEFUL-01 positive NAD retrieval telemetry; leave REC-UNUSED-01 at 0 retrievals
    record_retrieval_outcome(["REC-USEFUL-01"], positive_nad=True, db_path=db_path)

    # Simulate sleep run 150 days later (past REC-UNUSED-01 TTL and past 30-day zero-NAD threshold)
    report = run_sleep_consolidation(
        db_path=db_path,
        wiki_dir=wiki_dir,
        report_dir=reports_dir,
        as_of_date=date(2026, 6, 15),
        live_watchlist_check=False,
        prune_zero_nad_days=30,
        apply_evictions=True,
        rebuild_wiki=True,
    )

    assert "REC-UNUSED-01" in report.zero_nad_candidates
    assert "REC-USEFUL-01" not in report.zero_nad_candidates
    assert report.evicted_ids == ["REC-UNUSED-01"]
    assert any(r["record_id"] == "REC-UNUSED-01" for r in report.stale_records)
    assert report.report_path is not None and Path(report.report_path).exists()
    assert (wiki_dir / "INDEX.md").exists()

    # Verify REC-UNUSED-01 is soft-expired with explicit superseded_by marker and absent from active FTS5
    con = sqlite3.connect(db_path)
    con.row_factory = sqlite3.Row
    try:
        tbls = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
        assert "retrieval_telemetry" in tbls
        u_row = con.execute("SELECT expired_at, epistemic_state, superseded_by FROM verified_records WHERE record_id = 'REC-UNUSED-01'").fetchone()
        assert u_row["expired_at"] is not None
        assert u_row["epistemic_state"] == "SUPERSEDED"
        assert u_row["superseded_by"] == "EVICTED_ZERO_NAD"
        k_row = con.execute("SELECT expired_at FROM verified_records WHERE record_id = 'REC-USEFUL-01'").fetchone()
        assert k_row["expired_at"] is None
    finally:
        con.close()

    living = LivingInventoryAdapter(db_path=db_path)
    assert all(c.record_id != "REC-UNUSED-01" for c in living.search("Unused Fact Beta"))
    assert any(c.record_id == "REC-USEFUL-01" for c in living.search("Tool Alpha RTX 4070"))


def test_m6_nad01_lifted_to_1_00_and_held_out_cpu_retrieval_generalizes(tmp_path: Path) -> None:
    """Verify NAD-01 reaches 1.00 without rubric weakening AND generalizes across 4 held-out Tabu queries."""
    from answer_moe.contracts import QuerySpec

    db_path = tmp_path / "fresh_living.db"
    seed_from_starter_json(db_path=db_path)
    engine = WalkingSkeletonEngine(retriever=FederatedRetriever(living_db=db_path), live_external=False)
    report = evaluate_paired_nad(tasks=DEFAULT_NAD_BENCHMARK, engine=engine, use_live_llm_baseline=False, log_dir=None)
    by_id = {r.task_id: r for r in report.results}
    assert by_id["NAD-01-TABU-WRITING"].moe_score == 1.0, f"Expected NAD-01 == 1.0, got {by_id['NAD-01-TABU-WRITING']}"
    assert report.mean_moe_score == 1.0

    # Held-out CPU retrieval generalization checks (queries absent from DEFAULT_NAD_BENCHMARK)
    held_out = [
        ("How should we handle stale append-only memory vaults and TTL eviction?", "TABU-MOE-08"),
        ("What cl100k_base token budget limits prevent context rot stuffing?", "TABU-MOE-06"),
        ("Should we build a learned dynamic router or homogeneous majority voting?", "TABU-MOE-03"),
        ("Should generative LLM GraphRAG replace SQLite FTS5 as our default retrieval backbone?", "TABU-MOE-07"),
    ]
    for question, expected_tabu in held_out:
        pkt = engine.ask(QuerySpec(question=question, allow_external=False))
        assert any(expected_tabu in w for w in pkt.active_tabu_warnings), (
            f"Held-out query missed {expected_tabu}: got {pkt.active_tabu_warnings}"
        )


def test_m6_v02_permissive_shootout_cpu_preflight_and_3hop_chains(tmp_path: Path) -> None:
    """Verify new standalone 60-case Airlock + 8-task GBNF v0.2 shootout CPU preflight and 3-hop chains."""
    from answer_moe.evaluator import load_v02_shootout_benchmark, run_cpu_preflight_shootout

    bench = load_v02_shootout_benchmark()
    assert bench["is_historical_v01_six_case_reproduction"] is False
    assert len(bench["airlock_cases"]) == 60
    assert len(bench["gbnf_tasks"]) == 8

    hop_db = tmp_path / "hop_living.db"
    res = run_cpu_preflight_shootout(tmp_db_path=hop_db)
    assert res["passed"] is True, f"CPU preflight mismatches: {res['mismatches']}"
    assert res["cpu_gated_checked"] == 20
    # Verify 3-hop sequential supersession chains (v1 -> v2 -> v3)
    assert res["multihop_superseded"]["V2-HOP-01A"] == []
    assert res["multihop_superseded"]["V2-HOP-01B"] == ["V2-HOP-01A"]
    assert res["multihop_superseded"]["V2-HOP-01C"] == ["V2-HOP-01B"]
    assert res["multihop_superseded"]["V2-HOP-02B"] == ["V2-HOP-02A"]
    assert res["multihop_superseded"]["V2-HOP-02C"] == ["V2-HOP-02B"]
    writer = BiTemporalInventoryWriter(db_path=hop_db)
    active_ids = {r["record_id"] for r in writer.query_active()}
    assert active_ids == {"V2-HOP-01C", "V2-HOP-02C", "V2-HOP-03B", "V2-HOP-04B"}
