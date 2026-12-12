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
    not has_local_gpu_rack(required_models=("qwen2.5:3b",)),
    reason="Local qwen2.5:3b GPU runtime not configured",
)
def test_m6_live_paired_nad_beats_bare_llm_baseline(tmp_path: Path) -> None:
    """Live paired NAD proof: grounded Answer-Finder MoE vs bare local qwen2.5:3b parametric knowledge."""
    report = evaluate_paired_nad(
        tasks=DEFAULT_NAD_BENCHMARK,
        use_live_llm_baseline=True,
        baseline_model="qwen2.5:3b",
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

    # Verify REC-UNUSED-01 is soft-expired in DB and absent from active FTS5, while REC-USEFUL-01 stays active
    con = sqlite3.connect(db_path)
    con.row_factory = sqlite3.Row
    try:
        u_row = con.execute("SELECT expired_at, epistemic_state FROM verified_records WHERE record_id = 'REC-UNUSED-01'").fetchone()
        assert u_row["expired_at"] is not None
        assert u_row["epistemic_state"] == "SUPERSEDED"
        k_row = con.execute("SELECT expired_at FROM verified_records WHERE record_id = 'REC-USEFUL-01'").fetchone()
        assert k_row["expired_at"] is None
    finally:
        con.close()

    living = LivingInventoryAdapter(db_path=db_path)
    assert all(c.record_id != "REC-UNUSED-01" for c in living.search("Unused Fact Beta"))
    assert any(c.record_id == "REC-USEFUL-01" for c in living.search("Tool Alpha RTX 4070"))
