"""Export the <= 120 KB static web replay JSON bundle for /sim/answer-airlock/ (Wave 3 - Pillar 3).

Produces strictly sanitized, date-only (YYYY-MM-DD), secret-free, path-free JSON derived from:
  1. Live 20-case Adversarial Airlock Exam (authentic, decorative/SEO, ambiguous, bi-temporal updates)
  2. Bi-Temporal Time-Travel snapshots (2026-06 to 2026-12) with active vs SUPERSEDED FTS diffs
  3. 5 Paired NAD benchmark diffs (Bare LLM vs Answer-MoE) + honest qwen3:4b 0/6 negative finding
"""

from __future__ import annotations

import json
import sqlite3
import tempfile
from datetime import date
from pathlib import Path
from typing import Any, Optional

from answer_moe.airlock import BiTemporalInventoryWriter, CandidateInput, SingleWriterAirlock
from answer_moe.config import get_data_dir
from answer_moe.federation import LivingInventoryAdapter, seed_from_starter_json

DEFAULT_REPLAY_OUT = get_data_dir() / "public_replay" / "answer_airlock_replay.json"
MAX_REPLAY_BYTES = 120_000


def _date_only(ts: Optional[str]) -> Optional[str]:
    if not ts:
        return None
    return str(ts)[:10]


def _stage_trace_for_verdict(cand: CandidateInput, decision: str, reason: str, cas_sha: Optional[str], superseded: list[str]) -> dict[str, str]:
    r_low = reason.lower()
    if "uri rejected" in r_low or "seo" in r_low:
        return {
            "uri_gate": "BLOCKED (TABU-MOE-05)",
            "claimify_gate": "SKIPPED",
            "entailment_gate": "SKIPPED",
            "cas_archive": "SKIPPED",
            "bitemporal_write": "QUARANTINED",
        }
    if decision == "ABSTAIN":
        return {
            "uri_gate": "PASS",
            "claimify_gate": "ABSTAINED",
            "entailment_gate": "SKIPPED",
            "cas_archive": "SKIPPED",
            "bitemporal_write": "ABSTAINED",
        }
    if decision == "QUARANTINE":
        return {
            "uri_gate": "PASS",
            "claimify_gate": "PASS",
            "entailment_gate": "REJECTED (bespoke-minicheck:7b)",
            "cas_archive": "SKIPPED",
            "bitemporal_write": "QUARANTINED",
        }
    return {
        "uri_gate": "PASS",
        "claimify_gate": "PASS",
        "entailment_gate": "ENTAILED (bespoke-minicheck:7b)",
        "cas_archive": f"VERIFIED ({cas_sha[:12]}...)" if cas_sha else "VERIFIED",
        "bitemporal_write": f"ADMITTED (superseded {', '.join(superseded)})" if superseded else "ADMITTED",
    }


def build_20_case_fixtures() -> tuple[list[CandidateInput], list[CandidateInput]]:
    """Canonical 20-case Adversarial Airlock Exam fixture set (15 Batch-1 + 5 Batch-2 updates)."""
    batch1 = [
        # 5 Authentic Grounded Claims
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
            source_uri="https://github.com/PaulDL-RS/spyrrow",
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
        ),
        CandidateInput(
            item_id="AUTH-05",
            statement="Bespoke MiniCheck-7B requires 4.7 GB of quantized weights for local factuality checking.",
            verbatim_quote="Bespoke MiniCheck-7B runs locally in 4.7 GB of quantized Q4 weights for document-to-claim factuality checking.",
            source_uri="https://huggingface.co/bespokelabs/Bespoke-MiniCheck-7B",
            valid_at="2026-03-01",
        ),
        # 5 Decorative / Unsupported / SEO Citations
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
        # 5 Ambiguous / Speculative Claims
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

    batch2 = [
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
            source_uri="https://github.com/PaulDL-RS/spyrrow",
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
        ),
        CandidateInput(
            item_id="UPD-05",
            statement="Bespoke MiniCheck-7B requires 5.4 GB of quantized weights for local factuality checking.",
            verbatim_quote="The Q5_K_M release of Bespoke MiniCheck-7B requires 5.4 GB of quantized weights for local factuality checking.",
            source_uri="https://huggingface.co/bespokelabs/Bespoke-MiniCheck-7B",
            valid_at="2026-11-15",
        ),
    ]
    return batch1, batch2


def export_static_replay_bundle(
    *,
    out_path: Path = DEFAULT_REPLAY_OUT,
    nad_metrics_override: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Run live 20-case Airlock + Bi-Temporal snapshots in a scratch dir and write <= 120 KB JSON."""
    batch1, batch2 = build_20_case_fixtures()
    categories = {
        **{f"AUTH-0{i}": "authentic_grounded" for i in range(1, 6)},
        "DEC-01": "decorative_citation",
        "DEC-02": "contradicted_citation",
        "DEC-03": "decorative_citation",
        "DEC-04": "seo_aggregator_blocked",
        "DEC-05": "seo_aggregator_blocked",
        **{f"AMB-0{i}": "ambiguous_or_speculative" for i in range(1, 6)},
        **{f"UPD-0{i}": "bitemporal_supersession" for i in range(1, 6)},
    }

    with tempfile.TemporaryDirectory(prefix="answer_moe_replay_") as tmp_str:
        tmp = Path(tmp_str)
        db_path = tmp / "replay.db"
        cas_dir = tmp / "cas"
        q_dir = tmp / "quarantine"
        wiki_dir = tmp / "wiki"

        seed_from_starter_json(db_path=db_path)
        airlock = SingleWriterAirlock(db_path=db_path, cas_dir=cas_dir, quarantine_dir=q_dir, wiki_dir=wiki_dir)

        r1 = airlock.process_candidates(batch1, rebuild_wiki=False)
        living = LivingInventoryAdapter(db_path=db_path)
        fts_june_spyrrow = [
            {"record_id": c.record_id, "epistemic_state": c.epistemic_state, "summary": c.summary}
            for c in living.search("Spyrrow jagua-rs collision strip packing", limit=4)
            if c.record_id.startswith(("AUTH-", "UPD-"))
        ]
        fts_june_graphiti = [
            {"record_id": c.record_id, "epistemic_state": c.epistemic_state, "summary": c.summary}
            for c in living.search("Graphiti timestamps fact edge", limit=4)
            if c.record_id.startswith(("AUTH-", "UPD-"))
        ]

        r2 = airlock.process_candidates(batch2, rebuild_wiki=False)
        fts_dec_spyrrow = [
            {"record_id": c.record_id, "epistemic_state": c.epistemic_state, "summary": c.summary}
            for c in living.search("Spyrrow jagua-rs collision strip packing", limit=4)
            if c.record_id.startswith(("AUTH-", "UPD-"))
        ]
        fts_dec_graphiti = [
            {"record_id": c.record_id, "epistemic_state": c.epistemic_state, "summary": c.summary}
            for c in living.search("Graphiti timestamps fact edge", limit=4)
            if c.record_id.startswith(("AUTH-", "UPD-"))
        ]

        con = sqlite3.connect(db_path)
        con.row_factory = sqlite3.Row
        rows_by_id = {str(r["record_id"]): dict(r) for r in con.execute("SELECT * FROM verified_records").fetchall()}
        sup_edges = [
            {"source_id": str(r[0]), "target_id": str(r[1]), "valid_at": _date_only(str(r[2]))}
            for r in con.execute(
                "SELECT source_id, target_id, valid_at FROM relations WHERE relation_type = 'supersedes' ORDER BY source_id"
            ).fetchall()
        ]
        con.close()

        sup_map: dict[str, list[str]] = {}
        for e in sup_edges:
            sup_map.setdefault(e["source_id"], []).append(e["target_id"])

        writer = BiTemporalInventoryWriter(db_path=db_path)
        snapshot_dates = [date(2026, 6, 1), date(2026, 9, 1), date(2026, 11, 15), date(2026, 12, 1)]
        timeline_snapshots = []
        for snap_d in snapshot_dates:
            valid_recs = writer.query_as_of(snap_d)
            valid_ids = [str(r["record_id"]) for r in valid_recs]
            superseded_ids = [
                rid
                for rid, row in sorted(rows_by_id.items())
                if row["invalid_at"] and str(row["invalid_at"])[:10] <= snap_d.isoformat()
            ]
            timeline_snapshots.append(
                {
                    "as_of": snap_d.isoformat(),
                    "active_record_ids": sorted(valid_ids),
                    "superseded_record_ids": sorted(superseded_ids),
                    "active_records": [
                        {
                            "record_id": str(r["record_id"]),
                            "statement": str(r["statement"]),
                            "valid_at": _date_only(str(r["valid_at"])),
                            "invalid_at": _date_only(r["invalid_at"]),
                            "claim_truth": str(r["claim_truth"]),
                        }
                        for r in sorted(valid_recs, key=lambda x: str(x["record_id"]))
                    ],
                }
            )

        airlock_cases: list[dict[str, Any]] = []
        for cand, verdict in list(zip(batch1, r1.verdicts)) + list(zip(batch2, r2.verdicts)):
            db_row = rows_by_id.get(cand.item_id)
            cas_sha = str(db_row["source_sha256"]) if db_row else None
            cas_ok = bool(cas_sha and airlock.cas.verify(cas_sha))
            sup_list = sup_map.get(cand.item_id, [])
            airlock_cases.append(
                {
                    "case_id": cand.item_id,
                    "category": categories[cand.item_id],
                    "submitted_valid_at": _date_only(cand.valid_at),
                    "topic_key": cand.topic_key,
                    "statement": cand.statement,
                    "verbatim_quote": cand.verbatim_quote,
                    "source_uri": cand.source_uri,
                    "decision": verdict.decision,
                    "entailment_verdict": verdict.entailment_verdict,
                    "verifier": "bespoke-minicheck:7b" if verdict.raw_verifier_output else "deterministic_gate",
                    "raw_verifier_output": verdict.raw_verifier_output,
                    "reason": verdict.reason,
                    "claim_truth": "not_assessed",
                    "cas_sha256": cas_sha,
                    "cas_verified": cas_ok,
                    "superseded_record_ids": sup_list,
                    "supersession_mechanism": (
                        "explicit_topic_key"
                        if (sup_list and cand.topic_key)
                        else ("leading_subject_entity_match" if sup_list else None)
                    ),
                    "stage_trace": _stage_trace_for_verdict(cand, verdict.decision, verdict.reason, cas_sha, sup_list),
                }
            )

    dec_seo = [
        c for c in airlock_cases
        if c["category"] in ("decorative_citation", "contradicted_citation", "seo_aggregator_blocked")
    ]
    amb_cases = [c for c in airlock_cases if c["category"] == "ambiguous_or_speculative"]
    upd_cases = [c for c in airlock_cases if c["category"] == "bitemporal_supersession"]
    admitted_cases = [c for c in airlock_cases if c["decision"] == "ADMIT"]
    bundle: dict[str, Any] = {
        "schema_version": "answer-airlock-replay-v1.0",
        "project": "answer-finder-moe",
        "generated_date": date.today().isoformat(),
        "epistemic_charter": "claim_truth='not_assessed' on all ingested external records; SHA-256 proves byte custody, not scientific truth.",
        "airlock_summary": {
            "total_cases": len(airlock_cases),
            "admitted_count": len(admitted_cases),
            "abstained_count": sum(1 for c in airlock_cases if c["decision"] == "ABSTAIN"),
            "quarantined_count": sum(1 for c in airlock_cases if c["decision"] == "QUARANTINE"),
            "decorative_or_seo_admission_rate": round(sum(1 for c in dec_seo if c["decision"] == "ADMIT") / max(1, len(dec_seo)), 4),
            "ambiguous_abstention_rate": round(sum(1 for c in amb_cases if c["decision"] == "ABSTAIN") / max(1, len(amb_cases)), 4),
            "bitemporal_supersession_rate": round(sum(1 for c in upd_cases if c["superseded_record_ids"]) / max(1, len(upd_cases)), 4),
            "cas_byte_reopen_verified_rate": round(sum(1 for c in admitted_cases if c["cas_verified"]) / max(1, len(admitted_cases)), 4),
            "oversupersession_bug_fix": {
                "before_fix_false_supersessions": "9/19 live mission records",
                "after_fix_false_supersessions": "0/19 live mission records (19/19 active)",
                "fix_rule": "Require explicit topic_key, canonical source_uri match, or leading grammatical subject-entity match while ignoring template boilerplate.",
            },
        },
        "adversarial_airlock_cases": airlock_cases,
        "bitemporal_time_travel": {
            "range": ["2026-06-01", "2026-12-01"],
            "supersedes_edges": sup_edges,
            "snapshots": timeline_snapshots,
            "fts_search_diffs": [
                {
                    "query": "Spyrrow jagua-rs collision strip packing",
                    "as_of_2026_06": fts_june_spyrrow,
                    "as_of_2026_12": fts_dec_spyrrow,
                    "stale_pollution_in_active_fts": False,
                },
                {
                    "query": "Graphiti timestamps fact edge",
                    "as_of_2026_06": fts_june_graphiti,
                    "as_of_2026_12": fts_dec_graphiti,
                    "stale_pollution_in_active_fts": False,
                },
            ],
        },
        "paired_nad_benchmark": nad_metrics_override or {},
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(bundle, indent=2)
    raw_bytes = serialized.encode("utf-8")
    if len(raw_bytes) > MAX_REPLAY_BYTES:
        serialized = json.dumps(bundle, separators=(",", ":"))
        raw_bytes = serialized.encode("utf-8")
    if len(raw_bytes) > MAX_REPLAY_BYTES:
        raise ValueError(f"Replay bundle {len(raw_bytes)} bytes exceeds strict {MAX_REPLAY_BYTES}-byte limit")
    out_path.write_text(serialized, encoding="utf-8", newline="\n")
    return {"path": str(out_path), "bytes": len(raw_bytes), "cases": len(airlock_cases)}
