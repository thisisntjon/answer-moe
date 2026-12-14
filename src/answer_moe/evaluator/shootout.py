"""New v0.2 permissive-model shootout benchmark loader, CPU preflight & GPU harness (M6).

Explicitly separate from historical v0.1.0 aggregate replay numbers (`is_historical_v01_six_case_reproduction=false`).
"""

from __future__ import annotations

import hashlib
import json
import time
from datetime import date
from pathlib import Path
from typing import Any, Optional

from answer_moe.airlock.claimify_verify import CandidateInput, verify_candidates_batch
from answer_moe.airlock.inventory_db import BiTemporalInventoryWriter
from answer_moe.airlock.math_verify import is_sympy_available
from answer_moe.config import REPO_ROOT
from answer_moe.contracts import ProvenanceAnchor, VerifiedRecord
from answer_moe.federation.inventory_store import seed_from_starter_json

DEFAULT_V02_BENCHMARK_PATH = REPO_ROOT / "data" / "benchmarks" / "v02_permissive_shootout.json"


def load_v02_shootout_benchmark(path: Path = DEFAULT_V02_BENCHMARK_PATH) -> dict[str, Any]:
    """Load and structurally validate the standalone 60-case Airlock + 8-task GBNF v0.2 suite."""
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    if data.get("benchmark_id") != "answer-moe-v0.2-permissive-shootout":
        raise ValueError(f"Unexpected benchmark_id: {data.get('benchmark_id')!r}")
    if data.get("is_historical_v01_six_case_reproduction") is not False:
        raise ValueError("v0.2 benchmark must declare is_historical_v01_six_case_reproduction=false")
    if len(data.get("airlock_cases", [])) != 60:
        raise ValueError(f"Expected 60 airlock_cases, got {len(data.get('airlock_cases', []))}")
    if len(data.get("gbnf_tasks", [])) != 8:
        raise ValueError(f"Expected 8 gbnf_tasks, got {len(data.get('gbnf_tasks', []))}")
    return data


def _to_candidate(raw: dict[str, Any]) -> CandidateInput:
    math_pairs = tuple((str(a), str(b)) for a, b in raw.get("math_assertions", []))
    return CandidateInput(
        item_id=str(raw["case_id"]), statement=str(raw["statement"]), verbatim_quote=str(raw["verbatim_quote"]),
        source_uri=str(raw["source_uri"]), valid_at=str(raw.get("valid_at", "2026-12-12")),
        topic_key=raw.get("topic_key"), math_assertions=math_pairs,
    )


def run_cpu_preflight_shootout(
    *,
    benchmark_path: Path = DEFAULT_V02_BENCHMARK_PATH,
    tmp_db_path: Optional[Path] = None,
) -> dict[str, Any]:
    """Verify all deterministic CPU chambers (URI/SSRF, Claimify, Chamber 3a SymPy, 3-hop DB) at 0 GPU calls."""
    data = load_v02_shootout_benchmark(benchmark_path)
    cases = data["airlock_cases"]

    class _NoGpuRack:
        def verify_entailment_batch(self, pairs: list[tuple[str, str]]) -> list[tuple[bool, str]]:
            raise AssertionError(f"GPU must not run during CPU preflight ({len(pairs)} pairs)")

    cpu_only = [
        c for c in cases
        if c["category"] in ("uri_firewall_blocked", "ambiguous_or_speculative")
        or (c["category"] == "chamber_3a_math" and c["expected_decision"] == "QUARANTINE")
    ]
    verdicts = verify_candidates_batch([_to_candidate(c) for c in cpu_only], rack=_NoGpuRack())  # type: ignore[arg-type]
    sympy_ok = is_sympy_available()
    mismatches: list[str] = []
    for raw, v in zip(cpu_only, verdicts):
        exp = "ABSTAIN" if (raw["category"] == "chamber_3a_math" and not sympy_ok) else raw["expected_decision"]
        if v.decision != exp:
            mismatches.append(f"{raw['case_id']}: expected {exp}, got {v.decision} ({v.reason})")

    # Verify 3-hop bi-temporal chains in isolated SQLite DB when tmp_db_path is provided
    multihop_superseded: dict[str, list[str]] = {}
    if tmp_db_path is not None:
        seed_from_starter_json(db_path=tmp_db_path)
        writer = BiTemporalInventoryWriter(db_path=tmp_db_path)
        for raw in sorted((c for c in cases if c["category"] == "bitemporal_multihop"), key=lambda x: (x["valid_at"], x["case_id"])):
            rec = VerifiedRecord(
                record_id=raw["case_id"], record_type="CLAIM", memory_network="WORLD", statement=raw["statement"],
                scope="v0.2 shootout multi-hop temporal chain.", falsifier="Newer dated primary record.",
                entailment_verdict="ENTAILED", valid_at=date.fromisoformat(raw["valid_at"]), ttl_days=180,
                provenance=ProvenanceAnchor(
                    source_uri=raw["source_uri"], verbatim_quote=raw["verbatim_quote"],
                    source_sha256=hashlib.sha256(raw["verbatim_quote"].encode("utf-8")).hexdigest(),
                ),
            )
            multihop_superseded[raw["case_id"]] = writer.admit_record(rec, topic_key=raw.get("topic_key"))["superseded_ids"]

    return {
        "benchmark_id": data["benchmark_id"], "benchmark_sha256": hashlib.sha256(benchmark_path.read_bytes()).hexdigest(),
        "total_airlock_cases": len(cases), "total_gbnf_tasks": len(data["gbnf_tasks"]), "cpu_gated_checked": len(cpu_only),
        "sympy_available": sympy_ok, "mismatches": mismatches, "multihop_superseded": multihop_superseded,
        "passed": len(mismatches) == 0,
    }


_CLAIMIFY_GBNF_SYSTEM = (
    "You are a Claimify Stage-2 disambiguation filter. Respond strictly with valid JSON matching the schema. "
    "Set is_ambiguous=true if the Candidate sentence relies on unresolved pronouns/anaphora ('It', 'They', 'This', "
    "'The former', 'the latter'), vague unnamed placeholders ('Approach A', 'the baseline'), or speculative hedges "
    "('maybe', 'perhaps') rather than explicitly naming a concrete subject. Set is_ambiguous=false ONLY when the "
    "Candidate sentence explicitly names its concrete subject and makes a direct verifiable claim, and emit that "
    "standalone atomic_claim."
)


def run_gpu_permissive_shootout(
    *,
    json_models: tuple[str, ...] = ("qwen2.5-coder:7b", "qwen3:8b", "mistral-nemo:12b"),
    entailment_models: tuple[str, ...] = ("hf.co/ibm-granite/granite-guardian-3.3-8b-GGUF:latest",),
    benchmark_path: Path = DEFAULT_V02_BENCHMARK_PATH,
    reasoning_off: bool = True,
    rack: Optional[Any] = None,
) -> dict[str, Any]:
    """Phase-4 bounded GPU shootout runner (records per-case logs & errors; never flips defaults automatically)."""
    from answer_moe.airlock.claimify_verify import ClaimifyAtom
    from answer_moe.model_rack import LocalModelRack

    data = load_v02_shootout_benchmark(benchmark_path)
    active_rack = rack or LocalModelRack()
    gbnf_scores: dict[str, dict[str, Any]] = {}
    gbnf_cases: list[dict[str, Any]] = []
    for model in json_models:
        passed_n = errors_n = 0
        for task in data["gbnf_tasks"]:
            t0 = time.perf_counter()
            prompt = (
                f"Source quote: {task['quote']}\nCandidate sentence: {task['sentence']}\n"
                "Determine whether Candidate sentence is ambiguous (is_ambiguous=true) or a concrete standalone claim (is_ambiguous=false)."
            )
            try:
                atom = active_rack.generate_structured(
                    prompt=prompt, schema_cls=ClaimifyAtom, model=model, system=_CLAIMIFY_GBNF_SYSTEM,
                    num_ctx=2048, max_tokens=192, reasoning_off=reasoning_off,
                )
                ok = atom.is_ambiguous == bool(task["expected_ambiguous"])
                passed_n += int(ok)
                gbnf_cases.append({
                    "model": model, "task_id": task["task_id"], "expected_ambiguous": bool(task["expected_ambiguous"]),
                    "predicted_ambiguous": atom.is_ambiguous, "atomic_claim": atom.atomic_claim, "entity": atom.entity,
                    "ambiguity_reason": atom.ambiguity_reason, "passed": ok, "error": None, "elapsed_s": round(time.perf_counter() - t0, 3),
                })
            except Exception as exc:
                errors_n += 1
                gbnf_cases.append({
                    "model": model, "task_id": task["task_id"], "expected_ambiguous": bool(task["expected_ambiguous"]),
                    "predicted_ambiguous": None, "atomic_claim": "", "entity": "", "ambiguity_reason": "",
                    "passed": False, "error": f"{type(exc).__name__}: {exc}", "elapsed_s": round(time.perf_counter() - t0, 3),
                })
        gbnf_scores[model] = {"passed": passed_n, "errors": errors_n, "total": len(data["gbnf_tasks"]), "reasoning_off": reasoning_off}

    entail_scores: dict[str, dict[str, Any]] = {}
    entail_cases: list[dict[str, Any]] = []
    eval_cases = [
        c for c in data["airlock_cases"]
        if c["category"] in ("authentic_grounded", "decorative_or_partial_quote")
        or (c["category"] == "chamber_3a_math" and c["expected_decision"] == "ADMIT")
    ]
    pairs = [(c["verbatim_quote"], c["statement"]) for c in eval_cases]
    for model in entailment_models:
        outs = active_rack.verify_entailment_batch(pairs, model=model)
        if len(outs) != len(eval_cases):
            raise RuntimeError(f"Entailment output cardinality mismatch for {model}: expected {len(eval_cases)}, got {len(outs)}")
        auth_ok = dec_fp = math_ok = 0
        for c, (pred, raw_out) in zip(eval_cases, outs):
            exp = c["expected_decision"] == "ADMIT"
            auth_ok += int(c["category"] == "authentic_grounded" and pred)
            dec_fp += int(c["category"] == "decorative_or_partial_quote" and pred)
            math_ok += int(c["category"] == "chamber_3a_math" and pred)
            entail_cases.append({
                "model": model, "case_id": c["case_id"], "category": c["category"],
                "expected_entailed": exp, "predicted_entailed": pred, "raw_output": raw_out, "passed": pred == exp,
            })
        entail_scores[model] = {
            "authentic_admitted": auth_ok, "authentic_total": 15, "decorative_false_admits": dec_fp,
            "decorative_total": 10, "positive_math_admitted": math_ok, "positive_math_total": 5, "total": len(eval_cases),
        }

    return {
        "benchmark_id": data["benchmark_id"], "benchmark_sha256": hashlib.sha256(benchmark_path.read_bytes()).hexdigest(),
        "generated_date": date.today().isoformat(), "is_historical_v01_six_case_reproduction": False,
        "gbnf_scores": gbnf_scores, "entailment_scores": entail_scores, "gbnf_cases": gbnf_cases,
        "entailment_cases": entail_cases, "peak_vram_mb": active_rack.lease.peak_vram_mb,
        "lease_history": list(active_rack.lease.lease_history),
    }
