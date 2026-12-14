"""Contract and privacy verification for the Wave-3 static web replay JSON bundle."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

from answer_moe.evaluator import DEFAULT_REPLAY_OUT, MAX_REPLAY_BYTES

_FORBIDDEN_HOST_RE = re.compile(r"(?:^|[^A-Za-z])[A-Za-z]:[/\\]|\\\\[A-Za-z0-9_-]+\\|/Users/|/home/")
_FORBIDDEN_SECRET_RE = re.compile(
    r"ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|sk-[A-Za-z0-9]{16,}|"
    r"AKIA[0-9A-Z]{16}|-----BEGIN [A-Z ]*PRIVATE KEY-----|Bearer\s+[A-Za-z0-9._-]{16,}"
)
_ISO_TIME_RE = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}")


def test_static_replay_bundle_exists_and_meets_size_privacy_and_content_gates() -> None:
    assert DEFAULT_REPLAY_OUT.exists(), f"Missing static replay bundle: {DEFAULT_REPLAY_OUT}"
    raw_text = DEFAULT_REPLAY_OUT.read_text(encoding="utf-8")
    raw_bytes = raw_text.encode("utf-8")

    # 1. Strict size ceiling (<= 120 KB)
    assert len(raw_bytes) <= MAX_REPLAY_BYTES, f"Replay bundle {len(raw_bytes)}B > {MAX_REPLAY_BYTES}B"

    # 2. Zero absolute local host paths or secrets, and date-only timestamps (no HH:MM:SS)
    assert not _FORBIDDEN_HOST_RE.search(raw_text), "Host machine path leaked into public replay bundle!"
    assert not _FORBIDDEN_SECRET_RE.search(raw_text), "Secret token leaked into public replay bundle!"
    assert not _ISO_TIME_RE.search(raw_text), "Non-date-only ISO timestamp found in public replay bundle!"

    data = json.loads(raw_text)
    assert data["schema_version"] == "answer-airlock-replay-v1.0"
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2}", data["generated_date"])

    # 3. All 20 Adversarial Airlock cases with exact expected verdict counts & CAS SHA-256 verification
    cases = data["adversarial_airlock_cases"]
    assert len(cases) == 20
    decisions = [c["decision"] for c in cases]
    assert decisions.count("ADMIT") == 10
    assert decisions.count("ABSTAIN") == 5
    assert decisions.count("QUARANTINE") == 5
    summary = data["airlock_summary"]
    assert summary["total_cases"] == len(cases)
    assert summary["admitted_count"] == decisions.count("ADMIT")
    assert summary["abstained_count"] == decisions.count("ABSTAIN")
    assert summary["quarantined_count"] == decisions.count("QUARANTINE")
    dec_seo = [
        c for c in cases
        if c["category"] in ("decorative_citation", "contradicted_citation", "seo_aggregator_blocked")
    ]
    amb_cases = [c for c in cases if c["category"] == "ambiguous_or_speculative"]
    upd_cases = [c for c in cases if c["category"] == "bitemporal_supersession"]
    assert summary["decorative_or_seo_admission_rate"] == sum(1 for c in dec_seo if c["decision"] == "ADMIT") / len(dec_seo)
    assert summary["ambiguous_abstention_rate"] == sum(1 for c in amb_cases if c["decision"] == "ABSTAIN") / len(amb_cases)
    assert summary["bitemporal_supersession_rate"] == sum(1 for c in upd_cases if c["superseded_record_ids"]) / len(upd_cases)
    admitted_cases = [c for c in cases if c["decision"] == "ADMIT"]
    assert summary["cas_byte_reopen_verified_rate"] == sum(1 for c in admitted_cases if c["cas_verified"]) / len(admitted_cases)
    for c in cases:
        assert c["claim_truth"] == "not_assessed"
        if c["decision"] == "ADMIT":
            assert c["cas_verified"] is True
            assert c["cas_sha256"] and len(c["cas_sha256"]) == 64
            expected_sha = hashlib.sha256(c["verbatim_quote"].encode("utf-8")).hexdigest()
            assert c["cas_sha256"] == expected_sha, f"CAS SHA-256 mismatch for {c['case_id']}"

    # 4. Bi-temporal time-travel snapshots (2026-06 to 2026-12) + active-only FTS diffs
    bt = data["bitemporal_time_travel"]
    assert len(bt["snapshots"]) >= 4
    june = next(s for s in bt["snapshots"] if s["as_of"] == "2026-06-01")
    dec = next(s for s in bt["snapshots"] if s["as_of"] == "2026-12-01")
    assert len(june["active_record_ids"]) == 5 and all(r.startswith("AUTH-") for r in june["active_record_ids"])
    assert len(dec["active_record_ids"]) == 5 and all(r.startswith("UPD-") for r in dec["active_record_ids"])
    assert len(dec["superseded_record_ids"]) == 5
    edge_targets = {e["target_id"] for e in bt["supersedes_edges"]}
    assert edge_targets == set(dec["superseded_record_ids"])
    assert len(bt["fts_search_diffs"]) >= 2
    for diff in bt["fts_search_diffs"]:
        assert diff["stale_pollution_in_active_fts"] is False

    # 5. All 5 paired NAD diffs + honest qwen3:4b 0/6 negative finding
    nad = data["paired_nad_benchmark"]
    assert len(nad["tasks"]) == 5
    bare_mean = round(sum(t["bare_score"] for t in nad["tasks"]) / len(nad["tasks"]), 4)
    gepa_mean = round(sum(t["moe_score"] for t in nad["tasks"]) / len(nad["tasks"]), 4)
    assert abs(nad["aggregate"]["bare_mean_score"] - bare_mean) <= 1e-3
    assert abs(nad["aggregate"]["gepa_ratchet_moe_mean_score"] - gepa_mean) <= 1e-3
    assert nad["aggregate"]["bare_mean_score"] == 0.375
    assert nad["aggregate"]["gepa_ratchet_moe_mean_score"] >= 0.91
    models = {m["model"]: m for m in nad["local_gbnf_extraction_benchmark"]["models"]}
    assert models["qwen3:4b"]["schema_valid"] == "0/6"
    assert models["qwen3:4b"]["negative_finding"] is not None
