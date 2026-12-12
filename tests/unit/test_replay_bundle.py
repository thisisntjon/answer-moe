"""Contract and privacy verification for the Wave-3 static web replay JSON bundle."""

from __future__ import annotations

import json
import re
from pathlib import Path

from answer_moe.evaluator import DEFAULT_REPLAY_OUT, MAX_REPLAY_BYTES

_FORBIDDEN_HOST_RE = re.compile(r"(?:^|[^A-Za-z])[A-Z]:\\|\\\\[A-Za-z0-9_-]+\\|/Users/|/home/")
_ISO_TIME_RE = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}")


def test_static_replay_bundle_exists_and_meets_size_privacy_and_content_gates() -> None:
    assert DEFAULT_REPLAY_OUT.exists(), f"Missing static replay bundle: {DEFAULT_REPLAY_OUT}"
    raw_text = DEFAULT_REPLAY_OUT.read_text(encoding="utf-8")
    raw_bytes = raw_text.encode("utf-8")

    # 1. Strict size ceiling (<= 120 KB)
    assert len(raw_bytes) <= MAX_REPLAY_BYTES, f"Replay bundle {len(raw_bytes)}B > {MAX_REPLAY_BYTES}B"

    # 2. Zero absolute local host paths or secrets, and date-only timestamps (no HH:MM:SS)
    assert not _FORBIDDEN_HOST_RE.search(raw_text), "Host machine path leaked into public replay bundle!"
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
    for c in cases:
        assert c["claim_truth"] == "not_assessed"
        if c["decision"] == "ADMIT":
            assert c["cas_verified"] is True
            assert c["cas_sha256"] and len(c["cas_sha256"]) == 64

    # 4. Bi-temporal time-travel snapshots (2026-06 to 2026-12) + active-only FTS diffs
    bt = data["bitemporal_time_travel"]
    assert len(bt["snapshots"]) >= 4
    june = next(s for s in bt["snapshots"] if s["as_of"] == "2026-06-01")
    dec = next(s for s in bt["snapshots"] if s["as_of"] == "2026-12-01")
    assert len(june["active_record_ids"]) == 5 and all(r.startswith("AUTH-") for r in june["active_record_ids"])
    assert len(dec["active_record_ids"]) == 5 and all(r.startswith("UPD-") for r in dec["active_record_ids"])
    assert len(dec["superseded_record_ids"]) == 5
    assert len(bt["fts_search_diffs"]) >= 2
    for diff in bt["fts_search_diffs"]:
        assert diff["stale_pollution_in_active_fts"] is False

    # 5. All 5 paired NAD diffs + honest qwen3:4b 0/6 negative finding
    nad = data["paired_nad_benchmark"]
    assert len(nad["tasks"]) == 5
    assert nad["aggregate"]["bare_mean_score"] == 0.375
    assert nad["aggregate"]["gepa_ratchet_moe_mean_score"] >= 0.91
    models = {m["model"]: m for m in nad["local_gbnf_extraction_benchmark"]["models"]}
    assert models["qwen3:4b"]["schema_valid"] == "0/6"
    assert models["qwen3:4b"]["negative_finding"] is not None
