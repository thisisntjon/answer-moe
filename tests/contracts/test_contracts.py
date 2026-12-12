"""Frozen M0 contract & adversarial schema rejection tests (READ-ONLY oracle)."""

from __future__ import annotations

from datetime import date, datetime, timezone

import pytest
from pydantic import ValidationError

from answer_moe.contracts import (
    ANSWER_PACKET_MAX_TOKENS,
    CANONICAL_TABU_MOE_RULES,
    TIER1_MAX_TOKENS,
    AnswerPacket,
    PersonProfile,
    ProvenanceAnchor,
    QuerySpec,
    RoutingPlan,
    TabuGate,
    Tier1Card,
    VerifiedRecord,
    count_json_tokens,
    count_tokens,
    truncate_to_tokens,
)

VALID_SHA = "a" * 64


def _valid_anchor(uri: str = "https://arxiv.org/abs/2503.13657") -> ProvenanceAnchor:
    return ProvenanceAnchor(
        source_uri=uri,
        source_sha256=VALID_SHA,
        verbatim_quote="Overall MAS task failure rates span 41.0% up to 86.7% across frameworks.",
        retrieved_at=datetime(2026, 12, 10, tzinfo=timezone.utc),
    )


def test_canonical_tabu_rules_complete():
    assert len(CANONICAL_TABU_MOE_RULES) == 10
    ids = [r.tabu_id for r in CANONICAL_TABU_MOE_RULES]
    assert ids == [f"TABU-MOE-{i:02d}" for i in range(1, 11)]


def test_provenance_blocks_seo_aggregators_and_bad_hashes():
    with pytest.raises(ValidationError, match="SEO/aggregator"):
        _valid_anchor("https://medium.com/ai-blog/fake-summary")
    with pytest.raises(ValidationError, match="SEO/aggregator"):
        _valid_anchor("https://www.geeksforgeeks.org/rag-tutorial")
    with pytest.raises(ValidationError, match="64-char"):
        ProvenanceAnchor(
            source_uri="https://arxiv.org/abs/2503.13657",
            source_sha256="not-a-sha256",
            verbatim_quote="A sufficiently long verbatim quote from primary literature.",
        )
    with pytest.raises(ValidationError):
        ProvenanceAnchor(
            source_uri="https://arxiv.org/abs/2503.13657",
            source_sha256=VALID_SHA,
            verbatim_quote="too short",
        )


def test_provenance_allows_local_and_primary_uris():
    a1 = _valid_anchor("https://github.com/allenai/asta-theorizer")
    a2 = _valid_anchor("local://the_library/FND-GEN-2013-DEEP-Q-NETWORK-DQN")
    a3 = _valid_anchor("cas://sha256/ab/cd")
    assert a1.is_primary_source and a2.source_uri.startswith("local://") and a3.source_uri.startswith("cas://")


def test_tier1_card_enforces_150_token_cap_and_non_claiming():
    card_payload = dict(
        record_id="TEST-01",
        silo="the_library",
        record_type="CARD",
        title="FlashAttention-2 Bounds",
        summary="Empirical attention FLOPs utilization between 50% and 73% on A100.",
        score=0.95,
        source_uri="local://the_library/TEST-01",
    )
    toks = count_json_tokens(card_payload)
    card = Tier1Card(**card_payload, token_count=toks)
    assert card.claim_truth == "not_assessed"
    assert card.token_count <= TIER1_MAX_TOKENS

    # Reject truth declaration override
    with pytest.raises(ValidationError):
        Tier1Card(**card_payload, claim_truth="true", token_count=toks)  # type: ignore[arg-type]

    # Reject silent extra fields (contract drift)
    with pytest.raises(ValidationError):
        Tier1Card(**card_payload, token_count=toks, rogue_field="drift")  # type: ignore[call-arg]

    # Reject over-150-token payload
    bloated = dict(card_payload, summary="word " * 140)
    with pytest.raises(ValidationError):
        Tier1Card(**bloated, token_count=149)


def test_verified_record_bitemporal_and_supersession_invariants():
    rec = VerifiedRecord(
        record_id="REC-001",
        record_type="CLAIM",
        memory_network="WORLD",
        statement="MAST reports 41.0% to 86.7% multi-agent failure rates across 7 frameworks.",
        scope="Evaluated on 1,600+ annotated traces across 7 open MAS frameworks (2025).",
        falsifier="Independent replication across same benchmarks showing <20% failure without guardrails.",
        entailment_verdict="ENTAILED",
        provenance=_valid_anchor(),
        valid_at=date(2025, 3, 1),
        ttl_days=180,
    )
    assert rec.claim_truth == "not_assessed"

    with pytest.raises(ValidationError, match="invalid_at cannot precede valid_at"):
        VerifiedRecord(
            **{**rec.model_dump(), "invalid_at": date(2024, 1, 1)}
        )

    with pytest.raises(ValidationError, match="superseded_by"):
        VerifiedRecord(
            **{**rec.model_dump(), "epistemic_state": "SUPERSEDED", "superseded_by": None}
        )


def test_routing_plan_enforces_tabu_circuit_breakers():
    # Local sufficient forbids external experts
    with pytest.raises(ValidationError, match="TABU-MOE-02"):
        RoutingPlan(
            task_class="LOCAL_ONLY",
            local_sufficient=True,
            experts_to_run=["asta_academic", "skeptic_falsifier"],
            max_experts=2,
            max_external_calls=5,
            rationale="Invalid contradictory local_sufficient plan.",
        )

    # External experts require skeptic_falsifier
    with pytest.raises(ValidationError, match="TABU-MOE-03"):
        RoutingPlan(
            task_class="DEEP_PEOPLE_AND_REPO_HUNT",
            local_sufficient=False,
            experts_to_run=["asta_academic", "github_code"],
            max_experts=3,
            max_external_calls=10,
            rationale="Missing skeptic seat.",
        )

    # Exceeding max_external_calls > 25 blocked
    with pytest.raises(ValidationError):
        RoutingPlan(
            task_class="DEEP_PEOPLE_AND_REPO_HUNT",
            local_sufficient=False,
            experts_to_run=["asta_academic", "skeptic_falsifier"],
            max_experts=2,
            max_external_calls=50,
            rationale="Runaway external calls.",
        )


def test_answer_packet_requires_skeptic_caveats_when_external_and_respects_budget():
    plan_ext = RoutingPlan(
        task_class="TARGETED_LOOKUP",
        local_sufficient=False,
        experts_to_run=["asta_academic", "skeptic_falsifier"],
        max_experts=2,
        max_external_calls=6,
        rationale="Need fresh literature check with skeptic.",
    )
    with pytest.raises(ValidationError, match="skeptic_caveats"):
        AnswerPacket(
            question="Who built Graphiti?",
            routing_plan=plan_ext,
            answer_summary="Zep AI built Graphiti.",
            recommended_next_experiment="Inspect bi-temporal edge schema.",
            elapsed_ms=12.0,
            token_count=200,
        )

    plan_local = RoutingPlan(
        task_class="LOCAL_ONLY",
        local_sufficient=True,
        experts_to_run=[],
        max_experts=0,
        max_external_calls=0,
        rationale="Answered locally.",
    )
    raw = dict(
        question="What is TABU-MOE-01?",
        routing_plan=plan_local,
        local_hits_used=["TABU-MOE-01"],
        answer_summary="Enforce Read-Parallel / Write-Single-Threaded architecture.",
        skeptic_caveats=[],
        active_tabu_warnings=["[TABU-MOE-01] PARALLEL_WRITER_COLLISION"],
        recommended_next_experiment="Run tests/integration/test_walking_skeleton.py.",
        provenance_anchors=[_valid_anchor("local://living_inventory/TABU-MOE-01")],
        elapsed_ms=8.5,
    )
    toks = count_json_tokens(
        {**raw, "routing_plan": plan_local.model_dump(mode="json"), "provenance_anchors": [a.model_dump(mode="json") for a in raw["provenance_anchors"]], "claim_truth": "not_assessed", "people_and_repos_to_borrow": []}
    )
    pkt = AnswerPacket(**raw, token_count=toks)
    assert pkt.token_count <= ANSWER_PACKET_MAX_TOKENS


def test_person_profile_and_tabu_gate_and_truncation():
    prof = PersonProfile(
        entity_id="PROF-TEST",
        name="Example Lab",
        pillar="epistemic_memory",
        watch_urls=["https://github.com/example/repo"],
        license="MIT",
        borrow_pattern="Bi-temporal invalidation schema over SQLite.",
        hardware_fit="<1 GB RAM on local SSD",
        target_modules=["M1", "M5"],
        valid_at=date(2026, 1, 1),
        created_at=date(2026, 12, 10),
        ttl_days=90,
    )
    assert prof.claim_truth == "not_assessed"

    gate = TabuGate()
    bad = gate.check_text("Let us run a parallel_writer swarm and set claim_truth = 'true'!")
    assert not bad.passed
    assert {v["tabu_id"] for v in bad.violations} >= {"TABU-MOE-01", "TABU-MOE-05"}

    good = gate.check_text("Run read-only scouts, verify quotes with bespoke-minicheck, write via M5.")
    assert good.passed

    clipped = truncate_to_tokens("alpha beta gamma delta epsilon " * 50, 20)
    assert count_tokens(clipped) <= 20
