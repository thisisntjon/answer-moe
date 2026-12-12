"""LIVE NO-MOCK tests for M4 read-parallel 5-expert external scouts & live E2E integration."""

from __future__ import annotations

import os

import pytest

from answer_moe.contracts import ANSWER_PACKET_MAX_TOKENS, QuerySpec
from answer_moe.router import WalkingSkeletonEngine
from answer_moe.scouts import ExternalMoEScoutPool

pytestmark = pytest.mark.skipif(
    os.environ.get("ANSWER_MOE_RUN_LIVE_SCOUTS") != "1",
    reason="Set ANSWER_MOE_RUN_LIVE_SCOUTS=1 to run live network external scout tests",
)


def test_m4_live_five_expert_scout_pool_question_1():
    """Sprint-2 Exit Gate #2A: Live external hunt for smart people & open-source repos."""
    pool = ExternalMoEScoutPool(timeout_sec=15.0)
    engine = WalkingSkeletonEngine(scout_runner=pool)
    spec = QuerySpec(
        question="Who is working on Rust formal verification tools and open-source Kani Verus repos in 2026?",
        require_fresh=True,
    )
    pkt = engine.ask(spec)

    assert pkt.routing_plan.local_sufficient is False
    assert set(pkt.routing_plan.experts_to_run) == {
        "asta_academic",
        "github_code",
        "people_radar",
        "combinator",
        "skeptic_falsifier",
    }
    assert pool.last_calls_used <= pkt.routing_plan.max_external_calls
    assert pool.last_calls_used >= 2
    assert pkt.claim_truth == "not_assessed"
    assert pkt.token_count <= ANSWER_PACKET_MAX_TOKENS
    assert len(pkt.skeptic_caveats) >= 2, f"Expected >=2 skeptic caveats, got: {pkt.skeptic_caveats}"
    assert pkt.provenance_anchors, "Expected verified primary provenance anchors"
    assert any(a.source_uri.startswith("https://") for a in pkt.provenance_anchors)
    assert pkt.people_and_repos_to_borrow, "Expected discovered people/repos from live scouts"


def test_m4_live_five_expert_scout_pool_question_2_local_combinator():
    """Sprint-2 Exit Gate #2B: Live external hunt that ALSO intersects existing local silos."""
    pool = ExternalMoEScoutPool(timeout_sec=15.0)
    engine = WalkingSkeletonEngine(scout_runner=pool)
    spec = QuerySpec(
        question="Find open-source sqlite-vec and hybrid BM25 local retrieval repos and researchers in 2026",
        require_fresh=True,
    )
    pkt = engine.ask(spec)

    assert pkt.token_count <= ANSWER_PACKET_MAX_TOKENS
    assert pkt.claim_truth == "not_assessed"
    assert pkt.local_hits_used, "Expected Stage-0 local federation hits before/alongside external scouts"
    if not pkt.routing_plan.local_sufficient:
        assert pool.last_calls_used <= pkt.routing_plan.max_external_calls
        assert len(pkt.skeptic_caveats) >= 2
        assert any(a.source_uri.startswith("https://") for a in pkt.provenance_anchors)
