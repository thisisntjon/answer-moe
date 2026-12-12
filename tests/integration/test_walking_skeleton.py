"""LIVE NO-MOCK integration test for Day-1 Walking Skeleton & FastMCP server."""

from __future__ import annotations

import asyncio
import json

from answer_moe.contracts import ANSWER_PACKET_MAX_TOKENS, QuerySpec
from answer_moe.federation import mcp_server
from answer_moe.router import WalkingSkeletonEngine
from answer_moe.router.cli import main as cli_main


def test_live_walking_skeleton_local_exit_gate():
    """Proposal Sprint-1 Exit Gate #3: local Tabu query <100ms, <=1,500 tokens, 0 external calls."""
    engine = WalkingSkeletonEngine()
    pkt = engine.ask(QuerySpec(question="what tabu rules govern multi-agent writing?"))

    assert pkt.routing_plan.local_sufficient is True
    assert pkt.routing_plan.max_external_calls == 0
    assert pkt.routing_plan.experts_to_run == []
    assert pkt.claim_truth == "not_assessed"
    assert pkt.token_count <= ANSWER_PACKET_MAX_TOKENS
    assert pkt.elapsed_ms < 250.0  # Cold process margin; warm < 50ms
    assert any("TABU-MOE-01" in hit for hit in pkt.local_hits_used)
    assert any("TABU-MOE-01" in w for w in pkt.active_tabu_warnings)
    assert pkt.provenance_anchors


def test_live_walking_skeleton_warm_under_100ms_and_tight_budget():
    engine = WalkingSkeletonEngine()
    # Warm query
    _ = engine.ask(QuerySpec(question="what tabu rules govern multi-agent writing?"))
    pkt = engine.ask(QuerySpec(question="what tabu rules govern multi-agent writing?", max_tokens=600))
    assert pkt.elapsed_ms < 100.0, f"Warm local ask took {pkt.elapsed_ms}ms (>=100ms)"
    assert pkt.token_count <= 600


def test_live_walking_skeleton_external_escalation_emits_honest_unknown_caveat():
    engine = WalkingSkeletonEngine()
    pkt = engine.ask(QuerySpec(question="Who is working on quantum-resistant zkSNARK compilers in 2026?"))
    assert pkt.routing_plan.local_sufficient is False
    assert "skeptic_falsifier" in pkt.routing_plan.experts_to_run
    assert pkt.skeptic_caveats, "Mandatory skeptic_caveats missing on external escalation"
    assert any("UNKNOWN" in c for c in pkt.skeptic_caveats)
    assert pkt.token_count <= ANSWER_PACKET_MAX_TOKENS


def test_live_cli_ask_and_health(capsys):
    assert cli_main(["health"]) == 0
    health_out = json.loads(capsys.readouterr().out)
    assert len(health_out) == 4
    assert all(row["available"] for row in health_out)

    assert cli_main(["ask", "what tabu rules govern multi-agent writing?"]) == 0
    pkt_out = json.loads(capsys.readouterr().out)
    assert pkt_out["routing_plan"]["local_sufficient"] is True
    assert pkt_out["token_count"] <= ANSWER_PACKET_MAX_TOKENS


def test_fastmcp_server_registers_and_runs_live_tools():
    tools = asyncio.run(mcp_server.mcp.list_tools())
    names = {t.name for t in tools}
    assert {"federated_search", "silo_health", "list_tracked_people", "check_tabu", "wiki_lookup"} <= names

    health = mcp_server.silo_health()
    assert len(health) == 4 and all(h["available"] for h in health)

    people = mcp_server.list_tracked_people()
    assert len(people) == 15

    res = mcp_server.federated_search("Graphiti bi-temporal memory", limit=5)
    assert res["elapsed_ms"] < 100.0
    assert any(c["silo"] == "living_inventory" for c in res["cards"])
