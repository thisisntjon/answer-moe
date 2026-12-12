"""30-case static task-class router and effort-scaling guardrail tests (M2)."""

from __future__ import annotations

import pytest

from answer_moe.contracts import QuerySpec, Tier1Card
from answer_moe.federation.adapters import make_tier1_card
from answer_moe.router import build_routing_plan, classify_task


def _card(
    rid: str,
    title: str,
    summary: str,
    *,
    silo: str = "living_inventory",
    score: float = 1.1,
    stale: bool = False,
    epistemic: str = "REPORTED",
) -> Tier1Card:
    return make_tier1_card(
        record_id=rid,
        silo=silo,  # type: ignore[arg-type]
        record_type="CLAIM",
        title=title,
        summary=summary,
        score=score,
        source_uri=f"local://{silo}/{rid}",
        epistemic_state=epistemic,  # type: ignore[arg-type]
        stale=stale,
    )


CLASSIFICATION_CASES: list[tuple[str, bool, str]] = [
    ("What tabu rules govern multi-agent writing?", True, "LOCAL_ONLY"),
    ("Check Fort Knox retraction ledger", True, "LOCAL_ONLY"),
    ("Inspect TheLibrary FlashAttention cards", True, "LOCAL_ONLY"),
    ("What do we already have in rsi_knowledge?", True, "LOCAL_ONLY"),
    ("Look up our local inventory for embeddings", True, "LOCAL_ONLY"),
    ("Anything at all with external disabled", False, "LOCAL_ONLY"),
    ("Who is working on local sparse MoE inference in 2026?", True, "DEEP_PEOPLE_AND_REPO_HUNT"),
    ("Find smart people building bi-temporal knowledge graphs", True, "DEEP_PEOPLE_AND_REPO_HUNT"),
    ("Compare top open-source deep research repos", True, "DEEP_PEOPLE_AND_REPO_HUNT"),
    ("Latest 2026 SOTA rerankers on GitHub", True, "DEEP_PEOPLE_AND_REPO_HUNT"),
    ("Which labs publish citation-locked QA benchmarks?", True, "DEEP_PEOPLE_AND_REPO_HUNT"),
    ("Find open source frameworks we can borrow for PDF spans", True, "DEEP_PEOPLE_AND_REPO_HUNT"),
    ("How should we design our modular assembly architecture?", True, "ARCHITECTURE_DECISION"),
    ("Build vs borrow strategy for local vector retrieval", True, "ARCHITECTURE_DECISION"),
    ("Trade-off between static routing and learned routers", True, "ARCHITECTURE_DECISION"),
    ("Should we use GraphRAG or hybrid SQLite FTS5?", True, "ARCHITECTURE_DECISION"),
    ("Propose a roadmap to combine PaperQA2 and TheLibrary", True, "ARCHITECTURE_DECISION"),
    ("What is the KV cache reduction ratio of MLA?", True, "TARGETED_LOOKUP"),
    ("Explain FlashAttention-2 A100 utilization bounds", True, "TARGETED_LOOKUP"),
    ("What is Chinchilla optimal token-to-parameter ratio?", True, "TARGETED_LOOKUP"),
]


@pytest.mark.parametrize("question,allow_ext,expected_cls", CLASSIFICATION_CASES)
def test_20_static_task_class_cases(question: str, allow_ext: bool, expected_cls: str):
    spec = QuerySpec(question=question, allow_external=allow_ext)
    assert classify_task(spec) == expected_cls


def test_10_sufficiency_and_circuit_breaker_cases():
    # 1. Exact ID match short-circuits locally
    c_exact = [_card("TABU-MOE-01", "Parallel Writer", "Enforce single writer.", score=1.2)]
    p1 = build_routing_plan(QuerySpec(question="Explain TABU-MOE-01 details"), c_exact)
    assert p1.local_sufficient and p1.experts_to_run == [] and p1.max_external_calls == 0

    # 2. Strong targeted local hit short-circuits
    c_target = [_card("C1", "MLA KV Cache Reduction", "MLA achieves 93.3% KV cache reduction.", silo="fort_knox", score=1.1)]
    p2 = build_routing_plan(QuerySpec(question="MLA KV cache reduction ratio"), c_target)
    assert p2.local_sufficient and p2.max_external_calls == 0

    # 3. Empty local hits escalate TARGETED_LOOKUP with mandatory skeptic
    p3 = build_routing_plan(QuerySpec(question="New quantum compiler benchmark"), [])
    assert not p3.local_sufficient
    assert p3.experts_to_run == ["asta_academic", "skeptic_falsifier"]
    assert p3.max_external_calls <= 6

    # 4. Stale local hit + require_fresh forces escalation
    c_stale = [_card("C2", "MLA KV Cache", "MLA KV cache reduction.", stale=True, score=1.5)]
    p4 = build_routing_plan(QuerySpec(question="MLA KV cache reduction", require_fresh=True), c_stale)
    assert not p4.local_sufficient and "skeptic_falsifier" in p4.experts_to_run

    # 5. Contested local hit forces escalation
    c_cont = [_card("C3", "Model Collapse", "Synthetic data causes collapse.", epistemic="CONTESTED", score=1.5)]
    p5 = build_routing_plan(QuerySpec(question="Synthetic data model collapse"), c_cont)
    assert not p5.local_sufficient

    # 6. Deep people/repo hunt with empty local hits deploys bounded 5-expert pool
    p6 = build_routing_plan(QuerySpec(question="Who is working on Rust formal verification in 2026?"), [])
    assert p6.task_class == "DEEP_PEOPLE_AND_REPO_HUNT"
    assert not p6.local_sufficient
    assert len(p6.experts_to_run) == 5 and "skeptic_falsifier" in p6.experts_to_run
    assert p6.local_model == "qwen3:30b-a3b"
    assert p6.max_external_calls <= 25

    # 7. Deep people/repo hunt WITH strong multi-silo fresh local hits short-circuits!
    c_rich = [
        _card("P1", "Zep Graphiti Bi-Temporal", "Bi-temporal memory graphiti knowledge graphs", silo="living_inventory", score=1.2),
        _card("P2", "Hindsight Memory", "Bi-temporal memory knowledge graphs networks", silo="living_inventory", score=1.1),
        _card("P3", "HippoRAG 2", "Knowledge graphs associative memory", silo="the_library", score=1.0),
    ]
    p7 = build_routing_plan(QuerySpec(question="Find smart people building bi-temporal memory knowledge graphs"), c_rich)
    assert p7.local_sufficient and p7.max_external_calls == 0

    # 8. Architecture decision respects allow_frontier=False by default
    p8 = build_routing_plan(QuerySpec(question="How should we design an orbital radar pipeline?"), [])
    assert p8.task_class == "ARCHITECTURE_DECISION"
    assert not p8.allow_frontier_escalation and p8.local_model == "gpt-oss:20b"

    # 9. Architecture decision honors explicit allow_frontier=True
    p9 = build_routing_plan(QuerySpec(question="How should we design an orbital radar pipeline?", allow_frontier=True), [])
    assert p9.allow_frontier_escalation is True

    # 10. LOCAL_ONLY never escalates even with 0 local hits
    p10 = build_routing_plan(QuerySpec(question="Check Fort Knox for unicorn benchmarks"), [])
    assert p10.local_sufficient and p10.experts_to_run == [] and p10.max_external_calls == 0
