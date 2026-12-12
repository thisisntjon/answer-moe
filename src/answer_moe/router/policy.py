"""Static task-class router and effort-scaling circuit breakers (M2, TABU-MOE-02/03)."""

from __future__ import annotations

import re
from typing import Sequence

from answer_moe.contracts import ExpertName, QuerySpec, RoutingPlan, TaskClass, Tier1Card
from answer_moe.federation.adapters import query_terms

_LOCAL_HINTS = (
    "tabu", "tabu-moe", "fort knox", "thelibrary", "the library", "rsi_knowledge",
    "local silo", "what do we already have", "our inventory", "our local",
)
_PEOPLE_REPO_HINTS = (
    "who is working", "smart people", "researchers", "labs", "github", "repo", "repos",
    "open source", "open-source", "libraries", "frameworks", "2026", "latest", "frontier",
    "state of the art", "sota", "borrow", "watchlist",
)
_ARCH_HINTS = (
    "architecture", "design", "strategy", "roadmap", "trade-off", "tradeoff",
    "build vs", "combine", "proposal", "should we use", "how should we build",
)


def classify_task(spec: QuerySpec) -> TaskClass:
    """Deterministic static task-class classifier (no black-box dynamic router)."""
    if spec.task_class_hint is not None:
        return spec.task_class_hint
    if not spec.allow_external:
        return "LOCAL_ONLY"

    low = spec.question.lower()
    if any(h in low for h in ("tabu", "tabu-moe")):
        return "LOCAL_ONLY"
    if any(h in low for h in _ARCH_HINTS):
        return "ARCHITECTURE_DECISION"
    if any(h in low for h in _LOCAL_HINTS):
        return "LOCAL_ONLY"
    if any(h in low for h in _PEOPLE_REPO_HINTS):
        return "DEEP_PEOPLE_AND_REPO_HUNT"
    return "TARGETED_LOOKUP"


def _term_coverage(question: str, cards: Sequence[Tier1Card]) -> float:
    terms = query_terms(question)
    if not terms or not cards:
        return 0.0
    combined = " ".join(f"{c.record_id} {c.title} {c.summary}" for c in cards[:4]).lower()
    matched = sum(1 for t in terms if t in combined)
    return matched / len(terms)


def evaluate_local_sufficiency(
    spec: QuerySpec,
    task_class: TaskClass,
    local_cards: Sequence[Tier1Card],
) -> tuple[bool, str]:
    """Decide whether local federated silos already answer the query cleanly."""
    if not spec.allow_external or task_class == "LOCAL_ONLY":
        return True, "Local-only policy enforced; zero external calls permitted."

    fresh_cards = [c for c in local_cards if not c.stale and c.epistemic_state not in ("CONTESTED", "SUPERSEDED")]
    if not fresh_cards:
        return False, "No fresh, uncontested local records matched; escalating to external scouts."

    if spec.require_fresh and any(c.stale for c in local_cards[:3]):
        return False, "Top local records are stale past TTL and require_fresh=True; escalating."

    coverage = _term_coverage(spec.question, fresh_cards)
    top_score = fresh_cards[0].score
    exact_id_hit = any(
        re.search(re.escape(c.record_id.lower()), spec.question.lower()) for c in fresh_cards[:3]
    )

    if exact_id_hit:
        return True, f"Exact local record ID match ({fresh_cards[0].record_id}); early exit."

    if task_class == "TARGETED_LOOKUP":
        if coverage >= 0.50 and top_score >= 0.85:
            return True, f"High local coverage ({coverage:.0%}, score={top_score:.2f}); early exit."
        return False, f"Insufficient local coverage ({coverage:.0%}, score={top_score:.2f}) for targeted lookup."

    # For people/repo hunts and architecture decisions, require broader fresh local backing
    silos_hit = {c.silo for c in fresh_cards[:5]}
    if len(fresh_cards) >= 3 and coverage >= 0.65 and (len(silos_hit) >= 2 or "living_inventory" in silos_hit):
        return True, f"Strong multi-record local coverage ({len(fresh_cards)} fresh hits, {coverage:.0%}); early exit."

    return False, f"Complex {task_class} requires external verification (local fresh hits={len(fresh_cards)}, coverage={coverage:.0%})."


def build_routing_plan(spec: QuerySpec, local_cards: Sequence[Tier1Card]) -> RoutingPlan:
    """Emit a validated static RoutingPlan enforcing TABU-MOE-02/03 circuit breakers."""
    task_class = classify_task(spec)
    local_ok, reason = evaluate_local_sufficiency(spec, task_class, local_cards)

    if local_ok:
        return RoutingPlan(
            task_class=task_class,
            local_sufficient=True,
            experts_to_run=[],
            max_experts=0,
            max_external_calls=0,
            max_turns=1,
            max_output_tokens=spec.max_tokens,
            local_model="none",
            allow_frontier_escalation=False,
            rationale=reason,
        )

    if task_class == "TARGETED_LOOKUP":
        experts: list[ExpertName] = ["asta_academic", "skeptic_falsifier"]
        return RoutingPlan(
            task_class=task_class,
            local_sufficient=False,
            experts_to_run=experts,
            max_experts=2,
            max_external_calls=6,
            max_turns=2,
            max_output_tokens=spec.max_tokens,
            local_model="qwen3:14b",
            allow_frontier_escalation=False,
            rationale=reason,
        )

    if task_class == "DEEP_PEOPLE_AND_REPO_HUNT":
        experts = ["asta_academic", "github_code", "people_radar", "combinator", "skeptic_falsifier"]
        return RoutingPlan(
            task_class=task_class,
            local_sufficient=False,
            experts_to_run=experts,
            max_experts=5,
            max_external_calls=18,
            max_turns=3,
            max_output_tokens=spec.max_tokens,
            local_model="qwen3:30b-a3b",
            allow_frontier_escalation=spec.allow_frontier,
            rationale=reason,
        )

    # ARCHITECTURE_DECISION
    experts = ["asta_academic", "github_code", "combinator", "skeptic_falsifier"]
    return RoutingPlan(
        task_class=task_class,
        local_sufficient=False,
        experts_to_run=experts,
        max_experts=4,
        max_external_calls=14,
        max_turns=3,
        max_output_tokens=spec.max_tokens,
        local_model="gpt-oss:20b",
        allow_frontier_escalation=spec.allow_frontier,
        rationale=reason,
    )
