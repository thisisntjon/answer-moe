"""Read-parallel 5-expert external scout orchestrator with Markovian state folding (M4)."""

from __future__ import annotations

import asyncio
from typing import Sequence

from answer_moe.contracts import QuerySpec, RoutingPlan, ScoutFinding, Tier1Card
from answer_moe.scouts.asta_academic import run_asta_academic
from answer_moe.scouts.combinator import run_combinator
from answer_moe.scouts.common import CallBudget, make_async_client
from answer_moe.scouts.github_code import run_github_code
from answer_moe.scouts.people_radar import run_people_radar
from answer_moe.scouts.skeptic_falsifier import run_skeptic_falsifier


def _fold_markovian(findings: Sequence[ScoutFinding], *, max_items: int = 12) -> list[ScoutFinding]:
    """IterResearch-style compact state folding: deduplicate by URI/title & bound total findings."""
    seen_uris: set[str] = set()
    folded: list[ScoutFinding] = []
    # Guarantee skeptic & combinator findings are preserved first
    priority = [f for f in findings if f.expert_name in ("skeptic_falsifier", "combinator")]
    others = [f for f in findings if f.expert_name not in ("skeptic_falsifier", "combinator")]

    for f in others + priority:
        key = f.provenance.source_uri.lower().rstrip("/")
        if key in seen_uris and f.expert_name not in ("skeptic_falsifier", "combinator"):
            continue
        seen_uris.add(key)
        folded.append(f)

    # Keep top non-skeptic plus mandatory skeptic/combinator within cap
    if len(folded) <= max_items:
        return folded
    kept_priority = [f for f in folded if f.expert_name in ("skeptic_falsifier", "combinator")][:4]
    kept_others = [f for f in folded if f.expert_name not in ("skeptic_falsifier", "combinator")][: max_items - len(kept_priority)]
    return kept_others + kept_priority


class ExternalMoEScoutPool:
    """Strictly read-only parallel external MoE scout pool obeying RoutingPlan circuit breakers."""

    def __init__(self, *, timeout_sec: float = 12.0) -> None:
        self.timeout_sec = timeout_sec
        self.last_calls_used: int = 0

    async def run_async(
        self,
        spec: QuerySpec,
        plan: RoutingPlan,
        local_cards: Sequence[Tier1Card],
    ) -> list[ScoutFinding]:
        if plan.local_sufficient or not plan.experts_to_run or plan.max_external_calls <= 0:
            self.last_calls_used = 0
            return []

        budget = CallBudget(plan.max_external_calls)
        experts = set(plan.experts_to_run)
        async with make_async_client(timeout_sec=self.timeout_sec) as client:
            # Phase 1: Read-parallel primary discovery fan-out (strictly read-only, TABU-MOE-01)
            tasks = []
            if "asta_academic" in experts:
                tasks.append(run_asta_academic(spec.question, client, budget, limit=4))
            if "github_code" in experts:
                tasks.append(run_github_code(spec.question, client, budget, limit=4))
            if "people_radar" in experts:
                tasks.append(run_people_radar(spec.question, client, budget, limit=4))

            raw_results = await asyncio.gather(*tasks, return_exceptions=True)
            primary_findings: list[ScoutFinding] = []
            for res in raw_results:
                if isinstance(res, list):
                    primary_findings.extend(res)

            # Phase 2: Mandatory Skeptic/Falsifier adversarial audit over gathered leads (TABU-MOE-03)
            skeptic_findings: list[ScoutFinding] = []
            if "skeptic_falsifier" in experts:
                skeptic_findings = await run_skeptic_falsifier(
                    spec.question, primary_findings, client, budget, limit=3
                )

        self.last_calls_used = budget.used
        combined = primary_findings + skeptic_findings

        # Phase 3: Local-vs-external Combinator diffing & Markovian folding (TABU-MOE-06)
        if "combinator" in experts:
            combined, receipts = run_combinator(spec.question, local_cards, combined)
            combined.extend(receipts)

        return _fold_markovian(combined, max_items=12)

    def __call__(
        self,
        spec: QuerySpec,
        plan: RoutingPlan,
        local_cards: Sequence[Tier1Card],
    ) -> list[ScoutFinding]:
        """Synchronous ScoutRunner seam matching WalkingSkeletonEngine."""
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None
        if loop and loop.is_running():
            # Avoid nested event-loop crash if called from inside an async host (e.g. FastMCP)
            import concurrent.futures

            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                return pool.submit(asyncio.run, self.run_async(spec, plan, local_cards)).result()
        return asyncio.run(self.run_async(spec, plan, local_cards))
