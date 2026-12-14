"""Day-1 Walking Skeleton wiring M0 -> M1 (live) -> M2 (live) -> pluggable M4/M5 seams."""

from __future__ import annotations

import hashlib
import time
from datetime import datetime, timezone
from typing import Callable, Optional, Sequence

from answer_moe.contracts import (
    AnswerPacket,
    ProvenanceAnchor,
    QuerySpec,
    RoutingPlan,
    ScoutFinding,
    Tier1Card,
    count_json_tokens,
    truncate_to_tokens,
)
from answer_moe.federation import FederatedRetriever
from answer_moe.router.policy import build_routing_plan

ScoutRunner = Callable[[QuerySpec, RoutingPlan, Sequence[Tier1Card]], list[ScoutFinding]]


def _stub_external_scouts(
    spec: QuerySpec,
    plan: RoutingPlan,
    local_cards: Sequence[Tier1Card],
) -> list[ScoutFinding]:
    """Sprint-1 Walking Skeleton stub for M4 (replaced live in Sprint 2 without changing contracts)."""
    return []


def _anchor_from_card(card: Tier1Card) -> ProvenanceAnchor:
    quote = card.summary if len(card.summary) >= 12 else f"{card.title}: {card.summary}"
    if len(quote) < 12:
        quote = (quote + " [local record]").ljust(12, ".")
    digest = hashlib.sha256(f"{card.silo}:{card.record_id}:{quote}".encode("utf-8")).hexdigest()
    return ProvenanceAnchor(
        source_uri=card.source_uri,
        source_sha256=digest,
        verbatim_quote=quote[:600],
        retrieved_at=datetime.now(timezone.utc),
        is_primary_source=True,
    )


class WalkingSkeletonEngine:
    """End-to-end live Answer-Finder pipeline exercising frozen contracts across every seam."""

    def __init__(
        self,
        retriever: Optional[FederatedRetriever] = None,
        scout_runner: Optional[ScoutRunner] = None,
        *,
        live_external: bool = False,
    ) -> None:
        self.retriever = retriever or FederatedRetriever()
        if scout_runner is not None:
            self.scout_runner = scout_runner
        elif live_external:
            from answer_moe.scouts import ExternalMoEScoutPool

            self.scout_runner = ExternalMoEScoutPool()
        else:
            self.scout_runner = _stub_external_scouts
        self._tabu_gate = self.retriever.tabu_gate()
        self.last_external_findings: list[ScoutFinding] = []

    def ask(self, spec: QuerySpec, *, use_ppr: bool = False) -> AnswerPacket:
        t0 = time.perf_counter()

        # 1. Stage 0: Always query all federated local silos FIRST (<50 ms)
        fed = self.retriever.search(spec.question, limit=8, use_ppr=use_ppr)
        local_cards = fed.cards

        # 2. M2: Static task-class routing + circuit-breaker check
        plan = build_routing_plan(spec, local_cards)
        plan_check = self._tabu_gate.check_routing_plan(plan)
        if not plan_check.passed:
            raise RuntimeError(f"RoutingPlan vetoed by TabuGate: {plan_check.violations}")

        # 3. Optional Stage 1: Read-parallel external scout seam (stubbed in Sprint 1, live in Sprint 2)
        external_findings: list[ScoutFinding] = []
        tabu_dropped: list[str] = []
        if not plan.local_sufficient and plan.experts_to_run:
            for finding in self.scout_runner(spec, plan, local_cards):
                f_tabu = self._tabu_gate.check_text(f"{finding.statement}\n{finding.provenance.verbatim_quote}")
                if not f_tabu.passed:
                    ids = ", ".join(v["tabu_id"] for v in f_tabu.violations)
                    tabu_dropped.append(f"Quarantined external finding '{finding.title[:48]}' via TabuGate ({ids}).")
                else:
                    external_findings.append(finding)
        self.last_external_findings = list(external_findings)

        # 4. Assemble structured, token-bounded AnswerPacket (<= spec.max_tokens)
        q_tabu = self._tabu_gate.check_text(spec.question)
        tabu_warnings = [f"[{v['tabu_id']}] {v['name']}: {v['guardrail']}" for v in q_tabu.violations]
        for w in self._tabu_gate.relevant_warnings(spec.question, limit=4):
            if w not in tabu_warnings:
                tabu_warnings.append(w)
        local_hits_used = [f"{c.silo}:{c.record_id}" for c in local_cards[:6]]

        people_repos: list[dict[str, str]] = []
        for c in local_cards:
            if c.record_type in ("PERSON_PROFILE", "REPO_CARD"):
                people_repos.append({"id": c.record_id, "name": c.title, "uri": c.source_uri})
        for f in external_findings:
            if f.record_type in ("PERSON_PROFILE", "REPO_CARD"):
                people_repos.append(
                    {
                        "id": f.title[:48],
                        "name": f.title,
                        "uri": f.provenance.source_uri,
                        "license": f.license_type,
                        "verdict": f.borrow_verdict,
                    }
                )

        skeptic_caveats: list[str] = list(tabu_dropped)
        if not q_tabu.passed:
            ids = ", ".join(v["tabu_id"] for v in q_tabu.violations)
            skeptic_caveats.append(f"Inbound query matched blocked TabuGate pattern(s): {ids}; follow guardrails.")
        # Prioritize dedicated skeptic_falsifier caveats first
        for f in sorted(external_findings, key=lambda x: 0 if x.expert_name == "skeptic_falsifier" else 1):
            for c in f.caveats:
                if c not in skeptic_caveats:
                    skeptic_caveats.append(c)
        if plan.experts_to_run and not skeptic_caveats:
            skeptic_caveats.append(
                f"External escalation ({', '.join(plan.experts_to_run)}) returned zero external caveats; "
                "external claims remain UNKNOWN until M5 entailment airlock verifies primary sources."
            )
        if any(c.epistemic_state == "SUPERSEDED" for c in local_cards[:5]):
            skeptic_caveats.append("Matched local record is SUPERSEDED/RETRACTED; do not rely on it without verifying newer evidence.")
        elif any(c.stale for c in local_cards[:4]):
            skeptic_caveats.append("One or more matched local records are stale past TTL or retracted; re-verify before acting.")

        summary_parts: list[str] = []
        if local_cards:
            for c in local_cards[:4]:
                summary_parts.append(f"[{c.silo}/{c.record_id}] {c.title}: {c.summary}")
        if external_findings:
            for f in external_findings[:4]:
                summary_parts.append(f"[{f.expert_name}/{f.borrow_verdict}] {f.title}: {f.statement}")
        if not summary_parts:
            summary_parts.append("UNKNOWN locally: zero verified local matches found across federated silos.")

        answer_summary = " | ".join(summary_parts)
        if plan.local_sufficient:
            next_experiment = "Local inventory satisfied the query; verify cited local receipts before write actions."
        elif external_findings:
            next_experiment = (
                f"Pass top {min(5, len(external_findings))} live external findings through M5 Claimify + "
                f"Apache-2.0 entailment airlock before admitting to living_inventory.db."
            )
        else:
            next_experiment = (
                f"Execute live external scouts ({', '.join(plan.experts_to_run)}) under local model '{plan.local_model}' "
                "and pass findings through M5 entailment airlock gate."
            )

        ext_web_anchors = [f.provenance for f in external_findings if f.provenance.source_uri.startswith("https://")]
        ext_other_anchors = [f.provenance for f in external_findings if not f.provenance.source_uri.startswith("https://")]
        local_anchors = [_anchor_from_card(c) for c in local_cards[:2]]
        anchors = (ext_web_anchors[:3] + local_anchors + ext_other_anchors[:1])[:4] if external_findings else [_anchor_from_card(c) for c in local_cards[:3]]

        elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
        return self._pack_within_budget(
            spec=spec,
            plan=plan,
            local_hits_used=local_hits_used,
            answer_summary=answer_summary,
            people_repos=people_repos[:5],
            skeptic_caveats=skeptic_caveats[:4],
            tabu_warnings=tabu_warnings[:4],
            next_experiment=next_experiment,
            anchors=anchors[:4],
            elapsed_ms=elapsed_ms,
        )

    def _pack_within_budget(
        self,
        *,
        spec: QuerySpec,
        plan: RoutingPlan,
        local_hits_used: list[str],
        answer_summary: str,
        people_repos: list[dict[str, str]],
        skeptic_caveats: list[str],
        tabu_warnings: list[str],
        next_experiment: str,
        anchors: list[ProvenanceAnchor],
        elapsed_ms: float,
    ) -> AnswerPacket:
        """Deterministically shrink summary/anchors if needed so AnswerPacket NEVER exceeds budget."""
        budget = plan.max_output_tokens
        cur_summary = answer_summary
        cur_anchors = list(anchors)
        cur_people = list(people_repos)
        cur_tabus = list(tabu_warnings)
        cur_caveats = list(skeptic_caveats)
        cur_hits = list(local_hits_used)

        for summary_cap in (420, 260, 140, 80, 40, 20):
            cur_summary = truncate_to_tokens(answer_summary, summary_cap) or "UNKNOWN."
            payload = {
                "question": spec.question,
                "routing_plan": plan.model_dump(mode="json"),
                "local_hits_used": cur_hits,
                "answer_summary": cur_summary,
                "people_and_repos_to_borrow": cur_people,
                "skeptic_caveats": cur_caveats,
                "active_tabu_warnings": cur_tabus,
                "recommended_next_experiment": next_experiment,
                "provenance_anchors": [a.model_dump(mode="json") for a in cur_anchors],
                "claim_truth": "not_assessed",
                "elapsed_ms": elapsed_ms,
            }
            toks = count_json_tokens(payload)
            if toks <= budget:
                return AnswerPacket(
                    question=spec.question,
                    routing_plan=plan,
                    local_hits_used=cur_hits,
                    answer_summary=cur_summary,
                    people_and_repos_to_borrow=cur_people,
                    skeptic_caveats=cur_caveats,
                    active_tabu_warnings=cur_tabus,
                    recommended_next_experiment=next_experiment,
                    provenance_anchors=cur_anchors,
                    claim_truth="not_assessed",
                    elapsed_ms=elapsed_ms,
                    token_count=toks,
                )
            # Shed secondary lists progressively so tight budgets succeed without losing mandatory skeptic caveats
            if len(cur_anchors) > 2:
                cur_anchors = cur_anchors[:2]
            elif len(cur_people) > 2:
                cur_people = cur_people[:2]
            elif len(cur_anchors) > 1:
                cur_anchors = cur_anchors[:1]
            elif cur_people:
                cur_people = []
            elif len(cur_tabus) > 1:
                cur_tabus = cur_tabus[:1]
            elif len(cur_hits) > 3:
                cur_hits = cur_hits[:3]
            elif budget <= 700 and len(cur_caveats) > 1:
                cur_caveats = cur_caveats[:1]
            if budget <= 700 and cur_anchors and len(cur_anchors[0].verbatim_quote) > 120:
                cur_anchors = [cur_anchors[0].model_copy(update={"verbatim_quote": cur_anchors[0].verbatim_quote[:120]})]

        raise ValueError(f"Unable to pack AnswerPacket within strict budget {budget}")
