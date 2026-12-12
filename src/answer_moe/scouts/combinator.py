"""Expert 4 (combinator): Cross-references external findings against local silos (M4)."""

from __future__ import annotations

from typing import Sequence

from answer_moe.contracts import ScoutFinding, Tier1Card
from answer_moe.federation.adapters import query_terms
from answer_moe.scouts.common import safe_provenance


def run_combinator(
    question: str,
    local_cards: Sequence[Tier1Card],
    external_findings: Sequence[ScoutFinding],
) -> tuple[list[ScoutFinding], list[ScoutFinding]]:
    """Assign Borrow/Combine/Skip verdicts by diffing external finds against M1 local inventory."""
    local_vocab_by_card = [
        (c, set(query_terms(f"{c.record_id} {c.title} {c.summary}")))
        for c in local_cards
    ]
    updated: list[ScoutFinding] = []
    borrows: list[str] = []
    combines: list[str] = []
    skips: list[str] = []

    for f in external_findings:
        if f.expert_name == "skeptic_falsifier":
            updated.append(f)
            continue
        f_terms = set(query_terms(f"{f.title} {f.statement}"))
        best_overlap = 0.0
        best_local: str = ""
        for card, l_terms in local_vocab_by_card:
            if not f_terms or not l_terms:
                continue
            ov = len(f_terms & l_terms) / max(1, min(len(f_terms), len(l_terms)))
            if ov > best_overlap:
                best_overlap = ov
                best_local = f"{card.silo}:{card.record_id}"

        verdict = f.borrow_verdict
        extra_caveats = list(f.caveats)
        if best_overlap >= 0.70 and best_local:
            verdict = "SKIP" if f.record_type == "CLAIM" else "COMBINE"
            extra_caveats.append(f"High overlap ({best_overlap:.0%}) with existing local record {best_local}; avoid reinventing.")
            (skips if verdict == "SKIP" else combines).append(f"{f.title} <-> {best_local}")
        elif best_overlap >= 0.30 and best_local:
            verdict = "COMBINE"
            combines.append(f"{f.title} + {best_local}")
        elif f.record_type == "REPO_CARD" and f.license_type in ("MIT", "Apache-2.0", "BSD-3-Clause"):
            verdict = "BORROW"
            borrows.append(f"{f.title} ({f.license_type})")
        else:
            verdict = "WATCH"

        updated.append(f.model_copy(update={"borrow_verdict": verdict, "caveats": extra_caveats[:4]}))

    summary_bits: list[str] = []
    if borrows:
        summary_bits.append(f"BORROW net-new permissive code: {', '.join(borrows[:3])}")
    if combines:
        summary_bits.append(f"COMBINE with local silos: {', '.join(combines[:3])}")
    if skips:
        summary_bits.append(f"SKIP duplicates already local: {', '.join(skips[:2])}")
    if not summary_bits:
        summary_bits.append(f"No direct permissive borrow candidates matched '{question[:80]}'; inspect WATCH list.")

    receipt_stmt = " | ".join(summary_bits)[:490]
    anchor = safe_provenance("local://answer_moe/combinator_diff", receipt_stmt.encode("utf-8"), receipt_stmt)
    receipts: list[ScoutFinding] = []
    if anchor is not None:
        receipts.append(
            ScoutFinding(
                expert_name="combinator",
                record_type="BORROWING_RECEIPT",
                title="Local-vs-External Borrow/Combine Synthesis",
                statement=receipt_stmt,
                scope=f"Diffed {len(external_findings)} external finds against {len(local_cards)} local Tier-1 cards.",
                falsifier="Confirm zero duplicate local implementation exists before importing external code.",
                caveats=["Combinator verdicts are heuristic triage leads; verify license and wheels before integration."],
                provenance=anchor,
                license_type="internal-synthesis",
                borrow_verdict="COMBINE",
            )
        )
    return updated, receipts
