"""FastMCP 4.0 unified server exposing all federated local silos (M1)."""

from __future__ import annotations

from typing import Any, Optional

from fastmcp import FastMCP

from answer_moe.federation.hybrid import FederatedRetriever

mcp = FastMCP("answer-moe-federation")
_retriever: Optional[FederatedRetriever] = None


def _get_retriever() -> FederatedRetriever:
    global _retriever
    if _retriever is None:
        _retriever = FederatedRetriever()
    return _retriever


@mcp.tool
def federated_search(query: str, limit: int = 8, use_ppr: bool = False) -> dict[str, Any]:
    """Search TheLibrary, rsi_knowledge, Fort Knox, and living_inventory in <50ms."""
    res = _get_retriever().search(query, limit=limit, use_ppr=use_ppr)
    return {
        "query": res.query,
        "elapsed_ms": res.elapsed_ms,
        "silos_queried": list(res.silos_queried),
        "cards": [c.model_dump(mode="json") for c in res.cards],
        "ppr_neighbors": res.ppr_neighbors,
    }


@mcp.tool
def silo_health() -> list[dict[str, Any]]:
    """Report read-only health, record counts, and latency for every local silo."""
    return [s.model_dump(mode="json") for s in _get_retriever().health()]


@mcp.tool
def list_tracked_people(pillar: Optional[str] = None) -> list[dict[str, Any]]:
    """List active tracked researchers, labs, and open-source builders with TTL status."""
    return _get_retriever().living.list_people(pillar=pillar)


@mcp.tool
def check_tabu(text: str) -> dict[str, Any]:
    """Run deterministic pre-flight Tabu check across 10 TABU-MOE + 16 RSI rules."""
    return _get_retriever().tabu_gate().check_text(text).model_dump(mode="json")


@mcp.tool
def wiki_lookup(topic: str) -> Optional[dict[str, Any]]:
    """Query the optional configured offline Wikipedia ZIM archive (zero network; requires [zim] extra)."""
    card = _get_retriever().fort_knox.wiki_lookup(topic)
    return card.model_dump(mode="json") if card else None


@mcp.tool
def ask_answer_moe(question: str, live_external: bool = True, max_tokens: int = 1500) -> dict[str, Any]:
    """Run local-first Answer-Finder MoE (checks all 4 silos first, escalates to 5 live scouts if needed)."""
    from answer_moe.contracts import QuerySpec
    from answer_moe.router import WalkingSkeletonEngine

    engine = WalkingSkeletonEngine(retriever=_get_retriever(), live_external=live_external)
    pkt = engine.ask(QuerySpec(question=question, max_tokens=max_tokens))
    return pkt.model_dump(mode="json")


@mcp.tool
def compile_knowledge_wiki() -> dict[str, int]:
    """Compile data/living_inventory.db into Git-tracked Obsidian Markdown Wiki pages."""
    from answer_moe.airlock import compile_wiki

    return compile_wiki()


@mcp.tool
def airlock_ingest_claim(
    item_id: str,
    statement: str,
    verbatim_quote: str,
    source_uri: str,
    valid_at: str,
    scope: str = "Reported primary source span; unverified locally.",
    falsifier: str = "Independent replication or newer contradicting source.",
    topic_key: Optional[str] = None,
    math_assertions: Optional[list[list[str]]] = None,
) -> dict[str, Any]:
    """Single-writer M5 Airlock gate: URI -> Claimify -> Chamber 3a SymPy -> GPU entailment -> CAS -> bi-temporal DB."""
    from answer_moe.airlock import CandidateInput, SingleWriterAirlock

    parsed_math: tuple[tuple[str, str], ...] = ()
    if math_assertions:
        parsed_math = tuple(tuple(str(x) for x in pair) for pair in math_assertions)  # type: ignore[assignment]

    airlock = SingleWriterAirlock()
    report = airlock.process_candidates(
        [
            CandidateInput(
                item_id=item_id,
                statement=statement,
                verbatim_quote=verbatim_quote,
                source_uri=source_uri,
                valid_at=valid_at,
                scope=scope,
                falsifier=falsifier,
                topic_key=topic_key,
                math_assertions=parsed_math,
            )
        ]
    )
    verdict = report.verdicts[0]
    return {
        "item_id": verdict.item_id,
        "decision": verdict.decision,
        "entailment_verdict": verdict.entailment_verdict,
        "verifier_name": verdict.verifier_name,
        "math_verified": verdict.math_verified,
        "math_checks": list(verdict.math_checks),
        "reason": verdict.reason,
        "admitted": report.admitted,
        "abstained": report.abstained,
        "quarantined": report.quarantined,
        "superseded": report.superseded,
    }


def main() -> None:
    mcp.run()


if __name__ == "__main__":
    main()
