"""CLI entrypoint for SSR Answer-Finder MoE (M2 Walking Skeleton)."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Optional

from answer_moe.contracts import QuerySpec
from answer_moe.federation import FederatedRetriever, seed_from_starter_json
from answer_moe.router.skeleton import WalkingSkeletonEngine


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="answer-moe", description="SSR Federated Answer-Finder MoE")
    sub = p.add_subparsers(dest="command", required=True)

    sub.add_parser("health", help="Show read-only health and record counts of all federated silos")
    sub.add_parser("seed", help="Idempotently seed living_inventory.db from starter_knowledge_inventory.json")
    sub.add_parser("models", help="List local Ollama/LM Studio specialist models and current GPU VRAM")

    sp = sub.add_parser("search", help="Federated <50ms search across all local silos")
    sp.add_argument("query")
    sp.add_argument("--limit", type=int, default=8)
    sp.add_argument("--ppr", action="store_true", help="Enable HippoRAG 2 on-demand CPU PPR expansion")
    sp.add_argument("--wiki", action="store_true", help="Include optional offline Wikipedia ZIM lookup")

    ap = sub.add_parser("ask", help="Run full Answer-Finder MoE pipeline (M0->M1->M2->M4->AnswerPacket)")
    ap.add_argument("question")
    ap.add_argument("--local-only", action="store_true")
    ap.add_argument("--stub-external", action="store_true", help="Do not hit live web APIs when escalating")
    ap.add_argument("--require-fresh", action="store_true")
    ap.add_argument("--max-tokens", type=int, default=1500)
    ap.add_argument("--ppr", action="store_true")
    ap.add_argument("--ingest", action="store_true", help="Pass live external findings through M5 Airlock into living_inventory.db + Wiki")

    sub.add_parser("wiki", help="Compile living_inventory.db into Obsidian Markdown Wiki + Datasette metadata")

    cp = sub.add_parser("cache-hot", help="Copy a local model blob from V: onto fast NVMe hot cache")
    cp.add_argument("model", help="Ollama tag (e.g. qwen3:8b) or lmstudio:<stem>")

    pp = sub.add_parser("people", help="List tracked frontier researchers/labs with TTL status")
    pp.add_argument("--pillar", default=None)

    tp = sub.add_parser("tabu", help="Check text against 10 TABU-MOE + 16 RSI rules")
    tp.add_argument("text")

    ep = sub.add_parser("eval-nad", help="Run paired Next-Attempt Decision Delta (NAD) benchmark")
    ep.add_argument("--live-llm-baseline", action="store_true", help="Compare against live bare local Apache-2.0 qwen3:8b")
    ep.add_argument("--baseline-model", default="qwen3:8b")

    slp = sub.add_parser("sleep", help="Run overnight sleep-time consolidation (TTL, watchlist, zero-NAD audit, wiki)")
    slp.add_argument("--live-watchlist", action="store_true", help="Query GitHub API for live repo push/star deltas")
    slp.add_argument("--apply-evictions", action="store_true", help="Soft-expire zero-NAD stale records")
    return p


def main(argv: Optional[list[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "seed":
        counts = seed_from_starter_json()
        print(json.dumps({"seeded": counts}, indent=2))
        return 0

    if args.command == "wiki":
        from answer_moe.airlock import compile_wiki

        counts = compile_wiki()
        print(json.dumps({"compiled_wiki": counts}, indent=2))
        return 0

    if args.command == "cache-hot":
        from answer_moe.model_rack import cache_model_to_nvme

        info = cache_model_to_nvme(args.model)
        print(json.dumps(info, indent=2))
        return 0

    if args.command == "eval-nad":
        from dataclasses import asdict
        from answer_moe.evaluator import evaluate_paired_nad

        rep = evaluate_paired_nad(
            use_live_llm_baseline=args.live_llm_baseline,
            baseline_model=args.baseline_model,
        )
        print(json.dumps(asdict(rep), indent=2))
        return 0 if rep.passed else 2

    if args.command == "sleep":
        from dataclasses import asdict
        from answer_moe.evaluator import run_sleep_consolidation

        rep = run_sleep_consolidation(
            live_watchlist_check=args.live_watchlist,
            apply_evictions=args.apply_evictions,
        )
        print(json.dumps(asdict(rep), indent=2))
        return 0

    if args.command == "models":
        from answer_moe.model_rack import TASK_MODEL_MAP, list_local_models, query_vram_mb

        snap = query_vram_mb()
        print(
            json.dumps(
                {
                    "vram_used_mb": snap.used_mb,
                    "vram_total_mb": snap.total_mb,
                    "task_model_map": TASK_MODEL_MAP,
                    "available_local_models": list_local_models(),
                },
                indent=2,
            )
        )
        return 0

    retriever = FederatedRetriever()
    if args.command == "health":
        print(json.dumps([s.model_dump(mode="json") for s in retriever.health()], indent=2))
        return 0

    if args.command == "search":
        res = retriever.search(args.query, limit=args.limit, use_ppr=args.ppr, include_wiki=args.wiki)
        print(
            json.dumps(
                {
                    "query": res.query,
                    "elapsed_ms": res.elapsed_ms,
                    "silos_queried": list(res.silos_queried),
                    "cards": [c.model_dump(mode="json") for c in res.cards],
                    "ppr_neighbors": res.ppr_neighbors,
                },
                indent=2,
            )
        )
        return 0

    if args.command == "people":
        print(json.dumps(retriever.living.list_people(pillar=args.pillar), indent=2))
        return 0

    if args.command == "tabu":
        res = retriever.tabu_gate().check_text(args.text)
        print(json.dumps(res.model_dump(mode="json"), indent=2))
        return 0 if res.passed else 2

    if args.command == "ask":
        engine = WalkingSkeletonEngine(retriever=retriever, live_external=not args.stub_external)
        spec = QuerySpec(
            question=args.question,
            allow_external=not args.local_only,
            require_fresh=args.require_fresh,
            max_tokens=args.max_tokens,
        )
        pkt = engine.ask(spec, use_ppr=args.ppr)
        out = pkt.model_dump(mode="json")
        if args.ingest and engine.last_external_findings:
            from answer_moe.airlock import SingleWriterAirlock

            airlock = SingleWriterAirlock()
            report = airlock.ingest_scout_findings(engine.last_external_findings)
            out["airlock_ingestion"] = {
                "admitted": report.admitted,
                "abstained": report.abstained,
                "quarantined": report.quarantined,
                "superseded": report.superseded,
                "cas_verified_count": report.cas_verified_count,
            }
        print(json.dumps(out, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
