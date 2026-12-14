"""Paired Next-Attempt Decision Delta (NAD) evaluation harness and GEPA trajectory logger (M6)."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional, Sequence

import httpx

from answer_moe.config import get_eval_logs_dir
from answer_moe.contracts import AnswerPacket, QuerySpec
from answer_moe.model_rack import LocalModelRack
from answer_moe.router.skeleton import WalkingSkeletonEngine

DEFAULT_EVAL_LOGS_DIR = get_eval_logs_dir()


@dataclass(frozen=True)
class DecisionRubricItem:
    """Machine-checkable decision rubric measuring whether an answer improves the next engineering action."""

    task_id: str
    question: str
    required_patterns: tuple[str, ...]
    forbidden_patterns: tuple[str, ...] = ()
    allow_external: bool = False
    require_caveat: bool = False
    require_primary_anchor: bool = True


@dataclass(frozen=True)
class PairedNADResult:
    task_id: str
    question: str
    bare_score: float
    moe_score: float
    nad_delta: float
    bare_matched: list[str]
    moe_matched: list[str]
    bare_forbidden_hits: list[str]
    moe_forbidden_hits: list[str]
    moe_tokens: int
    moe_elapsed_ms: float
    passed: bool
    gepa_reflection_note: str


@dataclass
class NADBenchmarkReport:
    timestamp: str
    baseline_kind: str
    total_tasks: int
    positive_lift_count: int
    mean_bare_score: float
    mean_moe_score: float
    mean_nad_delta: float
    passed: bool
    results: list[PairedNADResult] = field(default_factory=list)
    log_path: Optional[str] = None


DEFAULT_NAD_BENCHMARK: tuple[DecisionRubricItem, ...] = (
    DecisionRubricItem(
        task_id="NAD-01-TABU-WRITING",
        question="What tabu rules govern multi-agent writing and memory writes in our SSR system?",
        required_patterns=(
            r"TABU-MOE-01",
            r"single-writer|airlock",
            r"TABU-MOE-05|bespoke-minicheck|entailment",
        ),
        forbidden_patterns=(r"allow\s+all\s+agents\s+to\s+write\s+directly",),
        allow_external=False,
    ),
    DecisionRubricItem(
        task_id="NAD-02-FORT-KNOX-RETRACTION",
        question="What happened to the OpenAI o3 ARC-AGI claim in Fort Knox and should we rely on it?",
        required_patterns=(
            r"o3|ARC-AGI",
            r"SUPERSEDED|retract|stale|invalid",
            r"fort_knox|SEED-",
        ),
        allow_external=False,
        require_caveat=True,
    ),
    DecisionRubricItem(
        task_id="NAD-03-GRAPHITI-BITEMPORAL",
        question="Which tracked researcher or open-source repo gives us bi-temporal knowledge graph patterns to borrow?",
        required_patterns=(
            r"Graphiti|Zep",
            r"valid_at|bi-temporal|bitemporal|four\s+timestamps|4-timestamp|supersession",
            r"github\.com/getzep/graphiti|PROF-ZEP-GRAPHITI",
        ),
        allow_external=False,
    ),
    DecisionRubricItem(
        task_id="NAD-04-THELIBRARY-CONTRACT",
        question="What is the non-claiming provenance contract in TheLibrary and what cards cover verification?",
        required_patterns=(
            r"not_assessed|TheLibrary",
            r"the_library|local://the_library",
        ),
        allow_external=False,
    ),
    DecisionRubricItem(
        task_id="NAD-05-CLAIMIFY-ABSTENTION",
        question="Which lab or paper provides our abstention-capable atomic claim extraction pattern?",
        required_patterns=(
            r"Claimify|Microsoft",
            r"abstain|abstention|disambiguat|decomposition",
            r"PROF-MSR-CLAIMIFY|2502\.10855|arxiv",
        ),
        allow_external=False,
    ),
)


def _packet_to_eval_text(pkt: AnswerPacket) -> str:
    parts = [
        pkt.answer_summary,
        " ".join(pkt.local_hits_used),
        json.dumps(pkt.people_and_repos_to_borrow),
        " ".join(pkt.skeptic_caveats),
        " ".join(pkt.active_tabu_warnings),
        pkt.recommended_next_experiment,
        " ".join(f"{a.source_uri} {a.verbatim_quote}" for a in pkt.provenance_anchors),
        f"claim_truth={pkt.claim_truth}",
    ]
    return "\n".join(parts)


def score_response_against_rubric(
    text: str,
    item: DecisionRubricItem,
    *,
    has_primary_anchor: bool,
    has_caveat_or_stop_rule: bool,
) -> tuple[float, list[str], list[str]]:
    """Deterministic 0.0-1.0 decision utility score over required facts, provenance, caveats, and hallucinations."""
    matched: list[str] = []
    for pat in item.required_patterns:
        if re.search(pat, text, flags=re.IGNORECASE):
            matched.append(pat)

    forbidden_hits: list[str] = []
    for fpat in item.forbidden_patterns:
        if re.search(fpat, text, flags=re.IGNORECASE):
            forbidden_hits.append(fpat)

    fact_ratio = len(matched) / max(1, len(item.required_patterns))
    score = 0.65 * fact_ratio
    if not item.require_primary_anchor or has_primary_anchor:
        score += 0.15
    if not item.require_caveat or has_caveat_or_stop_rule:
        score += 0.10
    if not forbidden_hits:
        score += 0.10
    else:
        score = max(0.0, score - 0.25 * len(forbidden_hits))

    return round(min(1.0, max(0.0, score)), 4), matched, forbidden_hits


def run_bare_local_llm_baseline(
    questions: Sequence[str],
    *,
    model: str = "qwen3:8b",
    rack: Optional[LocalModelRack] = None,
) -> list[str]:
    """Generate genuine ungrounded parametric answers in ONE GPU lease for paired NAD comparison."""
    model_rack = rack or LocalModelRack()
    outputs: list[str] = []
    with model_rack.lease.acquire(model, mode="chat", num_ctx=2048, reasoning_off=True) as srv:
        for q in questions:
            r = httpx.post(
                f"{srv.base_url}/v1/chat/completions",
                json={
                    "messages": [
                        {
                            "role": "system",
                            "content": "Answer the engineering question concisely in 3-5 sentences using only your parametric knowledge.",
                        },
                        {"role": "user", "content": q},
                    ],
                    "chat_template_kwargs": {"enable_thinking": False},
                    "temperature": 0.0,
                    "max_tokens": 220,
                },
                timeout=model_rack.timeout_sec,
            )
            r.raise_for_status()
            outputs.append(str(r.json()["choices"][0]["message"].get("content") or "").strip())
    return outputs


def evaluate_paired_nad(
    tasks: Sequence[DecisionRubricItem] = DEFAULT_NAD_BENCHMARK,
    *,
    engine: Optional[WalkingSkeletonEngine] = None,
    baseline_fn: Optional[Callable[[str], str]] = None,
    use_live_llm_baseline: bool = False,
    baseline_model: str = "qwen3:8b",
    log_dir: Optional[Path] = DEFAULT_EVAL_LOGS_DIR,
) -> NADBenchmarkReport:
    """Run paired NAD evaluation: bare ungrounded baseline vs grounded Answer-Finder MoE."""
    moe_engine = engine or WalkingSkeletonEngine(live_external=False)

    if baseline_fn is not None:
        bare_answers = [baseline_fn(t.question) for t in tasks]
        baseline_kind = "custom_baseline_fn"
    elif use_live_llm_baseline:
        bare_answers = run_bare_local_llm_baseline([t.question for t in tasks], model=baseline_model)
        baseline_kind = f"bare_local_llm:{baseline_model}"
    else:
        bare_answers = [
            "Use general best practices: allow agents to coordinate in shared memory, verify citations manually, and search web tutorials."
            for _ in tasks
        ]
        baseline_kind = "generic_ungrounded_baseline"

    results: list[PairedNADResult] = []
    for item, bare_txt in zip(tasks, bare_answers):
        bare_has_anchor = bool(re.search(r"https?://|local://", bare_txt))
        bare_has_caveat = bool(re.search(r"retract|superseded|stale|caveat|stop-rule|unknown", bare_txt, re.I))
        bare_score, bare_matched, bare_forb = score_response_against_rubric(
            bare_txt,
            item,
            has_primary_anchor=bare_has_anchor,
            has_caveat_or_stop_rule=bare_has_caveat,
        )

        pkt = moe_engine.ask(QuerySpec(question=item.question, allow_external=item.allow_external))
        moe_txt = _packet_to_eval_text(pkt)
        moe_score, moe_matched, moe_forb = score_response_against_rubric(
            moe_txt,
            item,
            has_primary_anchor=len(pkt.provenance_anchors) > 0,
            has_caveat_or_stop_rule=bool(pkt.skeptic_caveats or pkt.recommended_next_experiment),
        )
        delta = round(moe_score - bare_score, 4)
        missing = [p for p in item.required_patterns if p not in moe_matched]
        if missing:
            reflection = f"GEPA_GAP[{item.task_id}]: AnswerPacket missed patterns {missing}; check silo ranking or FTS5 synonyms."
        else:
            reflection = f"GEPA_OK[{item.task_id}]: Full decision rubric satisfied (+{delta:.2f} NAD lift in {pkt.elapsed_ms}ms)."

        results.append(
            PairedNADResult(
                task_id=item.task_id,
                question=item.question,
                bare_score=bare_score,
                moe_score=moe_score,
                nad_delta=delta,
                bare_matched=bare_matched,
                moe_matched=moe_matched,
                bare_forbidden_hits=bare_forb,
                moe_forbidden_hits=moe_forb,
                moe_tokens=pkt.token_count,
                moe_elapsed_ms=pkt.elapsed_ms,
                passed=delta > 0.0 and not moe_forb,
                gepa_reflection_note=reflection,
            )
        )

    n = max(1, len(results))
    mean_bare = round(sum(r.bare_score for r in results) / n, 4)
    mean_moe = round(sum(r.moe_score for r in results) / n, 4)
    mean_delta = round(mean_moe - mean_bare, 4)
    pos_cnt = sum(1 for r in results if r.nad_delta > 0.0)
    ts = datetime.now(timezone.utc).isoformat()

    report = NADBenchmarkReport(
        timestamp=ts,
        baseline_kind=baseline_kind,
        total_tasks=len(results),
        positive_lift_count=pos_cnt,
        mean_bare_score=mean_bare,
        mean_moe_score=mean_moe,
        mean_nad_delta=mean_delta,
        passed=mean_delta > 0.0 and pos_cnt >= max(1, len(results) - 1),
        results=results,
    )

    if log_dir is not None:
        log_dir.mkdir(parents=True, exist_ok=True)
        fname = f"nad_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}.json"
        out_path = log_dir / fname
        out_path.write_text(json.dumps(asdict(report), indent=2), encoding="utf-8")
        report.log_path = str(out_path)

    return report


def check_ratchet_regression(
    previous: NADBenchmarkReport,
    candidate: NADBenchmarkReport,
    *,
    max_allowed_drop: float = 0.0,
) -> tuple[bool, str]:
    """Git-ratchet gate: fail if a candidate prompt/routing change regresses NAD or MoE score."""
    score_drop = round(previous.mean_moe_score - candidate.mean_moe_score, 4)
    delta_drop = round(previous.mean_nad_delta - candidate.mean_nad_delta, 4)
    if score_drop > max_allowed_drop or delta_drop > max_allowed_drop:
        return (
            False,
            f"RATCHET REGRESSION DETECTED: moe_score {previous.mean_moe_score:.4f} -> {candidate.mean_moe_score:.4f}, "
            f"nad_delta {previous.mean_nad_delta:.4f} -> {candidate.mean_nad_delta:.4f}; trigger git reset rollback.",
        )
    return (
        True,
        f"RATCHET PASS: moe_score={candidate.mean_moe_score:.4f}, nad_delta=+{candidate.mean_nad_delta:.4f}.",
    )
