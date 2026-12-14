"""Deterministic Tabu Immune System loader and pre-flight checker (M0)."""

from __future__ import annotations

import re
import sqlite3
import unicodedata
from pathlib import Path
from typing import Iterable, Optional

from answer_moe.contracts.schemas import RoutingPlan, TabuCheckResult, TabuRule

_CONFUSABLES_TRANS = str.maketrans({
    "\u0430": "a", "\u0435": "e", "\u043e": "o", "\u0440": "p", "\u0441": "c",
    "\u0445": "x", "\u0443": "y", "\u0456": "i", "\u0442": "t", "\u043c": "m",
    "\u043d": "h", "\u043a": "k", "\u0432": "b", "\u03b1": "a", "\u03bf": "o",
    "\u03c1": "p", "\u03b5": "e", "\u03ba": "k", "\u03c4": "t", "\u03c7": "x",
    "\u0410": "A", "\u0415": "E", "\u041e": "O", "\u0420": "P", "\u0421": "C",
    "\u0425": "X", "\u0422": "T", "\u041c": "M", "\u041d": "H", "\u041a": "K", "\u0412": "B",
})
_BLOCKING_SEVERITIES = frozenset({"CRITICAL", "HIGH", "MEDIUM"})
_MAX_EXTERNAL_REGEX_LEN = 300
_NESTED_QUANT_RE = re.compile(r"\([^)]*[+*][^)]*\)[+*?{]")


def _normalize_for_tabu(text: str) -> str:
    stripped = "".join(ch for ch in text if unicodedata.category(ch) != "Cf")
    return unicodedata.normalize("NFKC", stripped).translate(_CONFUSABLES_TRANS)


def _safe_external_regex(pattern: Optional[str]) -> Optional[str]:
    if not pattern or len(pattern) > _MAX_EXTERNAL_REGEX_LEN or _NESTED_QUANT_RE.search(pattern):
        return None
    try:
        re.compile(pattern, flags=re.IGNORECASE | re.DOTALL)
    except re.error:
        return None
    return pattern

CANONICAL_TABU_MOE_RULES: tuple[TabuRule, ...] = (
    TabuRule(
        tabu_id="TABU-MOE-01",
        name="PARALLEL_WRITER_COLLISION",
        severity="CRITICAL",
        empirical_source="arXiv:2503.13657 (MAST FC2 32.35%); arXiv:2512.08296 (17.2x error amplification)",
        forbidden_pattern="Concurrent write-capable subagents editing coupled code, schemas, or inventory tables",
        forbidden_regex=r"\bparallel[_\s-]*writer\b|\bconcurrent[_\s-]*schema[_\s-]*write\b",
        mandatory_guardrail="Enforce Read-Parallel / Write-Single-Threaded single-writer airlock; serialize all memory writes",
    ),
    TabuRule(
        tabu_id="TABU-MOE-02",
        name="SEQUENTIAL_MULTI_AGENT_BLOAT",
        severity="HIGH",
        empirical_source="arXiv:2512.08296 (-39% to -70% sequential drop); Anthropic (15x token burn)",
        forbidden_pattern="Spawning unbounded multi-agent swarms on sequential tasks or without circuit breakers",
        forbidden_regex=r"\bunbounded[_\s-]*swarm\b|\bmax_subagents\s*=\s*None\b",
        mandatory_guardrail="Default to single-agent on sequential tasks; enforce max_experts, max_turns, and token caps",
    ),
    TabuRule(
        tabu_id="TABU-MOE-03",
        name="DYNAMIC_ROUTER_AND_SELF_MOA_MIRAGE",
        severity="HIGH",
        empirical_source="arXiv:2610.02762 (0 dynamic routers beat naive 2-model baseline); arXiv:2606.27288",
        forbidden_pattern="Black-box learned per-query dynamic routers or homogeneous majority voting",
        forbidden_regex=r"\bself[_\s-]*moa[_\s-]*vote\b|\bhomogeneous[_\s-]*majority[_\s-]*vote\b",
        mandatory_guardrail="Use static task-class routing + structural source heterogeneity + mandatory Skeptic seat",
    ),
    TabuRule(
        tabu_id="TABU-MOE-04",
        name="SELF_GRADING_AND_INFINITE_LOOPS",
        severity="CRITICAL",
        empirical_source="arXiv:2503.13657 (MAST 41%-86.7% failures; FC3 verification 23.5%)",
        forbidden_pattern="Generator agents self-certifying completion or looping without deterministic verifiers",
        forbidden_regex=r"\bwhile\s+True\b.*\bself[_\s-]*approve\b",
        mandatory_guardrail="Bind exits to deterministic read-only verifiers and fail-closed iteration ceilings",
    ),
    TabuRule(
        tabu_id="TABU-MOE-05",
        name="UNVERIFIED_CITATION_PASSTHROUGH",
        severity="CRITICAL",
        empirical_source="Tow Center CJR (>60% citation error); HalluHard (~30.2%); DeepResearch Bench (18.6%-22.0%)",
        forbidden_pattern="Persisting deep-research claims, memory writes, or SEO blogs without primary-source quote entailment",
        forbidden_regex=r"""(?:\b|['"])claim_truth['"]?\s*[:=]\s*['"]?true\b|\bskip[_\s-]*entailment\b""",
        mandatory_guardrail="Enforce Primary-Source Quote-to-Claim Entailment Gate (bespoke-minicheck / single-writer airlock) + Claimify abstention",
    ),
    TabuRule(
        tabu_id="TABU-MOE-06",
        name="CONTEXT_ROT_STUFFING",
        severity="HIGH",
        empirical_source="Chroma Context Rot (July 2025: 18/18 frontier models degraded from ~300-tok to 113k)",
        forbidden_pattern="Appending raw tool scrapes and long histories into mono-contexts without compaction",
        forbidden_regex=r"\bdump[_\s-]*full[_\s-]*corpus\b|\bdisable[_\s-]*token[_\s-]*budget\b",
        mandatory_guardrail="Enforce <=150/<=350/<=1,500 cl100k_base token budgets + Markovian state folding",
    ),
    TabuRule(
        tabu_id="TABU-MOE-07",
        name="DEFAULT_GENERATIVE_GRAPHRAG",
        severity="HIGH",
        empirical_source="arXiv:2502.11371 & arXiv:2506.05690 (-13.4% NQ regression, 12.7x token bloat)",
        forbidden_pattern="Using generative LLM entity/community GraphRAG as default retrieval backbone",
        forbidden_regex=r"\bdefault[_\s-]*graphrag\b|\breplace[_\s-]*fts5[_\s-]*with[_\s-]*neo4j\b",
        mandatory_guardrail="Default to hybrid FTS5 + dense reranker; deterministic typed edges + on-demand CPU PPR only",
    ),
    TabuRule(
        tabu_id="TABU-MOE-08",
        name="APPEND_ONLY_MEMORY_GRAVEYARD",
        severity="CRITICAL",
        empirical_source="arXiv:2507.05257 (MemoryAgentBench ICLR 2026: <=7% multi-hop conflict resolution)",
        forbidden_pattern="Append-only knowledge vaults lacking bi-temporal validity or conflict invalidation",
        forbidden_regex=r"\bappend[_\s-]*only[_\s-]*memory\b|\bskip[_\s-]*conflict[_\s-]*check\b",
        mandatory_guardrail="Enforce 4-timestamp bi-temporal supersession + write-time conflict checks + TTL pruning",
    ),
    TabuRule(
        tabu_id="TABU-MOE-09",
        name="MOCK_TEST_ILLUSION_AND_DEFERRED_ASSEMBLY",
        severity="CRITICAL",
        empirical_source="arXiv:2602.10975 (FeatureBench 74.4%->11.0% collapse); arXiv:2507.09089 (METR +19% slowdown)",
        forbidden_pattern="Verifying modular assembly solely with mocked internal seams and deferring live integration",
        forbidden_regex=r"\bmock[_\s-]*internal[_\s-]*seam\b|\bdefer[_\s-]*integration\b",
        mandatory_guardrail="Freeze Pydantic contracts FIRST, run Day-1 Walking Skeleton, ban internal mocks in CI",
    ),
    TabuRule(
        tabu_id="TABU-MOE-10",
        name="CONTEXT_BLIND_CLONE_BLOAT",
        severity="MEDIUM",
        empirical_source="GitClear 2025 (211M lines: 8x duplicated blocks; copy/paste 12.3% > refactoring <10%)",
        forbidden_pattern="Creating duplicate abstractions/schemas without querying local inventory first",
        forbidden_regex=r"\bbuild[_\s-]*silo[_\s-]*4\b|\bskip[_\s-]*inventory[_\s-]*search\b",
        mandatory_guardrail="Enforce Search-Before-Create Tier-1 lookup + centralized contracts package",
    ),
)


def load_rsi_tabus_readonly(rsi_db_path: Path) -> list[TabuRule]:
    """Read-only loader for legacy rsi_knowledge.db tabu_constraints."""
    if not rsi_db_path.exists():
        return []
    con = sqlite3.connect(f"file:{rsi_db_path.as_posix()}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    try:
        rows = con.execute(
            "SELECT tabu_id, name, failure_archetype, forbidden_regex, description, severity "
            "FROM tabu_constraints"
        ).fetchall()
    finally:
        con.close()
    rules: list[TabuRule] = []
    for r in rows:
        sev = str(r["severity"] or "ADVISORY").upper()
        if sev not in ("CRITICAL", "HIGH", "MEDIUM", "ADVISORY"):
            sev = "ADVISORY"
        rules.append(
            TabuRule(
                tabu_id=str(r["tabu_id"]),
                name=str(r["name"] or r["failure_archetype"]),
                source_silo="rsi_knowledge",
                severity=sev,  # type: ignore[arg-type]
                empirical_source="rsi_knowledge.db:tabu_constraints",
                forbidden_pattern=str(r["failure_archetype"] or r["name"]),
                forbidden_regex=_safe_external_regex(r["forbidden_regex"]),
                mandatory_guardrail=str(r["description"] or "Blocked by RSI Tabu immune constraint")[:500],
            )
        )
    return rules


class TabuGate:
    """Deterministic sub-millisecond Tabu pre-flight checker."""

    def __init__(self, extra_rules: Optional[Iterable[TabuRule]] = None) -> None:
        self.rules: list[TabuRule] = list(CANONICAL_TABU_MOE_RULES)
        if extra_rules:
            seen = {r.tabu_id for r in self.rules}
            for rule in extra_rules:
                if rule.tabu_id not in seen:
                    self.rules.append(rule)
                    seen.add(rule.tabu_id)

    def check_text(self, text: str, *, domain: Optional[str] = None) -> TabuCheckResult:
        """Scan candidate code, prompt, or plan text against active Tabu regexes."""
        norm = _normalize_for_tabu(text)
        active = [r for r in self.rules if domain is None or r.domain in ("global", domain)]
        violations: list[dict[str, str]] = []
        warnings: list[dict[str, str]] = []
        for rule in active:
            if not rule.forbidden_regex:
                continue
            try:
                if re.search(rule.forbidden_regex, norm, flags=re.IGNORECASE | re.DOTALL):
                    hit = {
                        "tabu_id": rule.tabu_id,
                        "name": rule.name,
                        "severity": rule.severity,
                        "domain": rule.domain,
                        "guardrail": rule.mandatory_guardrail,
                    }
                    if rule.severity in _BLOCKING_SEVERITIES:
                        violations.append(hit)
                    else:
                        warnings.append(hit)
            except re.error:
                continue
        return TabuCheckResult(
            passed=not violations,
            checked_rules=len(active),
            violations=violations,
            warnings=warnings,
        )

    def check_routing_plan(self, plan: RoutingPlan) -> TabuCheckResult:
        """Verify structural TABU-MOE-02/03 constraints on a RoutingPlan."""
        violations: list[dict[str, str]] = []
        if plan.max_external_calls > 25 or plan.max_experts > 5:
            violations.append({"tabu_id": "TABU-MOE-02", "name": "SEQUENTIAL_MULTI_AGENT_BLOAT", "severity": "HIGH", "guardrail": "Reduce expert/call caps"})
        if plan.experts_to_run and "skeptic_falsifier" not in plan.experts_to_run:
            violations.append({"tabu_id": "TABU-MOE-03", "name": "DYNAMIC_ROUTER_AND_SELF_MOA_MIRAGE", "severity": "HIGH", "guardrail": "Include skeptic_falsifier"})
        return TabuCheckResult(passed=not violations, checked_rules=2, violations=violations)

    def relevant_warnings(self, query: str, limit: int = 4) -> list[str]:
        """Return compact Tabu warning lines matching non-stopword stemmed keywords in a query."""
        _stops = frozenset({
            "the", "and", "for", "that", "this", "with", "from", "what", "when", "where", "which",
            "who", "how", "why", "are", "was", "were", "can", "does", "did", "about", "into", "our",
            "your", "have", "has", "had", "not", "but", "all", "any", "use", "using", "govern",
            "rules", "rule", "system", "ssr", "should", "must", "need",
        })

        def _stem(tok: str) -> str:
            for suf in ("ting", "ing", "ies", "es", "ed", "s"):
                if len(tok) > len(suf) + 3 and tok.endswith(suf):
                    return tok[: -len(suf)]
            return tok

        q_stems = {_stem(t) for t in re.findall(r"[a-z0-9_]+", query.lower()) if len(t) >= 3 and t not in _stops}
        scored: list[tuple[int, TabuRule]] = []
        for rule in self.rules:
            hay = f"{rule.tabu_id} {rule.name} {rule.forbidden_pattern} {rule.mandatory_guardrail}".lower()
            h_tokens = re.findall(r"[a-z0-9_]+", hay)
            h_stems = {_stem(t) for t in h_tokens}
            hits = sum(1 for s in q_stems if s in h_stems or any(ht.startswith(s) for ht in h_tokens))
            if hits > 0:
                scored.append((hits, rule))
        scored.sort(key=lambda pair: (-pair[0], pair[1].tabu_id))
        return [f"[{r.tabu_id}] {r.name}: {r.mandatory_guardrail}" for _, r in scored[:limit]]
