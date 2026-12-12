"""Expert 5 (skeptic_falsifier): Mandatory adversarial post-mortem & failure-mode scout (M4)."""

from __future__ import annotations

from typing import Any, Sequence

import httpx

from answer_moe.contracts import ScoutFinding
from answer_moe.scouts.asta_academic import call_asta_tool
from answer_moe.scouts.common import CallBudget, build_search_keywords, safe_provenance, strip_xml_whitespace


async def run_skeptic_falsifier(
    question: str,
    prior_findings: Sequence[ScoutFinding],
    client: httpx.AsyncClient,
    budget: CallBudget,
    *,
    limit: int = 3,
) -> list[ScoutFinding]:
    """Actively hunt negative results, failure taxonomies, license/hardware traps, and retractions."""
    keywords = build_search_keywords(question, max_terms=4)
    findings: list[ScoutFinding] = []

    # 1. Search academic literature specifically for failures, limitations, benchmarks, or negative results
    if keywords:
        adv_query = f"{keywords} failure limitation benchmark critique"
        data, raw = await call_asta_tool(
            client,
            budget,
            "search_papers_by_relevance",
            {
                "keyword": adv_query,
                "fields": "title,year,citationCount,url,abstract,externalIds",
                "limit": limit,
            },
        )
        papers: list[dict[str, Any]] = []
        if isinstance(data, dict):
            papers = data.get("data") or data.get("papers") or []
        elif isinstance(data, list):
            for elem in data:
                if isinstance(elem, dict) and "title" in elem:
                    papers.append(elem)

        for p in papers[:limit]:
            title = strip_xml_whitespace(str(p.get("title") or ""))
            if not title:
                continue
            ext_ids = p.get("externalIds") or {}
            uri = (
                f"https://arxiv.org/abs/{ext_ids['ArXiv']}"
                if ext_ids.get("ArXiv")
                else str(p.get("url") or f"https://www.semanticscholar.org/paper/{p.get('paperId', '')}")
            )
            abstract = strip_xml_whitespace(str(p.get("abstract") or ""))
            quote = abstract[:450] if len(abstract) >= 12 else f"Adversarial/benchmark paper: {title} ({p.get('year')})"
            anchor = safe_provenance(uri, raw or title.encode("utf-8"), quote)
            if anchor is None:
                continue
            caveat = f"Skeptic literature check ({p.get('year')}): '{title}' — verify limitations before adoption."
            findings.append(
                ScoutFinding(
                    expert_name="skeptic_falsifier",
                    record_type="CLAIM",
                    title=f"Skeptic: {title}"[:195],
                    statement=f"Adversarial check for '{keywords}': {quote}"[:490],
                    scope="Targeted failure/limitation/benchmark literature search (TABU-MOE-03).",
                    falsifier="Run controlled local ablation proving failure mode does not trigger on our workload.",
                    caveats=[caveat],
                    provenance=anchor,
                    license_type="academic-paper",
                    borrow_verdict="WATCH",
                )
            )

    # 2. Deterministic hardware/license red-team audit of discovered external findings
    audit_caveats: list[str] = []
    for f in prior_findings:
        if any(tok in f.license_type.lower() for tok in ("gpl", "agpl", "sspl", "noassertion", "unknown")):
            audit_caveats.append(f"License trap on {f.title}: license='{f.license_type}' requires review before commercial reuse.")
        low_stmt = f.statement.lower()
        if any(k in low_stmt for k in ("70b", "80b", "100b", "671b", "a100", "h100", "24gb", "48gb")):
            audit_caveats.append(f"Hardware fit warning on {f.title}: mentions >12 GB VRAM / cluster scale; verify RTX 4070 SUPER 12 GB fit.")
    if not findings and not audit_caveats:
        audit_caveats.append(
            "Zero external adversarial papers matched within call budget; treat all external claims as unverified (claim_truth=not_assessed) until M5 bespoke-minicheck entailment & local test pass."
        )
    if audit_caveats:
        anchor = safe_provenance(
            "local://answer_moe/skeptic_audit",
            "\n".join(audit_caveats).encode("utf-8"),
            " | ".join(audit_caveats)[:550],
        )
        if anchor is not None:
            findings.append(
                ScoutFinding(
                    expert_name="skeptic_falsifier",
                    record_type="CLAIM",
                    title="Skeptic Hardware & License Audit",
                    statement=" | ".join(audit_caveats)[:490],
                    scope="Target rig: i9-12900K, 48 GB RAM, RTX 4070 SUPER 12 GB, no cl.exe/nvcc on Windows PATH.",
                    falsifier="Pass isolated local venv install + peak VRAM <= 11.2 GB check.",
                    caveats=audit_caveats[:4],
                    provenance=anchor,
                    license_type="internal-audit",
                    borrow_verdict="WATCH",
                )
            )
    return findings
