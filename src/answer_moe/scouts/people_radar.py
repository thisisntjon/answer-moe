"""Expert 3 (people_radar): Smart-people & active-builder profile scout (M4)."""

from __future__ import annotations

from collections import Counter
from typing import Any

import httpx

from answer_moe.contracts import ScoutFinding
from answer_moe.scouts.asta_academic import call_asta_tool
from answer_moe.scouts.common import CallBudget, build_search_keywords, github_headers, safe_provenance

GITHUB_SEARCH_URL = "https://api.github.com/search/repositories"


async def run_people_radar(
    question: str,
    client: httpx.AsyncClient,
    budget: CallBudget,
    *,
    limit: int = 4,
) -> list[ScoutFinding]:
    """Identify recurring lead researchers and active repo maintainers working on the target problem."""
    keywords = build_search_keywords(question, max_terms=5)
    if not keywords:
        return []
    findings: list[ScoutFinding] = []

    # 1. Academic lead authors via Ai2 Asta MCP recent high-relevance papers
    data, raw = await call_asta_tool(
        client,
        budget,
        "search_papers_by_relevance",
        {
            "keyword": keywords,
            "fields": "title,year,citationCount,authors,url",
            "publication_date_range": "2024-01-01:",
            "limit": 8,
        },
    )
    papers: list[dict[str, Any]] = []
    if isinstance(data, dict):
        papers = data.get("data") or data.get("papers") or []
    elif isinstance(data, list):
        for elem in data:
            if isinstance(elem, dict) and "title" in elem:
                papers.append(elem)

    author_hits: Counter[str] = Counter()
    author_meta: dict[str, dict[str, Any]] = {}
    for p in papers:
        authors = p.get("authors") or []
        if not authors:
            continue
        # Weight first and last (PI) authors highest
        key_authors = [authors[0]] + ([authors[-1]] if len(authors) > 1 else [])
        for a in key_authors:
            if not isinstance(a, dict) or not a.get("name"):
                continue
            name = str(a["name"]).strip()
            author_hits[name] += 1
            if name not in author_meta:
                aid = a.get("authorId") or ""
                author_meta[name] = {
                    "url": f"https://www.semanticscholar.org/author/{aid}" if aid else str(p.get("url") or "https://www.semanticscholar.org"),
                    "paper": str(p.get("title") or ""),
                    "year": p.get("year") or "2024+",
                    "cites": p.get("citationCount") or 0,
                }

    for name, count in author_hits.most_common(max(1, limit // 2)):
        meta = author_meta[name]
        quote = f"Active lead/PI author {name} ({count} recent matched papers; e.g. '{meta['paper']}', {meta['year']}, cites={meta['cites']})."
        anchor = safe_provenance(meta["url"], raw or quote.encode("utf-8"), quote)
        if anchor is None:
            continue
        findings.append(
            ScoutFinding(
                expert_name="people_radar",
                record_type="PERSON_PROFILE",
                title=f"Researcher: {name}"[:195],
                statement=quote[:490],
                scope=f"Active 2024-2026 literature contributor on '{keywords}'.",
                falsifier="Check author's latest GitHub/arXiv output for runnable open-source artifacts.",
                caveats=["Academic authorship alone does not prove production-ready code; pair with github_code check."],
                provenance=anchor,
                license_type="public-profile",
                borrow_verdict="WATCH",
            )
        )

    # 2. Active GitHub builder/maintainer orgs shipping code on the same topic
    if await budget.consume(1):
        try:
            r = await client.get(
                GITHUB_SEARCH_URL,
                params={"q": f"{keywords} pushed:>2025-06-01", "sort": "updated", "order": "desc", "per_page": "3"},
                headers=github_headers(),
            )
            if r.status_code == 200:
                for repo in (r.json().get("items") or [])[: max(1, limit - len(findings))]:
                    owner = (repo.get("owner") or {}).get("login") or ""
                    owner_url = (repo.get("owner") or {}).get("html_url") or str(repo.get("html_url") or "")
                    full_name = str(repo.get("full_name") or "")
                    stars = repo.get("stargazers_count", 0)
                    pushed = str(repo.get("pushed_at") or "")[:10]
                    if not owner or not owner_url:
                        continue
                    quote = f"Active GitHub builder/org {owner} maintaining {full_name} ({stars} stars, pushed {pushed})."
                    anchor = safe_provenance(owner_url, r.content, quote)
                    if anchor is None:
                        continue
                    findings.append(
                        ScoutFinding(
                            expert_name="people_radar",
                            record_type="PERSON_PROFILE",
                            title=f"Builder/Org: {owner} ({full_name})"[:195],
                            statement=quote[:490],
                            scope=f"Active code maintainer on '{keywords}' (pushed {pushed}).",
                            falsifier="Inspect commit history and issue triage quality before adopting dependencies.",
                            caveats=["Recent commits verify activity, not benchmark superiority."],
                            provenance=anchor,
                            license_type=str((repo.get("license") or {}).get("spdx_id") or "unknown"),
                            borrow_verdict="WATCH",
                        )
                    )
        except Exception:
            pass

    return findings[:limit]
