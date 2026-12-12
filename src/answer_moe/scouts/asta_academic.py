"""Expert 1 (asta_academic): Live Ai2 Asta MCP + arXiv Atom + Crossref fallback (M4)."""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from typing import Any, Optional

import httpx

from answer_moe.contracts import ScoutFinding
from answer_moe.scouts.common import CallBudget, build_search_keywords, safe_provenance, strip_xml_whitespace

ASTA_MCP_URL = "https://asta-tools.allen.ai/mcp/v1"
ARXIV_API_URL = "https://export.arxiv.org/api/query"
CROSSREF_API_URL = "https://api.crossref.org/works"


def _parse_sse_json(text: str) -> Optional[dict[str, Any]]:
    for line in text.splitlines():
        if line.startswith("data:"):
            try:
                return json.loads(line[5:].strip())
            except json.JSONDecodeError:
                continue
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return None


async def call_asta_tool(
    client: httpx.AsyncClient,
    budget: CallBudget,
    tool_name: str,
    arguments: dict[str, Any],
) -> tuple[Optional[Any], bytes]:
    """Invoke a zero-key Ai2 Asta MCP tool over HTTP/SSE JSON-RPC 2.0."""
    if not await budget.consume(1):
        return None, b""
    payload = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {"name": tool_name, "arguments": arguments},
    }
    try:
        r = await client.post(
            ASTA_MCP_URL,
            json=payload,
            headers={"Accept": "application/json, text/event-stream"},
        )
        if r.status_code != 200:
            return None, r.content
        msg = _parse_sse_json(r.text)
        if not msg or "result" not in msg:
            return None, r.content
        content_list = msg["result"].get("content", [])
        parsed_chunks: list[Any] = []
        for item in content_list:
            txt = item.get("text", "")
            if not txt:
                continue
            try:
                parsed_chunks.append(json.loads(txt))
            except json.JSONDecodeError:
                parsed_chunks.append(txt)
        if len(parsed_chunks) == 1:
            return parsed_chunks[0], r.content
        return parsed_chunks, r.content
    except Exception:
        return None, b""


async def _arxiv_fallback(
    client: httpx.AsyncClient,
    budget: CallBudget,
    keywords: str,
    limit: int = 3,
) -> list[ScoutFinding]:
    if not await budget.consume(1):
        return []
    try:
        r = await client.get(
            ARXIV_API_URL,
            params={"search_query": f"all:{keywords}", "max_results": str(limit), "sortBy": "relevance"},
        )
        if r.status_code != 200:
            return []
        root = ET.fromstring(r.text)
        ns = {"atom": "http://www.w3.org/2005/Atom"}
        findings: list[ScoutFinding] = []
        for entry in root.findall("atom:entry", ns)[:limit]:
            title = strip_xml_whitespace(entry.findtext("atom:title", "", ns))
            summary = strip_xml_whitespace(entry.findtext("atom:summary", "", ns))
            url = strip_xml_whitespace(entry.findtext("atom:id", "", ns))
            pub = strip_xml_whitespace(entry.findtext("atom:published", "", ns))[:10]
            authors = [strip_xml_whitespace(a.findtext("atom:name", "", ns)) for a in entry.findall("atom:author", ns)][:4]
            if not title or not url:
                continue
            anchor = safe_provenance(url, r.content, summary[:500] or title)
            if anchor is None:
                continue
            stmt = f"{title} ({pub}, {', '.join(authors)}): {summary}"[:490]
            findings.append(
                ScoutFinding(
                    expert_name="asta_academic",
                    record_type="CLAIM",
                    title=title[:195],
                    statement=stmt,
                    scope=f"arXiv preprint published {pub}; empirical claims unverified locally.",
                    falsifier="Independent reproduction or newer citing paper refuting reported benchmark numbers.",
                    caveats=["Preprint (arXiv) — peer-review and local reproduction status not_assessed."],
                    provenance=anchor,
                    license_type="arxiv-preprint",
                    borrow_verdict="WATCH",
                )
            )
        return findings
    except Exception:
        return []


async def run_asta_academic(
    question: str,
    client: httpx.AsyncClient,
    budget: CallBudget,
    *,
    limit: int = 4,
) -> list[ScoutFinding]:
    """Retrieve primary academic literature & verbatim snippets via Ai2 Asta MCP + arXiv fallback."""
    keywords = build_search_keywords(question)
    if not keywords:
        return []
    findings: list[ScoutFinding] = []

    # 1. Primary: Ai2 Asta MCP search_papers_by_relevance (200M+ Semantic Scholar graph)
    data, raw = await call_asta_tool(
        client,
        budget,
        "search_papers_by_relevance",
        {
            "keyword": keywords,
            "fields": "title,year,citationCount,authors,url,abstract,externalIds,venue",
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
            elif isinstance(elem, dict) and "data" in elem:
                papers.extend(elem["data"])

    for p in papers[:limit]:
        title = strip_xml_whitespace(str(p.get("title") or ""))
        if not title:
            continue
        ext_ids = p.get("externalIds") or {}
        if ext_ids.get("ArXiv"):
            uri = f"https://arxiv.org/abs/{ext_ids['ArXiv']}"
        elif ext_ids.get("DOI"):
            uri = f"https://doi.org/{ext_ids['DOI']}"
        else:
            uri = str(p.get("url") or f"https://www.semanticscholar.org/paper/{p.get('paperId', '')}")
        abstract = strip_xml_whitespace(str(p.get("abstract") or ""))
        authors = [str(a.get("name", "")) for a in (p.get("authors") or [])[:4] if isinstance(a, dict)]
        year = p.get("year") or "n.d."
        cites = p.get("citationCount")
        venue = p.get("venue") or "unknown venue"
        quote = abstract[:500] if len(abstract) >= 12 else f"{title} ({year}, {venue}, citations={cites})"
        anchor = safe_provenance(uri, raw or title.encode("utf-8"), quote)
        if anchor is None:
            continue
        stmt = f"{title} ({year}, {venue}, cites={cites}, authors={', '.join(authors)}): {quote}"[:490]
        findings.append(
            ScoutFinding(
                expert_name="asta_academic",
                record_type="CLAIM",
                title=title[:195],
                statement=stmt,
                scope=f"Published {year} ({venue}); citation count={cites}.",
                falsifier="Check newer citing papers via Asta get_citations or reproduce locally on held-out fixtures.",
                caveats=["Reported literature claim (claim_truth=not_assessed until local verification)."],
                provenance=anchor,
                license_type="academic-paper",
                borrow_verdict="WATCH",
            )
        )

    # 2. Fallback to arXiv Atom API if Asta returned empty/throttled
    if not findings:
        findings = await _arxiv_fallback(client, budget, keywords, limit=min(3, limit))
    return findings
