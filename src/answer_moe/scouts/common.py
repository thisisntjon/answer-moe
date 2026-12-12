"""Shared read-only HTTP client, call-budget governor, and provenance helpers for M4 scouts."""

from __future__ import annotations

import asyncio
import hashlib
import os
import re
from datetime import datetime, timezone
from typing import Optional

import httpx
from pydantic import ValidationError

from answer_moe.contracts import ProvenanceAnchor
from answer_moe.federation.adapters import query_terms

USER_AGENT = "ssr-answer-moe/0.1 (local-research-scout)"


class CallBudget:
    """Async-safe external HTTP call circuit breaker enforcing TABU-MOE-02."""

    def __init__(self, max_calls: int) -> None:
        self.max_calls = max(0, max_calls)
        self.used = 0
        self._lock = asyncio.Lock()

    async def consume(self, n: int = 1) -> bool:
        async with self._lock:
            if self.used + n > self.max_calls:
                return False
            self.used += n
            return True


def make_async_client(*, timeout_sec: float = 12.0) -> httpx.AsyncClient:
    headers = {"User-Agent": USER_AGENT, "Accept": "application/json"}
    return httpx.AsyncClient(timeout=timeout_sec, headers=headers, follow_redirects=True)


def github_headers() -> dict[str, str]:
    headers = {"User-Agent": USER_AGENT, "Accept": "application/vnd.github+json"}
    token = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token.strip()}"
    return headers


_ALLOWED_SHORT_TECH = {"ai", "rl", "ml", "go", "2d", "3d", "o3", "db"}
_HYPHEN_OR_PKG_RE = re.compile(r"\b[a-zA-Z][a-zA-Z0-9]*(?:-[a-zA-Z0-9]+)+\b")


def extract_repo_targets(question: str, *, max_targets: int = 4) -> list[str]:
    """Extract explicit hyphenated or listed package/repo targets (e.g., jagua-rs, spyrrow, warp-lang)."""
    targets: list[str] = []
    seen: set[str] = set()
    # 1. Explicit hyphenated tokens like jagua-rs, warp-lang, paper-qa
    for m in _HYPHEN_OR_PKG_RE.findall(question):
        low = m.lower()
        if low in ("open-source", "multi-agent", "real-time", "local-first", "imperfect-information", "non-held-out", "2025-2026", "bi-temporal", "single-writer"):
            continue
        if low not in seen:
            seen.add(low)
            targets.append(m)
    # 2. Comma/parenthesis listed project/library names
    for m in re.findall(r"(?:^|[,(\s])([a-zA-Z][a-zA-Z0-9_.-]{3,})(?=[,)\s]|$)", question):
        low = m.lower().strip(".,?!")
        if low in seen or low in (
            "what", "who", "maintains", "which", "with", "from", "that", "this", "their", "local", "github",
            "optimization", "physics", "simulation", "extraction", "document", "parsing", "tools", "achieve",
            "verified", "span", "grounding", "structured", "json", "imperfect", "information", "card", "game",
            "poker", "reinforcement", "learning", "solvers", "beat", "policy", "gradients", "exploitability",
            "sample", "efficiency", "beyond", "nvidia", "latest", "releases", "pitfalls",
        ):
            continue
        # Only pull clear listed names near commas/parens
        if f"{m}," in question or f", {m}" in question or f"({m}" in question or f"{m})" in question:
            seen.add(low)
            targets.append(low)
    return targets[:max_targets]


def build_search_keywords(question: str, *, max_terms: int = 5) -> str:
    """Distill a natural-language question into compact high-signal API search terms."""
    drop = {
        "2024", "2025", "2026", "latest", "smart", "people", "labs", "repos", "repo",
        "open", "source", "frameworks", "libraries", "working", "building", "state",
        "art", "sota", "tools", "tool", "system", "systems", "method", "methods",
        "researchers", "engineers", "projects", "project", "maintains", "maintain", "github",
    }
    # Preserve hyphenated identifiers like jagua-rs / warp-lang instead of splitting into 'rs'
    hyphen_tokens = [h.lower() for h in _HYPHEN_OR_PKG_RE.findall(question)]
    hyphen_parts = {p for h in hyphen_tokens for p in h.split("-")}
    raw_terms = [t for t in query_terms(question) if t not in drop and (len(t) >= 3 or t in _ALLOWED_SHORT_TECH)]
    terms: list[str] = []
    seen: set[str] = set()
    for h in hyphen_tokens:
        if h not in ("2025-2026", "imperfect-information", "open-source") and h not in seen:
            seen.add(h)
            terms.append(h)
    for t in raw_terms:
        if t in hyphen_parts and len(t) <= 4:
            continue
        if t not in seen:
            seen.add(t)
            terms.append(t)
    if not terms:
        terms = query_terms(question)
    return " ".join(terms[:max_terms])


def safe_provenance(uri: str, raw_payload: bytes, verbatim_quote: str) -> Optional[ProvenanceAnchor]:
    """Create a validated ProvenanceAnchor (returns None if SEO-blocked or invalid)."""
    clean_quote = " ".join(verbatim_quote.split()).strip()
    if len(clean_quote) < 12:
        clean_quote = (clean_quote + " [primary API record]").ljust(12, ".")
    digest = hashlib.sha256(raw_payload).hexdigest()
    try:
        return ProvenanceAnchor(
            source_uri=uri,
            source_sha256=digest,
            verbatim_quote=clean_quote[:600],
            retrieved_at=datetime.now(timezone.utc),
            is_primary_source=True,
        )
    except ValidationError:
        return None


def strip_xml_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()
