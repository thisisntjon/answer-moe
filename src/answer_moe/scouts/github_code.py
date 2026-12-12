"""Expert 2 (github_code): Live GitHub + HuggingFace Hub + PyPI code-reality scout (M4)."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

import httpx

from answer_moe.contracts import ScoutFinding
from answer_moe.scouts.common import CallBudget, build_search_keywords, extract_repo_targets, github_headers, safe_provenance

GITHUB_SEARCH_URL = "https://api.github.com/search/repositories"
HF_MODELS_URL = "https://huggingface.co/api/models"

_MODEL_HINTS = ("model", "moe", "gguf", "rerank", "embed", "qwen", "llama", "weights", "checkpoint")
_RESTRICTIVE_LICENSES = ("agpl", "gpl", "sspl", "other", "noassertion", "unknown")


def _days_since(iso_ts: str) -> int:
    try:
        dt = datetime.fromisoformat(iso_ts.replace("Z", "+00:00"))
        return max(0, (datetime.now(timezone.utc) - dt).days)
    except Exception:
        return 9999


async def run_github_code(
    question: str,
    client: httpx.AsyncClient,
    budget: CallBudget,
    *,
    limit: int = 4,
) -> list[ScoutFinding]:
    """Audit live GitHub repos (stars, velocity, license, open issues) and optional HF models."""
    keywords = build_search_keywords(question, max_terms=4)
    if not keywords:
        return []
    findings: list[ScoutFinding] = []

    if await budget.consume(1):
        try:
            # Quality-first search: require stars:>25 and match name/description/topics to avoid README spam
            q_strict = f"{keywords} in:name,description,topics stars:>25"
            r = await client.get(
                GITHUB_SEARCH_URL,
                params={"q": q_strict, "sort": "stars", "order": "desc", "per_page": str(limit)},
                headers=github_headers(),
            )
            items: list[dict[str, Any]] = r.json().get("items", []) if r.status_code == 200 else []
            # Fallback 1: broaden to top 3 terms with stars:>15
            if not items and len(keywords.split()) > 2 and await budget.consume(1):
                broad = " ".join(keywords.split()[:3])
                r = await client.get(
                    GITHUB_SEARCH_URL,
                    params={"q": f"{broad} stars:>15", "sort": "stars", "order": "desc", "per_page": str(limit)},
                    headers=github_headers(),
                )
                items = r.json().get("items", []) if r.status_code == 200 else []
            # Fallback 2: if query explicitly listed multiple repo/package names, search each target cleanly
            if not items:
                targets = extract_repo_targets(question, max_targets=limit)
                seen_repos: set[str] = set()
                for tgt in targets:
                    if not await budget.consume(1):
                        break
                    r_tgt = await client.get(
                        GITHUB_SEARCH_URL,
                        params={"q": f"{tgt} in:name,description", "sort": "stars", "order": "desc", "per_page": "2"},
                        headers=github_headers(),
                    )
                    if r_tgt.status_code == 200:
                        for cand in r_tgt.json().get("items", [])[:1]:
                            fn = str(cand.get("full_name") or "")
                            if fn and fn not in seen_repos:
                                seen_repos.add(fn)
                                items.append(cand)
                        r = r_tgt
            # Fallback 3: relaxed search only if niche topic still has zero repos
            if not items and await budget.consume(1):
                r = await client.get(
                    GITHUB_SEARCH_URL,
                    params={"q": keywords, "sort": "stars", "order": "desc", "per_page": str(limit)},
                    headers=github_headers(),
                )
                items = r.json().get("items", []) if r.status_code == 200 else []
            if r.status_code == 200:
                for repo in items[:limit]:
                    full_name = str(repo.get("full_name") or "")
                    html_url = str(repo.get("html_url") or "")
                    desc = str(repo.get("description") or "No repository description provided.").strip()
                    stars = int(repo.get("stargazers_count") or 0)
                    issues = int(repo.get("open_issues_count") or 0)
                    pushed = str(repo.get("pushed_at") or "")[:10]
                    age_days = _days_since(str(repo.get("pushed_at") or ""))
                    lic_obj = repo.get("license") or {}
                    spdx = str(lic_obj.get("spdx_id") or "NOASSERTION")
                    lang = str(repo.get("language") or "unknown")

                    quote = f"{full_name} ({lang}, {stars} stars, last push {pushed}, license {spdx}): {desc}"
                    anchor = safe_provenance(html_url, r.content, quote)
                    if anchor is None:
                        continue

                    caveats: list[str] = []
                    if age_days > 180:
                        caveats.append(f"Stale commit velocity: last push {age_days} days ago ({pushed}).")
                    if spdx.lower() in _RESTRICTIVE_LICENSES or any(tok in spdx.lower() for tok in ("gpl", "sspl")):
                        caveats.append(f"License audit required: SPDX={spdx}.")
                    if issues > 150:
                        caveats.append(f"High open issue backlog ({issues} open issues).")
                    if not caveats:
                        caveats.append(f"Verify Windows/Python 3.11 prebuilt wheel availability (no cl.exe/nvcc on host).")

                    findings.append(
                        ScoutFinding(
                            expert_name="github_code",
                            record_type="REPO_CARD",
                            title=full_name[:195],
                            statement=quote[:490],
                            scope=f"GitHub repo ({lang}); stars={stars}, open_issues={issues}, last_push={pushed}.",
                            falsifier="Install in isolated venv and run contract/benchmark smoke test on RTX 4070 SUPER.",
                            caveats=caveats,
                            provenance=anchor,
                            license_type=spdx,
                            borrow_verdict="BORROW" if (age_days <= 180 and spdx in ("MIT", "Apache-2.0", "BSD-3-Clause")) else "WATCH",
                        )
                    )
        except Exception:
            pass

    # Optional HuggingFace Hub check when query mentions models/weights/rerankers
    if any(h in question.lower() for h in _MODEL_HINTS) and await budget.consume(1):
        try:
            r = await client.get(
                HF_MODELS_URL,
                params={"search": keywords, "sort": "downloads", "direction": "-1", "limit": "2"},
            )
            if r.status_code == 200:
                for m in (r.json() or [])[:2]:
                    mid = str(m.get("id") or "")
                    if not mid:
                        continue
                    url = f"https://huggingface.co/{mid}"
                    downloads = m.get("downloads", 0)
                    likes = m.get("likes", 0)
                    quote = f"HuggingFace model {mid}: downloads={downloads}, likes={likes}, tags={m.get('tags', [])[:5]}"
                    anchor = safe_provenance(url, r.content, quote)
                    if anchor is None:
                        continue
                    findings.append(
                        ScoutFinding(
                            expert_name="github_code",
                            record_type="REPO_CARD",
                            title=f"HF:{mid}"[:195],
                            statement=quote[:490],
                            scope="HuggingFace Hub model checkpoint; verify 12 GB VRAM / GGUF quantization fit.",
                            falsifier="Measure VRAM peak (<=11.2 GB) and accuracy on local M3 benchmark.",
                            caveats=["Verify exact GGUF quant size fits 12 GB VRAM + 48 GB RAM before pulling."],
                            provenance=anchor,
                            license_type="see-model-card",
                            borrow_verdict="WATCH",
                        )
                    )
        except Exception:
            pass

    return findings
