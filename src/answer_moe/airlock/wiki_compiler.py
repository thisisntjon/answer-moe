"""Karpathy LLM Wiki + Obsidian Discourse Graphs (Q->C->E+Caveat) Markdown compiler (M5)."""

from __future__ import annotations

import json
import sqlite3
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

from answer_moe.config import get_wiki_dir
from answer_moe.federation.inventory_store import DEFAULT_LIVING_DB

DEFAULT_WIKI_DIR = get_wiki_dir()


def _safe_filename(ident: str) -> str:
    return "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in ident)[:100]


def compile_wiki(
    *,
    db_path: Path = DEFAULT_LIVING_DB,
    wiki_dir: Path = DEFAULT_WIKI_DIR,
) -> dict[str, int]:
    """Compile living_inventory.db into Git-tracked Obsidian Markdown pages & Datasette metadata."""
    for sub in ("People", "Claims", "Tabu"):
        (wiki_dir / sub).mkdir(parents=True, exist_ok=True)

    con = sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    try:
        people = [dict(r) for r in con.execute("SELECT * FROM people_profiles ORDER BY pillar, entity_id").fetchall()]
        records = [dict(r) for r in con.execute("SELECT * FROM verified_records ORDER BY valid_at DESC, record_id").fetchall()]
        tabus = [dict(r) for r in con.execute("SELECT * FROM tabu_rules ORDER BY tabu_id").fetchall()]
    finally:
        con.close()

    today = date.today()
    for p in people:
        urls = json.loads(p["watch_urls_json"])
        mods = json.loads(p["target_modules_json"])
        stale = (today - date.fromisoformat(str(p["valid_at"])[:10])).days > int(p["ttl_days"])
        md = "\n".join(
            [
                "---",
                f"entity_id: {p['entity_id']}",
                f"pillar: {p['pillar']}",
                f"claim_truth: {p['claim_truth']}",
                f"valid_at: {p['valid_at']}",
                f"ttl_days: {p['ttl_days']}",
                f"stale: {str(stale).lower()}",
                "---",
                "",
                f"# {p['name']}",
                "",
                f"- **License:** `{p['license']}`",
                f"- **Target Modules:** {', '.join(f'`{m}`' for m in mods)}",
                f"- **Hardware Fit (RTX 4070 SUPER 12 GB):** {p['hardware_fit']}",
                "",
                "## Pattern to Borrow & Combine",
                p["borrow_pattern"],
                "",
                "## Watch Feeds & Primary Sources",
                *[f"- {u}" for u in urls],
                "",
            ]
        )
        (wiki_dir / "People" / f"{_safe_filename(p['entity_id'])}.md").write_text(md, encoding="utf-8")

    for rec in records:
        caveats: list[str] = json.loads(rec["caveats_json"] or "[]")
        md = "\n".join(
            [
                "---",
                f"record_id: {rec['record_id']}",
                f"record_type: {rec['record_type']}",
                f"memory_network: {rec['memory_network']}",
                f"claim_truth: {rec['claim_truth']}",
                f"epistemic_state: {rec['epistemic_state']}",
                f"entailment_verdict: {rec['entailment_verdict']}",
                f"valid_at: {rec['valid_at']}",
                f"invalid_at: {rec['invalid_at'] or 'null'}",
                f"superseded_by: {rec['superseded_by'] or 'null'}",
                f"ttl_days: {rec['ttl_days']}",
                "---",
                "",
                f"# {rec['record_id']} ({rec['epistemic_state']})",
                "",
                "## Claim (C)",
                rec["statement"],
                "",
                "## Scope & Boundary Conditions",
                rec["scope"],
                "",
                "## Falsifier",
                rec["falsifier"],
                "",
                "## Verbatim Primary Evidence (E / S)",
                f"> {rec['verbatim_quote']}",
                "",
                f"- **Primary Source:** {rec['source_uri']}",
                f"- **CAS SHA-256:** `{rec['source_sha256']}`",
                f"- **Entailment Verifier:** `{rec['entailment_verifier']}` (`{rec['entailment_verdict']}`)",
                "",
                "## Caveats",
                *([f"- {c}" for c in caveats] if caveats else ["- None recorded."]),
                "",
            ]
        )
        (wiki_dir / "Claims" / f"{_safe_filename(rec['record_id'])}.md").write_text(md, encoding="utf-8")

    for t in tabus:
        md = "\n".join(
            [
                "---",
                f"tabu_id: {t['tabu_id']}",
                f"severity: {t['severity']}",
                "---",
                "",
                f"# {t['tabu_id']} — {t['name']}",
                "",
                f"- **Empirical Evidence:** {t['empirical_source']}",
                f"- **Forbidden Anti-Pattern:** {t['forbidden_pattern']}",
                f"- **Mandatory Guardrail:** {t['mandatory_guardrail']}",
                "",
            ]
        )
        (wiki_dir / "Tabu" / f"{_safe_filename(t['tabu_id'])}.md").write_text(md, encoding="utf-8")

    active_recs = [r for r in records if not r["invalid_at"] and not r["expired_at"]]
    superseded_recs = [r for r in records if r["invalid_at"] or r["expired_at"]]
    index_lines = [
        "# SSR Living Knowledge Inventory (Compiled Wiki)",
        "",
        f"*Compiled: {datetime.now(timezone.utc).isoformat()} | Epistemic Charter: `claim_truth = not_assessed`*",
        "",
        f"- **Active Tracked Researchers & Labs:** {len(people)}",
        f"- **Active Verified Records:** {len(active_recs)} ({len(superseded_recs)} bi-temporally superseded)",
        f"- **Active TABU-MOE Negative Constraints:** {len(tabus)}",
        "",
        "## Active Verified Claims",
        *(
            [f"- [[Claims/{_safe_filename(r['record_id'])}]] (`{r['valid_at']}`): {r['statement'][:120]}" for r in active_recs]
            if active_recs
            else ["- *No verified claims admitted yet; run M5 Airlock.*"]
        ),
        "",
        "## Tracked Researchers & Labs",
        *[f"- [[People/{_safe_filename(p['entity_id'])}]] — **{p['name']}** (`{p['pillar']}`)" for p in people],
        "",
        "## Active TABU-MOE Immune Constraints",
        *[f"- [[Tabu/{_safe_filename(t['tabu_id'])}]] — **{t['name']}** (`{t['severity']}`)" for t in tabus],
        "",
    ]
    (wiki_dir / "INDEX.md").write_text("\n".join(index_lines), encoding="utf-8")

    # Emit clean Datasette read-only metadata companion
    datasette_meta: dict[str, Any] = {
        "title": "SSR Living Knowledge Inventory",
        "description": "Bi-temporal non-claiming knowledge inventory (Graphiti + Hindsight + TheLibrary).",
        "databases": {
            db_path.stem: {
                "tables": {
                    "people_profiles": {"sort": "pillar"},
                    "verified_records": {"sort_desc": "valid_at"},
                    "tabu_rules": {"sort": "tabu_id"},
                }
            }
        },
    }
    (db_path.parent / "datasette_metadata.json").write_text(json.dumps(datasette_meta, indent=2), encoding="utf-8")
    return {"people": len(people), "claims": len(records), "tabus": len(tabus)}
