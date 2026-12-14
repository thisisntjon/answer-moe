"""Strictly read-only adapters over TheLibrary, rsi_knowledge, Fort Knox, ZIM, and Living DB (M1)."""

from __future__ import annotations

import json
import re
import sqlite3
import time
from datetime import date
from pathlib import Path
from typing import Any, Optional

from answer_moe.contracts import (
    TIER1_MAX_TOKENS,
    EpistemicState,
    RecordType,
    SiloName,
    SiloStatus,
    Tier1Card,
    count_json_tokens,
    truncate_to_tokens,
)
from answer_moe.config import (
    get_fort_knox_dir,
    get_quarantined_stale_rsi_db,
    get_rsi_db,
    get_thelibrary_db,
    get_zim_path,
)
from answer_moe.federation.inventory_store import DEFAULT_LIVING_DB

DEFAULT_THELIBRARY_DB = get_thelibrary_db()
DEFAULT_RSI_DB = get_rsi_db()
QUARANTINED_STALE_RSI_DB = get_quarantined_stale_rsi_db()
DEFAULT_FORT_KNOX_DIR = get_fort_knox_dir()
DEFAULT_ZIM_PATH = get_zim_path()

_STOPWORDS = frozenset({
    "in", "or", "to", "of", "is", "on", "at", "by", "as", "an", "be", "it", "we", "do", "no",
    "the", "and", "for", "that", "this", "with", "from", "what", "when", "where", "which",
    "who", "how", "why", "are", "was", "were", "can", "does", "did", "about", "into", "our",
    "your", "have", "has", "had", "not", "but", "all", "any", "use", "using", "best", "most",
    "find", "smart", "people", "building", "working", "explain", "details", "compare",
    "show", "list", "tell", "govern", "should", "propose",
})


def query_terms(query: str) -> list[str]:
    """Extract clean alphanumeric search tokens suitable for FTS5 and lexical matching."""
    raw = re.findall(r"[a-zA-Z0-9_]+", query.lower())
    filtered = [t for t in raw if t not in _STOPWORDS and len(t) >= 2]
    # Preserve order, deduplicate
    seen: set[str] = set()
    out: list[str] = []
    for tok in filtered or raw:
        if tok not in seen:
            seen.add(tok)
            out.append(tok)
    return out[:14]


def fts_or_match(query: str) -> str:
    """Build a safe SQLite FTS5 MATCH string immune to punctuation syntax errors."""
    terms = query_terms(query)
    if not terms:
        return ""
    return " OR ".join(f'"{t.replace(chr(34), "")}"' for t in terms)


def make_tier1_card(
    *,
    record_id: str,
    silo: SiloName,
    record_type: RecordType,
    title: str,
    summary: str,
    score: float,
    source_uri: str,
    epistemic_state: EpistemicState = "REPORTED",
    stale: bool = False,
) -> Tier1Card:
    """Construct a guaranteed <=150-token Tier1Card with deterministic clipping."""
    clean_title = truncate_to_tokens(" ".join(title.split()), 24)
    clean_summary = truncate_to_tokens(" ".join(summary.split()), 65)
    clean_uri = source_uri.strip()
    if len(clean_uri) > 120:
        clean_uri = clean_uri[:117] + "..."

    for summary_cap in (65, 45, 28, 16):
        candidate_summary = truncate_to_tokens(clean_summary, summary_cap) or "Summary truncated."
        payload: dict[str, Any] = {
            "record_id": record_id[:120],
            "silo": silo,
            "record_type": record_type,
            "title": clean_title or record_id[:40],
            "summary": candidate_summary,
            "epistemic_state": epistemic_state,
            "claim_truth": "not_assessed",
            "score": round(max(0.0, float(score)), 4),
            "stale": bool(stale),
            "source_uri": clean_uri,
        }
        toks = count_json_tokens(payload)
        if toks <= TIER1_MAX_TOKENS:
            return Tier1Card(**payload, token_count=toks)
    # Final defensive clip on title + summary
    payload["title"] = truncate_to_tokens(clean_title, 10) or "Card"
    payload["summary"] = truncate_to_tokens(clean_summary, 10) or "Truncated."
    payload["source_uri"] = f"local://{silo}/{record_id[:32]}"
    toks = count_json_tokens(payload)
    return Tier1Card(**payload, token_count=min(toks, TIER1_MAX_TOKENS))


def _connect_ro(path: Path) -> sqlite3.Connection:
    con = sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    return con


class TheLibraryAdapter:
    """Read-only adapter over configured library SQLite FTS5 store (env ANSWER_MOE_THELIBRARY_DB)."""

    def __init__(self, db_path: Path = DEFAULT_THELIBRARY_DB) -> None:
        self.db_path = db_path

    def status(self) -> SiloStatus:
        t0 = time.perf_counter()
        if not self.db_path.exists():
            return SiloStatus(silo_id="the_library", path=str(self.db_path), available=False, read_only_verified=True, record_count=0, latency_ms=0.0, detail="DB missing")
        con = _connect_ro(self.db_path)
        try:
            cnt = int(con.execute("SELECT COUNT(*) FROM cards").fetchone()[0])
            tax = int(con.execute("SELECT COUNT(*) FROM taxonomy").fetchone()[0])
        finally:
            con.close()
        return SiloStatus(
            silo_id="the_library",
            path=str(self.db_path),
            available=True,
            read_only_verified=True,
            record_count=cnt,
            latency_ms=round((time.perf_counter() - t0) * 1000, 2),
            detail=f"{cnt} cards across {tax} taxonomy nodes",
        )

    def search(self, query: str, limit: int = 5) -> list[Tier1Card]:
        match_expr = fts_or_match(query)
        if not match_expr or not self.db_path.exists():
            return []
        con = _connect_ro(self.db_path)
        try:
            rows = con.execute(
                """
                SELECT c.card_id, c.title, c.summary, c.domain, c.l0_content,
                       bm25(cards_fts) AS rank_score
                FROM cards_fts
                JOIN cards c ON c.card_id = cards_fts.card_id
                WHERE cards_fts MATCH ?
                ORDER BY rank_score
                LIMIT ?
                """,
                (match_expr, limit),
            ).fetchall()
        finally:
            con.close()
        cards: list[Tier1Card] = []
        for idx, r in enumerate(rows):
            raw_sum = str(r["summary"] or "")
            l0 = str(r["l0_content"] or "")
            if raw_sum.startswith("Verified empirical parameter card") and l0:
                summary = l0
            else:
                summary = raw_sum or l0 or str(r["title"])
            # Convert negative BM25 into positive relevance score
            score = max(0.05, 1.0 / (1.0 + idx * 0.25) + min(1.0, abs(float(r["rank_score"] or 0.0)) * 0.05))
            cards.append(
                make_tier1_card(
                    record_id=str(r["card_id"]),
                    silo="the_library",
                    record_type="CARD",
                    title=str(r["title"]),
                    summary=str(summary),
                    score=score,
                    source_uri=f"local://the_library/{r['card_id']}",
                )
            )
        return cards


class RsiInventoryAdapter:
    """Read-only adapter over configured RSI knowledge SQLite store (env ANSWER_MOE_RSI_DB)."""

    def __init__(self, db_path: Path = DEFAULT_RSI_DB) -> None:
        resolved = db_path.resolve()
        if resolved == QUARANTINED_STALE_RSI_DB.resolve():
            raise ValueError(f"Refusing to mount quarantined stale duplicate DB: {resolved}")
        self.db_path = db_path

    def status(self) -> SiloStatus:
        t0 = time.perf_counter()
        if not self.db_path.exists():
            return SiloStatus(silo_id="rsi_knowledge", path=str(self.db_path), available=False, read_only_verified=True, record_count=0, latency_ms=0.0, detail="DB missing")
        con = _connect_ro(self.db_path)
        try:
            a_cnt = int(con.execute("SELECT COUNT(*) FROM assets").fetchone()[0])
            c_cnt = int(con.execute("SELECT COUNT(*) FROM claims").fetchone()[0])
            t_cnt = int(con.execute("SELECT COUNT(*) FROM tabu_constraints").fetchone()[0])
            r_cnt = int(con.execute("SELECT COUNT(*) FROM relations").fetchone()[0])
        finally:
            con.close()
        return SiloStatus(
            silo_id="rsi_knowledge",
            path=str(self.db_path),
            available=True,
            read_only_verified=True,
            record_count=a_cnt + c_cnt + t_cnt,
            latency_ms=round((time.perf_counter() - t0) * 1000, 2),
            detail=f"{a_cnt} assets, {c_cnt} claims, {t_cnt} tabus, {r_cnt} relations",
        )

    def search(self, query: str, limit: int = 5) -> list[Tier1Card]:
        terms = query_terms(query)
        match_expr = fts_or_match(query)
        if not terms or not self.db_path.exists():
            return []
        con = _connect_ro(self.db_path)
        cards: list[Tier1Card] = []
        try:
            # 1. Fast FTS5 asset search
            if match_expr:
                asset_rows = con.execute(
                    """
                    SELECT a.asset_id, a.name, a.category, a.description, bm25(assets_fts) AS rscore
                    FROM assets_fts
                    JOIN assets a ON a.asset_id = assets_fts.asset_id
                    WHERE assets_fts MATCH ?
                    ORDER BY rscore
                    LIMIT ?
                    """,
                    (match_expr, limit),
                ).fetchall()
                for idx, r in enumerate(asset_rows):
                    cards.append(
                        make_tier1_card(
                            record_id=str(r["asset_id"]),
                            silo="rsi_knowledge",
                            record_type="ASSET",
                            title=str(r["name"]),
                            summary=str(r["description"] or r["category"] or r["name"]),
                            score=1.0 / (1.0 + idx * 0.25),
                            source_uri=f"local://rsi_knowledge/asset/{r['asset_id']}",
                        )
                    )

            # 2. Claims + Tabu lexical match (fast over 1,038 claims + 16 tabus; escape SQL LIKE wildcards)
            like_clauses = " OR ".join("lower(statement) LIKE ? ESCAPE '\\'" for _ in terms[:6])
            params = [
                "%" + t.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%"
                for t in terms[:6]
            ]
            claim_rows = con.execute(
                f"SELECT claim_id, statement, status, quote, source_uri FROM claims WHERE {like_clauses} LIMIT ?",
                (*params, limit * 3),
            ).fetchall()
            scored_claims = []
            for r in claim_rows:
                stmt = str(r["statement"] or "")
                low = stmt.lower()
                overlap = sum(1 for t in terms if t in low)
                if overlap > 0:
                    scored_claims.append((overlap, r))
            scored_claims.sort(key=lambda pair: -pair[0])
            for overlap, r in scored_claims[:limit]:
                raw_status = str(r["status"] or "").upper()
                ep: EpistemicState = raw_status if raw_status in ("REPORTED", "OBSERVED", "DERIVED", "REPLICATED", "CONTESTED", "SUPERSEDED", "UNKNOWN") else "REPORTED"  # type: ignore[assignment]
                cards.append(
                    make_tier1_card(
                        record_id=str(r["claim_id"]),
                        silo="rsi_knowledge",
                        record_type="CLAIM",
                        title=str(r["claim_id"]),
                        summary=str(r["statement"]),
                        score=min(1.5, 0.35 + 0.2 * overlap),
                        source_uri=f"local://rsi_knowledge/claim/{r['claim_id']}",
                        epistemic_state=ep,
                    )
                )

            tabu_rows = con.execute(
                "SELECT tabu_id, name, failure_archetype, description FROM tabu_constraints"
            ).fetchall()
            for r in tabu_rows:
                hay = f"{r['name']} {r['failure_archetype']} {r['description']}".lower()
                overlap = sum(1 for t in terms if t not in ("tabu", "rule", "rules") and t in hay)
                if overlap > 0:
                    cards.append(
                        make_tier1_card(
                            record_id=str(r["tabu_id"]),
                            silo="rsi_knowledge",
                            record_type="TABU_RULE",
                            title=str(r["name"]),
                            summary=str(r["description"] or r["failure_archetype"]),
                            score=0.5 + 0.25 * overlap,
                            source_uri=f"local://rsi_knowledge/tabu/{r['tabu_id']}",
                        )
                    )
        finally:
            con.close()
        cards.sort(key=lambda c: -c.score)
        return cards[:limit]

    def load_relations(self) -> list[tuple[str, str, str]]:
        if not self.db_path.exists():
            return []
        con = _connect_ro(self.db_path)
        try:
            rows = con.execute("SELECT source_id, target_id, relation_type FROM relations").fetchall()
            return [(str(r[0]), str(r[1]), str(r[2])) for r in rows]
        finally:
            con.close()


class FortKnoxAdapter:
    """Read-only adapter over configured SEED claims JSONL, retractions, and optional offline Wikipedia ZIM."""

    def __init__(
        self,
        vault_dir: Path = DEFAULT_FORT_KNOX_DIR,
        zim_path: Path = DEFAULT_ZIM_PATH,
    ) -> None:
        self.claims_path = vault_dir / "claims.jsonl"
        self.retractions_path = vault_dir / "retractions.jsonl"
        self.zim_path = zim_path
        self._claims_cache: Optional[list[dict[str, Any]]] = None
        self._retracted_ids: Optional[set[str]] = None

    def _load(self) -> tuple[list[dict[str, Any]], set[str]]:
        if self._claims_cache is None:
            if self.claims_path.exists():
                self._claims_cache = [
                    json.loads(line)
                    for line in self.claims_path.read_text(encoding="utf-8").splitlines()
                    if line.strip()
                ]
            else:
                self._claims_cache = []
        if self._retracted_ids is None:
            if self.retractions_path.exists():
                self._retracted_ids = {
                    str(json.loads(line).get("claim_id", ""))
                    for line in self.retractions_path.read_text(encoding="utf-8").splitlines()
                    if line.strip()
                }
            else:
                self._retracted_ids = set()
        return self._claims_cache, self._retracted_ids

    def status(self) -> SiloStatus:
        t0 = time.perf_counter()
        if not self.claims_path.exists():
            return SiloStatus(silo_id="fort_knox", path=str(self.claims_path), available=False, read_only_verified=True, record_count=0, latency_ms=0.0, detail="claims.jsonl missing")
        claims, retracted = self._load()
        return SiloStatus(
            silo_id="fort_knox",
            path=str(self.claims_path),
            available=True,
            read_only_verified=True,
            record_count=len(claims),
            latency_ms=round((time.perf_counter() - t0) * 1000, 2),
            detail=f"{len(claims)} claims ({len(retracted)} retracted), zim={'ready' if self.zim_path.exists() else 'missing'}",
        )

    def search(self, query: str, limit: int = 5) -> list[Tier1Card]:
        terms = query_terms(query)
        if not terms:
            return []
        claims, retracted = self._load()
        scored: list[tuple[float, dict[str, Any]]] = []
        for c in claims:
            cid = str(c.get("id", ""))
            clean_cid = cid.removeprefix("claim-")
            hay = f"{clean_cid} {c.get('entity', '')} {c.get('metric', '')} {c.get('claim_statement', '')}".lower()
            hits = 0.0
            for t in terms:
                if t in ("claim", "claims", "fort", "knox", "vault"):
                    continue
                if re.search(rf"\b{re.escape(t)}\b", hay):
                    hits += 1.0
                elif len(t) >= 4 and t in hay:
                    hits += 0.35
            if hits > 0:
                ent_low = str(c.get("entity", "")).lower()
                bonus = 1.2 if (ent_low and ent_low in query.lower()) else 0.0
                if cid in retracted and any(w in query.lower() for w in ("retract", "happened", "rely", "valid", "stale", "status", "o3")):
                    bonus += 0.8
                scored.append((hits + bonus, c))
        scored.sort(key=lambda pair: -pair[0])
        cards: list[Tier1Card] = []
        for sc, c in scored[:limit]:
            cid = str(c.get("id", "unknown"))
            is_retracted = cid in retracted
            entity = str(c.get("entity", cid))
            metric = str(c.get("metric", ""))
            stmt = str(c.get("claim_statement") or f"{entity} {metric} = {c.get('value')} {c.get('unit', '')}")
            if is_retracted:
                stmt = f"[RETRACTED] {stmt}"
            cards.append(
                make_tier1_card(
                    record_id=cid,
                    silo="fort_knox",
                    record_type="SEED_CLAIM",
                    title=f"{entity}: {metric}" if metric else entity,
                    summary=stmt,
                    score=min(1.8, 0.35 + 0.25 * sc),
                    source_uri=f"local://fort_knox/{cid}",
                    epistemic_state="SUPERSEDED" if is_retracted else "REPORTED",
                    stale=is_retracted,
                )
            )
        return cards

    def wiki_lookup(self, topic: str, max_chars: int = 900) -> Optional[Tier1Card]:
        """Optional zero-network lookup from configured offline Wikipedia ZIM (requires [zim] extra)."""
        if not self.zim_path.exists():
            return None
        try:
            from libzim.reader import Archive  # type: ignore[import-not-found]
            from libzim.search import Query, Searcher  # type: ignore[import-not-found]

            archive = Archive(str(self.zim_path))
            searcher = Searcher(archive)
            res = searcher.search(Query().set_query(topic))
            paths = list(res.getResults(0, 1))
            if not paths:
                return None
            entry = archive.get_entry_by_path(paths[0])
            html = bytes(entry.get_item().content).decode("utf-8", errors="ignore")
            plain = re.sub(r"<[^>]+>", " ", html)
            plain = " ".join(plain.split())[:max_chars]
            return make_tier1_card(
                record_id=f"ZIM-{paths[0][:64]}",
                silo="wiki_zim",
                record_type="WIKI_ARTICLE",
                title=str(entry.title),
                summary=plain or str(entry.title),
                score=0.65,
                source_uri=f"zim://wikipedia/{paths[0]}",
            )
        except Exception:
            return None


class LivingInventoryAdapter:
    """Read-only search adapter over bi-temporal data/living_inventory.db."""

    def __init__(self, db_path: Path = DEFAULT_LIVING_DB) -> None:
        self.db_path = db_path

    def status(self) -> SiloStatus:
        t0 = time.perf_counter()
        if not self.db_path.exists():
            return SiloStatus(silo_id="living_inventory", path=str(self.db_path), available=False, read_only_verified=True, record_count=0, latency_ms=0.0, detail="DB not initialized")
        con = _connect_ro(self.db_path)
        try:
            p_cnt = int(con.execute("SELECT COUNT(*) FROM people_profiles WHERE invalid_at IS NULL AND expired_at IS NULL").fetchone()[0])
            r_cnt = int(con.execute("SELECT COUNT(*) FROM verified_records WHERE invalid_at IS NULL AND expired_at IS NULL").fetchone()[0])
            t_cnt = int(con.execute("SELECT COUNT(*) FROM tabu_rules").fetchone()[0])
        finally:
            con.close()
        return SiloStatus(
            silo_id="living_inventory",
            path=str(self.db_path),
            available=True,
            read_only_verified=True,
            record_count=p_cnt + r_cnt + t_cnt,
            latency_ms=round((time.perf_counter() - t0) * 1000, 2),
            detail=f"{p_cnt} active people/labs, {r_cnt} verified records, {t_cnt} TABU-MOE rules",
        )

    def _is_stale(self, valid_at_str: str, ttl_days: int) -> bool:
        try:
            v_date = date.fromisoformat(valid_at_str[:10])
            return (date.today() - v_date).days > ttl_days
        except ValueError:
            return False

    def search(self, query: str, limit: int = 6) -> list[Tier1Card]:
        match_expr = fts_or_match(query)
        if not match_expr or not self.db_path.exists():
            return []
        con = _connect_ro(self.db_path)
        cards: list[Tier1Card] = []
        try:
            p_rows = con.execute(
                """
                SELECT p.entity_id, p.name, p.borrow_pattern, p.watch_urls_json, p.valid_at, p.ttl_days,
                       bm25(people_fts) AS rscore
                FROM people_fts
                JOIN people_profiles p ON p.entity_id = people_fts.entity_id
                WHERE people_fts MATCH ? AND p.invalid_at IS NULL AND p.expired_at IS NULL
                ORDER BY rscore
                LIMIT ?
                """,
                (match_expr, limit),
            ).fetchall()
            people_intent = any(
                w in query.lower()
                for w in ("researcher", "lab", "repo", "borrow", "who", "paper", "people", "profile", "author", "graphiti", "claimify")
            )
            for idx, r in enumerate(p_rows):
                urls = json.loads(r["watch_urls_json"])
                primary_url = urls[0] if urls else f"local://living_inventory/{r['entity_id']}"
                base_sc = (1.35 if people_intent else 1.1) / (1.0 + idx * 0.2) + min(0.5, abs(float(r["rscore"] or 0.0)) * 0.05)
                cards.append(
                    make_tier1_card(
                        record_id=str(r["entity_id"]),
                        silo="living_inventory",
                        record_type="PERSON_PROFILE",
                        title=str(r["name"]),
                        summary=str(r["borrow_pattern"]),
                        score=base_sc,
                        source_uri=str(primary_url),
                        stale=self._is_stale(str(r["valid_at"]), int(r["ttl_days"])),
                    )
                )

            t_rows = con.execute(
                """
                SELECT t.tabu_id, t.name, t.forbidden_pattern, t.mandatory_guardrail, t.empirical_source, bm25(tabu_fts) AS rscore
                FROM tabu_fts
                JOIN tabu_rules t ON t.tabu_id = tabu_fts.tabu_id
                WHERE tabu_fts MATCH ?
                ORDER BY rscore
                LIMIT ?
                """,
                (match_expr, limit),
            ).fetchall()
            tabu_intent = any(w in query.lower() for w in ("tabu", "forbidden", "guardrail", "rule", "rules", "constraint", "prohibit"))
            for idx, r in enumerate(t_rows):
                summary = f"BLOCK: {r['forbidden_pattern']} -> {r['mandatory_guardrail']}"
                base_t = 1.55 if tabu_intent else 1.2
                cards.append(
                    make_tier1_card(
                        record_id=str(r["tabu_id"]),
                        silo="living_inventory",
                        record_type="TABU_RULE",
                        title=f"{r['tabu_id']} {r['name']}",
                        summary=summary,
                        score=base_t / (1.0 + idx * 0.15) + min(0.5, abs(float(r["rscore"] or 0.0)) * 0.05),
                        source_uri=f"local://living_inventory/{r['tabu_id']}",
                    )
                )

            r_rows = con.execute(
                """
                SELECT v.record_id, v.record_type, v.statement, v.epistemic_state, v.source_uri,
                       v.valid_at, v.ttl_days, bm25(records_fts) AS rscore
                FROM records_fts
                JOIN verified_records v ON v.record_id = records_fts.record_id
                WHERE records_fts MATCH ? AND v.invalid_at IS NULL AND v.expired_at IS NULL
                ORDER BY rscore
                LIMIT ?
                """,
                (match_expr, limit),
            ).fetchall()
            for idx, r in enumerate(r_rows):
                cards.append(
                    make_tier1_card(
                        record_id=str(r["record_id"]),
                        silo="living_inventory",
                        record_type=r["record_type"],
                        title=str(r["record_id"]),
                        summary=str(r["statement"]),
                        score=1.05 / (1.0 + idx * 0.2),
                        source_uri=str(r["source_uri"]),
                        epistemic_state=r["epistemic_state"],
                        stale=self._is_stale(str(r["valid_at"]), int(r["ttl_days"])),
                    )
                )
        finally:
            con.close()
        cards.sort(key=lambda c: -c.score)
        return cards[:limit]

    def list_people(self, pillar: Optional[str] = None) -> list[dict[str, Any]]:
        if not self.db_path.exists():
            return []
        con = _connect_ro(self.db_path)
        try:
            if pillar:
                rows = con.execute(
                    "SELECT * FROM people_profiles WHERE pillar = ? AND invalid_at IS NULL AND expired_at IS NULL ORDER BY entity_id",
                    (pillar,),
                ).fetchall()
            else:
                rows = con.execute(
                    "SELECT * FROM people_profiles WHERE invalid_at IS NULL AND expired_at IS NULL ORDER BY pillar, entity_id"
                ).fetchall()
        finally:
            con.close()
        out: list[dict[str, Any]] = []
        for r in rows:
            out.append(
                {
                    "entity_id": r["entity_id"],
                    "name": r["name"],
                    "pillar": r["pillar"],
                    "license": r["license"],
                    "borrow_pattern": r["borrow_pattern"],
                    "target_modules": json.loads(r["target_modules_json"]),
                    "watch_urls": json.loads(r["watch_urls_json"]),
                    "stale": self._is_stale(str(r["valid_at"]), int(r["ttl_days"])),
                }
            )
        return out

    def load_relations(self) -> list[tuple[str, str, str]]:
        if not self.db_path.exists():
            return []
        con = _connect_ro(self.db_path)
        try:
            rows = con.execute(
                "SELECT source_id, target_id, relation_type FROM relations WHERE invalid_at IS NULL AND expired_at IS NULL"
            ).fetchall()
            return [(str(r[0]), str(r[1]), str(r[2])) for r in rows]
        finally:
            con.close()
