"""Federated cross-silo RRF retrieval + on-demand HippoRAG 2 CPU PPR (M1)."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import networkx as nx

from answer_moe.contracts import SiloStatus, TabuGate, Tier1Card, load_rsi_tabus_readonly
from answer_moe.federation.adapters import (
    DEFAULT_FORT_KNOX_DIR,
    DEFAULT_RSI_DB,
    DEFAULT_THELIBRARY_DB,
    DEFAULT_ZIM_PATH,
    FortKnoxAdapter,
    LivingInventoryAdapter,
    RsiInventoryAdapter,
    TheLibraryAdapter,
)
from answer_moe.federation.inventory_store import DEFAULT_LIVING_DB


@dataclass(frozen=True)
class FederatedSearchResult:
    """Unified multi-silo retrieval output with latency and optional PPR neighbors."""

    query: str
    cards: list[Tier1Card]
    ppr_neighbors: list[tuple[str, float]]
    elapsed_ms: float
    silos_queried: tuple[str, ...]


class FederatedRetriever:
    """Single read-only federation gateway across all local silos (<50 ms FTS5)."""

    def __init__(
        self,
        *,
        the_library_db: Path = DEFAULT_THELIBRARY_DB,
        rsi_db: Path = DEFAULT_RSI_DB,
        fort_knox_dir: Path = DEFAULT_FORT_KNOX_DIR,
        zim_path: Path = DEFAULT_ZIM_PATH,
        living_db: Path = DEFAULT_LIVING_DB,
    ) -> None:
        self.the_library = TheLibraryAdapter(the_library_db)
        self.rsi = RsiInventoryAdapter(rsi_db)
        self.fort_knox = FortKnoxAdapter(fort_knox_dir, zim_path)
        self.living = LivingInventoryAdapter(living_db)
        self._graph_cache: Optional[nx.Graph] = None

    def health(self) -> list[SiloStatus]:
        return [
            self.the_library.status(),
            self.rsi.status(),
            self.fort_knox.status(),
            self.living.status(),
        ]

    def tabu_gate(self) -> TabuGate:
        return TabuGate(extra_rules=load_rsi_tabus_readonly(self.rsi.db_path))

    def _relation_graph(self) -> nx.Graph:
        if self._graph_cache is None:
            g = nx.Graph()
            for src, dst, rel in self.rsi.load_relations() + self.living.load_relations():
                g.add_edge(src, dst, relation=rel)
            self._graph_cache = g
        return self._graph_cache

    def ppr_expand(self, seed_ids: list[str], top_k: int = 5) -> list[tuple[str, float]]:
        """On-demand HippoRAG 2-style in-memory Personalized PageRank (<20 ms CPU)."""
        g = self._relation_graph()
        present = [s for s in seed_ids if s in g]
        if not present:
            return []
        personalization = {node: (1.0 / len(present) if node in present else 0.0) for node in g.nodes}
        scores = nx.pagerank(g, alpha=0.85, personalization=personalization, max_iter=150, tol=1e-3)
        seed_set = set(present)
        neighbors = [(n, round(float(sc), 5)) for n, sc in scores.items() if n not in seed_set and sc > 0.0]
        neighbors.sort(key=lambda pair: -pair[1])
        return neighbors[:top_k]

    def search(
        self,
        query: str,
        *,
        limit: int = 8,
        per_silo: int = 5,
        use_ppr: bool = False,
        include_wiki: bool = False,
    ) -> FederatedSearchResult:
        t0 = time.perf_counter()
        buckets = [
            ("living_inventory", self.living.search(query, limit=per_silo)),
            ("the_library", self.the_library.search(query, limit=per_silo)),
            ("rsi_knowledge", self.rsi.search(query, limit=per_silo)),
            ("fort_knox", self.fort_knox.search(query, limit=per_silo)),
        ]
        silos = [name for name, _ in buckets]
        if include_wiki:
            wiki_card = self.fort_knox.wiki_lookup(query)
            if wiki_card is not None:
                buckets.append(("wiki_zim", [wiki_card]))
                silos.append("wiki_zim")

        # Reciprocal Rank Fusion (k=30) deduplicated across silos by record_id,
        # weighted by query-term overlap coverage (keeping retraction tombstones prominent).
        from answer_moe.federation.adapters import query_terms

        q_terms = query_terms(query)
        rrf_scores: dict[str, float] = {}
        card_by_id: dict[str, Tier1Card] = {}
        for _, cards in buckets:
            for rank, card in enumerate(cards, start=1):
                key = card.record_id.lower()
                hay = f"{card.record_id} {card.title} {card.summary}".lower()
                matched = sum(1 for t in q_terms if t in hay or (len(t) >= 5 and t[:4] in hay))
                coverage = (matched / len(q_terms)) if q_terms else 0.0
                stale_mult = 0.85 if (card.stale and card.epistemic_state != "SUPERSEDED") else 1.0
                rrf = (1.0 / (30.0 + rank)) * (0.45 + 1.15 * coverage) * stale_mult + min(0.015, card.score * 0.008)
                rrf_scores[key] = rrf_scores.get(key, 0.0) + rrf
                if key not in card_by_id or card.score > card_by_id[key].score:
                    card_by_id[key] = card

        # Silo-balanced top-K selection: guarantee best hit per matching silo enters when limit >= 4
        ranked_keys = sorted(rrf_scores.keys(), key=lambda k: -rrf_scores[k])
        selected: list[str] = []
        seen_silos: set[str] = set()
        if limit >= 4:
            for k in ranked_keys:
                silo = card_by_id[k].silo
                if silo not in seen_silos:
                    selected.append(k)
                    seen_silos.add(silo)
                    if len(selected) >= min(limit, len(buckets)):
                        break
        for k in ranked_keys:
            if k not in selected:
                selected.append(k)
            if len(selected) >= limit:
                break
        selected.sort(key=lambda k: -rrf_scores[k])
        top_cards = [
            card_by_id[k].model_copy(update={"score": round(rrf_scores[k] * 30.0, 4)})
            for k in selected
        ]
        neighbors = self.ppr_expand([c.record_id for c in top_cards]) if use_ppr else []
        elapsed = round((time.perf_counter() - t0) * 1000, 2)
        return FederatedSearchResult(
            query=query,
            cards=top_cards,
            ppr_neighbors=neighbors,
            elapsed_ms=elapsed,
            silos_queried=tuple(silos),
        )
