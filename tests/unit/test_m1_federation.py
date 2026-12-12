"""Live read-only verification for M1 Federation across all 4 silos (ZERO mocks)."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import pytest

from answer_moe.contracts import TIER1_MAX_TOKENS
from answer_moe.federation import (
    DEFAULT_FORT_KNOX_DIR,
    DEFAULT_RSI_DB,
    DEFAULT_THELIBRARY_DB,
    QUARANTINED_STALE_RSI_DB,
    FederatedRetriever,
    RsiInventoryAdapter,
)


def _file_fingerprint(p: Path) -> tuple[int, int, str]:
    st = p.stat()
    # Fast header+tail+size hash for large DBs (or full hash for <5MB)
    data = p.read_bytes()
    return (st.st_size, st.st_mtime_ns, hashlib.sha256(data).hexdigest())


GOLDEN_20_QUERIES: list[tuple[str, str]] = [
    # TheLibrary (679 cards)
    ("FlashAttention memory bandwidth", "the_library"),
    ("Deep Q-Network DQN empirical", "the_library"),
    ("Mistral 7B grouped query attention", "the_library"),
    ("Qwen2.5 scaling parameters", "the_library"),
    ("ReAct interleaved reasoning actions", "the_library"),
    # rsi_knowledge.db (assets, claims, tabus)
    ("lethal checkmate verifier solver", "rsi_knowledge"),
    ("PASS_PARALYSIS tabu constraint", "rsi_knowledge"),
    ("ENERGY_STARVATION_COLLAPSE", "rsi_knowledge"),
    ("cascade_agent_module benchmark", "rsi_knowledge"),
    ("LASSO KKT solver", "rsi_knowledge"),
    # Fort Knox (270 SEED claims + retractions)
    ("MLA kv_cache_reduction DeepSeek", "fort_knox"),
    ("FlashAttention-2 utilisation A100", "fort_knox"),
    ("Llama2 70B HellaSwag", "fort_knox"),
    ("o3 arc-agi high compute", "fort_knox"),
    ("Chinchilla optimal ratio", "fort_knox"),
    # Living Inventory (15 frontier profiles + 10 TABU-MOE rules)
    ("Graphiti bi-temporal edge invalidation", "living_inventory"),
    ("HippoRAG Personalized PageRank", "living_inventory"),
    ("TABU-MOE-01 parallel writer collision", "living_inventory"),
    ("Tongyi DeepResearch IterResearch Markovian", "living_inventory"),
    ("Claimify abstention ambiguity decomposition", "living_inventory"),
]


def test_quarantined_stale_rsi_db_is_blocked():
    with pytest.raises(ValueError, match="quarantined stale duplicate"):
        RsiInventoryAdapter(QUARANTINED_STALE_RSI_DB)


def test_all_four_silos_healthy_and_read_only_unchanged():
    legacy_files = [
        DEFAULT_THELIBRARY_DB,
        DEFAULT_RSI_DB,
        DEFAULT_FORT_KNOX_DIR / "claims.jsonl",
        DEFAULT_FORT_KNOX_DIR / "retractions.jsonl",
    ]
    before = {p: _file_fingerprint(p) for p in legacy_files}

    retriever = FederatedRetriever()
    statuses = {s.silo_id: s for s in retriever.health()}
    assert set(statuses.keys()) == {"the_library", "rsi_knowledge", "fort_knox", "living_inventory"}
    for sid, st in statuses.items():
        assert st.available, f"Silo {sid} unavailable: {st.detail}"
        assert st.read_only_verified
        assert st.record_count > 0

    if os.environ.get("ANSWER_MOE_THELIBRARY_DB"):
        assert statuses["the_library"].record_count >= 670
        assert statuses["rsi_knowledge"].record_count >= 1200
        assert statuses["fort_knox"].record_count >= 250
    else:
        assert statuses["the_library"].record_count >= 5
        assert statuses["rsi_knowledge"].record_count >= 10
        assert statuses["fort_knox"].record_count >= 5
    assert statuses["living_inventory"].record_count >= 25

    # Run all 20 cross-silo golden queries and verify hits + token caps + latency
    latencies: list[float] = []
    for query, expected_silo in GOLDEN_20_QUERIES:
        res = retriever.search(query, limit=8)
        latencies.append(res.elapsed_ms)
        assert res.cards, f"No cards returned for golden query: {query}"
        silos_returned = {c.silo for c in res.cards}
        assert expected_silo in silos_returned, (
            f"Expected silo '{expected_silo}' for '{query}', got {silos_returned}"
        )
        for card in res.cards:
            assert card.claim_truth == "not_assessed"
            assert card.token_count <= TIER1_MAX_TOKENS

    median_ms = sorted(latencies)[len(latencies) // 2]
    assert median_ms < 50.0, f"Median federated FTS latency {median_ms:.2f}ms exceeded 50ms target"

    # Cryptographic zero-mutation proof on every legacy file!
    after = {p: _file_fingerprint(p) for p in legacy_files}
    assert after == before, "Legacy silo file was modified during read-only federation!"


def test_retracted_fort_knox_claim_flagged_superseded_and_stale():
    retriever = FederatedRetriever()
    cards = retriever.fort_knox.search("o3 arc-agi high compute", limit=3)
    matched = [c for c in cards if c.record_id == "claim-o3-arc-agi-high-compute"]
    assert matched, "Expected retracted Fort Knox claim in search results"
    assert matched[0].epistemic_state == "SUPERSEDED"
    assert matched[0].stale is True


def test_hipporag2_on_demand_cpu_ppr_expansion():
    retriever = FederatedRetriever()
    res = retriever.search("Graphiti bi-temporal memory", limit=6, use_ppr=True)
    assert res.cards
    assert res.ppr_neighbors, "Expected PPR neighbors from unified relations graph"
    assert res.elapsed_ms < 250.0


def test_unified_tabu_gate_loads_all_canonical_and_rsi_rules():
    retriever = FederatedRetriever()
    gate = retriever.tabu_gate()
    assert len(gate.rules) >= 20  # 10 TABU-MOE + live rsi_knowledge.db tabus
    ids = {r.tabu_id for r in gate.rules}
    assert {f"TABU-MOE-{i:02d}" for i in range(1, 11)} <= ids
    assert any(r.source_silo == "rsi_knowledge" for r in gate.rules)
