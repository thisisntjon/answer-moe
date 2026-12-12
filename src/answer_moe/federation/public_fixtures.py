"""Deterministic builder for 100% public-safe standalone fixture silos (zero private data)."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from answer_moe.config import get_public_fixtures_dir


def build_public_fixtures(fixtures_dir: Path | None = None) -> dict[str, str]:
    """Generate clean synthetic public-safe SQLite/JSONL fixture silos for standalone testing."""
    root = fixtures_dir or get_public_fixtures_dir()
    root.mkdir(parents=True, exist_ok=True)

    # 1. Synthetic public library_fixture.db (mirrors TheLibrary schema, zero private cards)
    lib_db = root / "library_fixture.db"
    if lib_db.exists():
        lib_db.unlink()
    con = sqlite3.connect(lib_db)
    try:
        con.executescript(
            """
            CREATE TABLE cards (
                card_id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                summary TEXT NOT NULL,
                domain TEXT NOT NULL,
                l0_content TEXT NOT NULL,
                claim_truth TEXT NOT NULL DEFAULT 'not_assessed',
                source_uri TEXT NOT NULL
            );
            CREATE TABLE taxonomy (
                node_id TEXT PRIMARY KEY,
                name TEXT NOT NULL
            );
            CREATE VIRTUAL TABLE cards_fts USING fts5(
                card_id UNINDEXED, title, summary, l0_content, tokenize='porter unicode61'
            );
            """
        )
        cards = [
            ("PUB-ATTN-2023-FLASHATTENTION2", "FlashAttention-2 IO-Aware Attention", "FlashAttention-2 achieves 50%-73% theoretical FLOPs utilization on A100 GPUs by reducing HBM memory bandwidth traffic.", "attention", "FlashAttention-2 reduces HBM memory bandwidth reads/writes via SRAM tiling; claim_truth=not_assessed.", "https://arxiv.org/abs/2307.08691"),
            ("PUB-RL-2013-DQN", "Deep Q-Network (DQN) Empirical Control", "DQN combines experience replay and target networks for Atari reinforcement learning.", "rl", "Deep Q-Network DQN empirical baseline for discrete action control; claim_truth=not_assessed.", "https://arxiv.org/abs/1312.5602"),
            ("PUB-LLM-2023-MISTRAL7B", "Mistral 7B Grouped-Query Attention", "Mistral 7B uses grouped-query attention (GQA) and sliding window attention for fast decoding.", "llm", "Mistral 7B grouped query attention lowers KV-cache memory footprint; claim_truth=not_assessed.", "https://arxiv.org/abs/2310.06825"),
            ("PUB-LLM-2024-QWEN25", "Qwen2.5 Scaling Parameters", "Qwen2.5 technical report evaluates dense checkpoints from 0.5B to 72B parameters across structured generation tasks.", "llm", "Qwen2.5 scaling parameters across math, coding, and JSON output; claim_truth=not_assessed.", "https://arxiv.org/abs/2412.15115"),
            ("PUB-AGT-2022-REACT", "ReAct Interleaved Reasoning and Acting", "ReAct interleaves chain-of-thought reasoning traces with external tool actions to reduce hallucination.", "agents", "ReAct interleaved reasoning actions improve grounded QA over bare prompting; claim_truth=not_assessed.", "https://arxiv.org/abs/2210.03629"),
            ("PUB-PROV-2026-NONCLAIMING", "TheLibrary Non-Claiming Provenance Contract", "Every archived external card preserves claim_truth='not_assessed' and verifies byte custody via SHA-256 without declaring scientific truth.", "provenance", "TheLibrary non-claiming verification charter requires SHA-256 byte custody and claim_truth=not_assessed.", "local://the_library/PUB-PROV-2026-NONCLAIMING"),
        ]
        con.executemany(
            "INSERT INTO cards (card_id, title, summary, domain, l0_content, source_uri) VALUES (?, ?, ?, ?, ?, ?)",
            cards,
        )
        con.executemany(
            "INSERT INTO cards_fts (card_id, title, summary, l0_content) VALUES (?, ?, ?, ?)",
            [(c[0], c[1], c[2], c[4]) for c in cards],
        )
        con.executemany(
            "INSERT INTO taxonomy (node_id, name) VALUES (?, ?)",
            [("TAX-ATTN", "Attention"), ("TAX-RL", "Reinforcement Learning"), ("TAX-PROV", "Provenance")],
        )
        con.commit()
    finally:
        con.close()

    # 2. Synthetic public rsi_fixture.db (mirrors rsi_knowledge schema, zero private logs)
    rsi_db = root / "rsi_fixture.db"
    if rsi_db.exists():
        rsi_db.unlink()
    con = sqlite3.connect(rsi_db)
    try:
        con.executescript(
            """
            CREATE TABLE assets (
                asset_id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                category TEXT NOT NULL,
                description TEXT NOT NULL
            );
            CREATE VIRTUAL TABLE assets_fts USING fts5(
                asset_id UNINDEXED, name, category, description, tokenize='porter unicode61'
            );
            CREATE TABLE claims (
                claim_id TEXT PRIMARY KEY,
                statement TEXT NOT NULL,
                status TEXT NOT NULL,
                quote TEXT NOT NULL,
                source_uri TEXT NOT NULL
            );
            CREATE TABLE tabu_constraints (
                tabu_id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                failure_archetype TEXT NOT NULL,
                forbidden_regex TEXT,
                description TEXT NOT NULL,
                severity TEXT NOT NULL DEFAULT 'HIGH'
            );
            CREATE TABLE relations (
                source_id TEXT NOT NULL,
                target_id TEXT NOT NULL,
                relation_type TEXT NOT NULL
            );
            """
        )
        assets = [
            ("ASSET-VERIFIER-01", "lethal_checkmate_verifier", "verifier", "Deterministic lethal checkmate verifier solver for tactical position validation."),
            ("ASSET-CASCADE-01", "cascade_agent_module", "benchmark", "Modular cascade_agent_module benchmark harness measuring accuracy vs latency."),
            ("ASSET-LASSO-01", "lasso_kkt_solver", "optimizer", "Convex LASSO KKT solver verifying optimality conditions numerically."),
        ]
        con.executemany("INSERT INTO assets VALUES (?, ?, ?, ?)", assets)
        con.executemany("INSERT INTO assets_fts VALUES (?, ?, ?, ?)", assets)

        claims = [
            ("CLM-RSI-001", "LASSO KKT solver converges to duality gap below 1e-6 on synthetic convex fixtures.", "REPORTED", "Measured duality gap < 1e-6 on public fixture.", "local://rsi_knowledge/claim/CLM-RSI-001"),
            ("CLM-RSI-002", "Deterministic lethal checkmate verifier eliminates illegal move hallucinations.", "REPORTED", "Zero illegal moves accepted in synthetic suite.", "local://rsi_knowledge/claim/CLM-RSI-002"),
        ]
        con.executemany("INSERT INTO claims VALUES (?, ?, ?, ?, ?)", claims)

        tabus = [
            ("TABU-PUB-01", "PASS_PARALYSIS", "DEGENERATE_NOOP", None, "Agent repeatedly selects pass/no-op despite legal positive-value actions.", "HIGH"),
            ("TABU-PUB-02", "ENERGY_STARVATION_COLLAPSE", "RESOURCE_EXHAUSTION", None, "Policy ignores resource/energy budgets until terminal collapse.", "HIGH"),
            ("TABU-PUB-03", "SILENT_SCHEMA_DRIFT", "CONTRACT_VIOLATION", None, "Module outputs unvalidated extra keys that break downstream deserialization.", "CRITICAL"),
            ("TABU-PUB-04", "UNBOUNDED_RETRY_STORM", "LATENCY_BLOWUP", None, "Failed API calls retry indefinitely without a global call budget.", "HIGH"),
            ("TABU-PUB-05", "MOCKED_INTERNAL_SEAMS", "INTEGRATION_ILLUSION", None, "CI mocks internal module interfaces, hiding serialization mismatches.", "CRITICAL"),
            ("TABU-PUB-06", "STALE_INDEX_POLLUTION", "TEMPORAL_DRIFT", None, "Superseded records remain indexed in FTS5 after invalidation.", "HIGH"),
            ("TABU-PUB-07", "UNVERIFIED_CAS_WRITE", "BYTE_CORRUPTION", None, "Archive writes skip SHA-256 read-back verification.", "CRITICAL"),
            ("TABU-PUB-08", "CONCURRENT_VRAM_OVERCOMMIT", "GPU_OOM", None, "Two local models load simultaneously on a 12 GB GPU.", "CRITICAL"),
            ("TABU-PUB-09", "HARDCODED_HOST_PATHS", "PORTABILITY_BREAK", None, "Code embeds machine-specific drive letters or user directories.", "HIGH"),
            ("TABU-PUB-10", "UNCHECKED_COPYLEFT_CORE", "LICENSE_DRIFT", None, "GPL optional adapters are imported unconditionally as core dependencies.", "HIGH"),
        ]
        con.executemany("INSERT INTO tabu_constraints VALUES (?, ?, ?, ?, ?, ?)", tabus)

        relations = [
            ("ASSET-VERIFIER-01", "TABU-PUB-01", "mitigates"),
            ("ASSET-CASCADE-01", "TABU-PUB-04", "enforces"),
            ("PROF-ZEP-GRAPHITI", "TABU-PUB-06", "informs"),
        ]
        con.executemany("INSERT INTO relations VALUES (?, ?, ?)", relations)
        con.commit()
    finally:
        con.close()

    # 3. Synthetic public fort_knox_fixture (JSONL + retractions tombstone)
    fk_dir = root / "fort_knox_fixture"
    fk_dir.mkdir(parents=True, exist_ok=True)
    claims_jsonl = [
        {"id": "claim-deepseek-mla-kv-cache", "entity": "DeepSeek-V2 MLA", "metric": "kv_cache_reduction", "value": "93.3", "unit": "%", "claim_statement": "DeepSeek-V2 Multi-Head Latent Attention (MLA) reduces KV cache memory by 93.3% relative to standard MHA."},
        {"id": "claim-flashattention2-a100-util", "entity": "FlashAttention-2", "metric": "utilisation_a100", "value": "50-73", "unit": "%", "claim_statement": "FlashAttention-2 achieves 50% to 73% theoretical FLOPs utilisation on NVIDIA A100 GPUs."},
        {"id": "claim-llama2-70b-hellaswag", "entity": "Llama2 70B", "metric": "HellaSwag", "value": "87.3", "unit": "%", "claim_statement": "Llama2 70B reports 87.3% accuracy on HellaSwag in the original technical report."},
        {"id": "claim-o3-arc-agi-high-compute", "entity": "OpenAI o3", "metric": "ARC-AGI high compute", "value": "87.5", "unit": "%", "claim_statement": "Preliminary ARC-AGI high-compute o3 claim retracted pending standardized cost-normalized verification."},
        {"id": "claim-chinchilla-optimal-ratio", "entity": "Chinchilla", "metric": "optimal_token_param_ratio", "value": "20", "unit": "tokens/param", "claim_statement": "Chinchilla scaling laws report roughly 20 training tokens per model parameter for compute-optimal pretraining."},
    ]
    (fk_dir / "claims.jsonl").write_text("\n".join(json.dumps(c) for c in claims_jsonl) + "\n", encoding="utf-8")
    retractions_jsonl = [
        {"claim_id": "claim-o3-arc-agi-high-compute", "reason": "Superseded/retracted pending normalized compute-cost audit.", "retracted_at": "2026-01-15"}
    ]
    (fk_dir / "retractions.jsonl").write_text("\n".join(json.dumps(r) for r in retractions_jsonl) + "\n", encoding="utf-8")

    return {
        "library_fixture": str(lib_db),
        "rsi_fixture": str(rsi_db),
        "fort_knox_fixture": str(fk_dir),
    }
