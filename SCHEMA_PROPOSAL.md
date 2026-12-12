# Unified Bi-Temporal SQLite Schema Proposal (`ssr-core-v1`)

**Author:** `answer-finder-moe` (Wave 3, Pillar 3)  
**Date:** `2026-12-11`  
**Status:** Approved in principle by Program Leader (frozen reference copy at `coord/contracts/bitemporal-schema.v1.md`)  
**Goal:** Give the Program Leader a minimal, shared bi-temporal SQLite + SHA-256 CAS schema that consolidates `answer_moe` (`living_inventory.db`), `ssr-kb` (card/source archive), and `ssr-knowledge-inventory` (assets/claims/tabus/relations) into **one single-writer core** with thin domain views instead of maintaining three competing SQLite schemas.

---

## 1. Current Fragmentation vs. Unified Core

| Dimension | `answer_moe` (`living_inventory.db`) | `ssr-kb` (`cards` / CAS) | `ssr-knowledge-inventory` (`rsi_knowledge`) | Proposed Unified Core (`ssr-core-v1`) |
| :--- | :--- | :--- | :--- | :--- |
| **Core entity tables** | 3 separate tables (`verified_records`, `people_profiles`, `tabu_rules`) | `cards`, `card_blocks`, `taxonomy` | 4 tables (`assets`, `claims`, `tabu_constraints`, `relations`) | **1 canonical `records` table** (`record_type` discriminator + typed `payload_json`) + thin SQL views (`v_cards`, `v_people`, `v_tabus`) |
| **Provenance / CAS** | Denormalized on every `verified_records` row (`source_uri`, `source_sha256`, `verbatim_quote`) | External SHA-256 CAS objects + card pointers | Partial `source_uri` / `quote` on `claims` | **Normalized `sources` table** (`source_sha256` PK, canonical URI, byte length, `claim_truth = 'not_assessed'`) referenced by `records` |
| **Bi-temporal model** | 4 timestamps (`valid_at`, `invalid_at`, `created_at`, `expired_at`) + `superseded_by` + `ttl_days` | Append-only / static cards | Static `status` string; no `invalid_at` / `expired_at` | **Mandatory 4-timestamp bi-temporal columns** + `topic_key` + `subject_entity` on every record and relation |
| **Epistemic charter** | Hard `claim_truth = 'not_assessed'` + 7-state `epistemic_state` + `entailment_verdict` | Hard `claim_truth = 'not_assessed'` | Free-text `status` | **Uniform `claim_truth` invariant** (`'not_assessed'` for all external ingest; local verification tracked via `epistemic_state = 'OBSERVED' | 'REPLICATED'`) |
| **FTS5 search** | 3 separate FTS5 tables (`people_fts`, `records_fts`, `tabu_fts`), Porter-stemmed | `cards_fts` | `assets_fts` only (`claims`/`tabus` scanned with `LIKE`) | **1 unified active-only `records_fts`** (`tokenize='porter unicode61'`), strictly rebuilt from `WHERE invalid_at IS NULL AND expired_at IS NULL` |
| **Rejection / Utility audit** | Quarantine JSON files + `retrieval_telemetry` table | None | None | **First-class `quarantine_log` + `retrieval_telemetry` tables** for deterministic zero-NAD eviction |

---

## 2. Proposed Minimal Unified SQLite DDL (`ssr-core-v1`)

Strictly standard SQLite 3 (WAL mode, FTS5, foreign keys) with **zero external DB daemons** (no Neo4j, LanceDB, or Postgres):

```sql
PRAGMA journal_mode = WAL;
PRAGMA busy_timeout = 15000;
PRAGMA foreign_keys = ON;

-- 1. Immutable Primary-Source Provenance Anchor (CAS byte custody != scientific truth)
CREATE TABLE IF NOT EXISTS sources (
    source_sha256 TEXT PRIMARY KEY CHECK(length(source_sha256) = 64),
    source_uri TEXT NOT NULL,
    byte_length INTEGER NOT NULL CHECK(byte_length >= 0),
    is_primary_source INTEGER NOT NULL DEFAULT 1 CHECK(is_primary_source IN (0, 1)),
    claim_truth TEXT NOT NULL DEFAULT 'not_assessed' CHECK(claim_truth = 'not_assessed'),
    archived_at TEXT NOT NULL
);

-- 2. Unified Bi-Temporal Knowledge Atom (Cards, Claims, People, Repos, Assets, Tabus)
CREATE TABLE IF NOT EXISTS records (
    record_id TEXT PRIMARY KEY,
    record_type TEXT NOT NULL CHECK(record_type IN (
        'CLAIM', 'CARD', 'PERSON_PROFILE', 'REPO_CARD',
        'ASSET', 'TABU_RULE', 'BORROWING_RECEIPT', 'QUESTION'
    )),
    memory_network TEXT NOT NULL DEFAULT 'WORLD' CHECK(memory_network IN (
        'WORLD', 'EXPERIENCE', 'OBSERVATION', 'OPINION'
    )),
    claim_truth TEXT NOT NULL DEFAULT 'not_assessed' CHECK(claim_truth = 'not_assessed'),
    epistemic_state TEXT NOT NULL DEFAULT 'REPORTED' CHECK(epistemic_state IN (
        'REPORTED', 'OBSERVED', 'DERIVED', 'REPLICATED',
        'CONTESTED', 'SUPERSEDED', 'UNKNOWN'
    )),
    title TEXT NOT NULL,
    statement TEXT NOT NULL,
    scope TEXT NOT NULL DEFAULT '',
    falsifier TEXT NOT NULL DEFAULT '',
    verbatim_quote TEXT NOT NULL DEFAULT '',
    caveats_json TEXT NOT NULL DEFAULT '[]',
    entailment_verdict TEXT NOT NULL DEFAULT 'ENTAILED' CHECK(entailment_verdict IN (
        'ENTAILED', 'ABSTAINED', 'QUARANTINED', 'LOCAL_FIXTURE'
    )),
    entailment_verifier TEXT NOT NULL DEFAULT 'bespoke-minicheck:7b',
    source_sha256 TEXT REFERENCES sources(source_sha256),
    source_uri TEXT NOT NULL,
    -- Supersession identity anchors (prevents lexical over-supersession across distinct entities)
    topic_key TEXT,
    subject_entity TEXT,
    -- Graphiti 4-timestamp bi-temporal validity + staleness TTL
    valid_at TEXT NOT NULL,          -- YYYY-MM-DD (real-world start)
    invalid_at TEXT,                 -- YYYY-MM-DD (real-world end / superseded date)
    created_at TEXT NOT NULL,        -- ISO-8601 UTC (system ingestion)
    expired_at TEXT,                 -- ISO-8601 UTC (system invalidation / eviction)
    superseded_by TEXT REFERENCES records(record_id),
    ttl_days INTEGER NOT NULL DEFAULT 180 CHECK(ttl_days >= 1 AND ttl_days <= 3650),
    -- Domain-specific fields (e.g. forbidden_regex for TABU_RULE, watch_urls for PERSON_PROFILE, domain/l0 for CARD)
    payload_json TEXT NOT NULL DEFAULT '{}'
);

CREATE INDEX IF NOT EXISTS idx_records_active ON records(record_type, invalid_at, expired_at);
CREATE INDEX IF NOT EXISTS idx_records_topic ON records(topic_key) WHERE topic_key IS NOT NULL;
CREATE INDEX IF NOT EXISTS idx_records_subject ON records(subject_entity) WHERE subject_entity IS NOT NULL;
CREATE INDEX IF NOT EXISTS idx_records_bitemporal ON records(valid_at, invalid_at);

-- 3. Unified Active-Only Full-Text Search (superseded/expired rows never pollute retrieval)
CREATE VIRTUAL TABLE IF NOT EXISTS records_fts USING fts5(
    record_id UNINDEXED,
    record_type,
    title,
    statement,
    scope,
    falsifier,
    verbatim_quote,
    tokenize='porter unicode61'
);

-- 4. Bi-Temporal Graph Edges (supports CPU Personalized PageRank + supersedes lineage)
CREATE TABLE IF NOT EXISTS relations (
    source_id TEXT NOT NULL,
    target_id TEXT NOT NULL,
    relation_type TEXT NOT NULL,
    valid_at TEXT NOT NULL,
    invalid_at TEXT,
    created_at TEXT NOT NULL,
    expired_at TEXT,
    metadata_json TEXT NOT NULL DEFAULT '{}',
    PRIMARY KEY (source_id, target_id, relation_type, valid_at)
);

-- 5. First-Class Airlock Rejection & Abstention Audit Log
CREATE TABLE IF NOT EXISTS quarantine_log (
    quarantine_id TEXT PRIMARY KEY,
    item_id TEXT NOT NULL,
    decision TEXT NOT NULL CHECK(decision IN ('ABSTAIN', 'QUARANTINE')),
    reason TEXT NOT NULL,
    source_uri TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);

-- 6. Shared Retrieval & NAD Decision-Utility Telemetry (zero-NAD pruner)
CREATE TABLE IF NOT EXISTS retrieval_telemetry (
    record_id TEXT PRIMARY KEY REFERENCES records(record_id),
    retrieval_count INTEGER NOT NULL DEFAULT 0,
    positive_nad_count INTEGER NOT NULL DEFAULT 0,
    last_retrieved_at TEXT
);
```

---

## 3. Compatibility Views & Zero-Downtime Migration Path

To avoid breaking existing code in `answer_moe`, `ssr-kb`, or `ssr-knowledge-inventory`, expose read-only compatibility views over `records`:
- `CREATE VIEW v_active_records AS SELECT * FROM records WHERE invalid_at IS NULL AND expired_at IS NULL;`
- `CREATE VIEW v_people_profiles AS SELECT * FROM v_active_records WHERE record_type = 'PERSON_PROFILE';`
- `CREATE VIEW v_tabu_rules AS SELECT * FROM v_active_records WHERE record_type = 'TABU_RULE';`
- `CREATE VIEW v_library_cards AS SELECT * FROM v_active_records WHERE record_type = 'CARD';`

**3-Step Consolidation Plan:**
1. **Extract `ssr-schema` (~200 LOC pure Python + Pydantic v2):** Freeze `ProvenanceAnchor`, `VerifiedRecord`, `TabuRule`, and `init_core_db()` as one tiny MIT-licensed package imported by all three repos.
2. **Keep legacy silos read-only during transition:** Mount existing private silos read-only through federation adapters while routing *all new writes* exclusively through the single-writer airlock (`BEGIN IMMEDIATE`, leading-subject / `topic_key` / URI supersession guard, SHA-256 CAS verify).
3. **One-way backfill & cutover:** Run an idempotent backfill script mapping legacy `cards`, `claims`, `assets`, `tabu_constraints`, and `people_profiles` into `records` + `sources` + `relations`, then deprecate the three divergent schemas once parity tests pass `100%`.

---

## 4. Key Trade-Offs & Decisions Needed from Program Leader
1. **Normalized `sources` table vs. inline provenance columns:** Normalizing `sources(source_sha256 PK)` prevents duplicating byte-custody metadata when 10 atomic claims cite the same PDF/paper, while keeping `source_uri` inline on `records` for fast single-table reads. **Recommend: adopt `sources` + inline `source_uri`.**
2. **Strict supersession key rule (lesson from `answer_moe`'s `9/19` bug):** Without an explicit `topic_key`, canonical `source_uri`, or leading grammatical `subject_entity`, lexical overlap falsely supersedes distinct same-domain records. **Recommend: make `subject_entity` a first-class indexed column in `records`.**
3. **Public vs. private partition boundary:** Never merge private research corpora into the same SQLite file intended for static web export. **Recommend: keep `visibility` / separate DB files (`public_inventory.db` vs. `private_inventory.db`) sharing identical `ssr-core-v1` DDL.**
