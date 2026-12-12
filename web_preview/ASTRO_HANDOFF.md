# Leader Drop-In Handoff Packet: `/sim/answer-airlock/` (PROG-06, Pillar 3)

**Date:** `2026-12-11`  
**Owner:** `06-answer-moe`  
**Shared-Shell Rule:** Zero `simoneresearch` shell files edited. All assets live self-contained in `answer_moe/web_preview/` and `answer_moe/data/public_replay/`.

## 1. Asset Copy Map (Static Astro + Cloudflare Assets)

Copy these 8 files into `simoneresearch/public/sim/answer-airlock/`:
- `web_preview/answer-airlock-loader.js` (initial page JS: **493 B gz**, well under `8,600 B` initial JS budget)
- `web_preview/answer-airlock.js` (lazy-loaded ES module orchestrator, `< 6.5 KB` gz)
- `web_preview/airlock-svg-stage.js` (lazy-loaded kinetic 5-chamber SVG apparatus, 9-lane manifold, 12 GB VRAM cylinder, and rAF capsule animator, `< 6 KB` gz)
- `web_preview/airlock-charts.js` (lazy-loaded SHA-256 vector fingerprint seal, Bi-Temporal Time-Fracture scrubber, Paired NAD Slopegraph, and 160-Token GBNF Budget Wall SVG, `< 6 KB` gz)
- `web_preview/airlock-sandbox.js` (lazy-loaded deterministic Stage 1-2 URI/Claimify browser sandbox, `< 3 KB` gz)
- `web_preview/answer-airlock.css` (inherits site `--bg`/`--surface`/`--text-primary`/`--accent`/`--superseded` custom properties; light + dark WCAG AA; CSS keyframes with `prefers-reduced-motion`; sentence-case labels only)
- `web_preview/og-answer-airlock.svg` (`1200x630` vector OG card)
- `web_preview/SHA256SUMS.txt` (cryptographic manifest over all static bundle files)
- `data/public_replay/answer_airlock_replay.json` (`40,222 B` raw / `5,890 B` gz, date-only `YYYY-MM-DD`, zero secrets, zero host paths)

Drop `web_preview/answer-airlock.astro.template` into `simoneresearch/src/pages/sim/answer-airlock.astro` and adjust the `BaseLayout` import path.

## 2. Copy-Policy-Compliant Site Integration Snippets (Zero Em Dashes, Date-Only)

### `/work/` Card Copy
- **Title:** Answer-Airlock (Answer-Finder MoE)
- **Route:** `/sim/answer-airlock/`
- **Summary:** Local-first research Mixture-of-Experts with a 5-chamber citation entailment airlock, bi-temporal SQLite supersession, and paired Decision-Delta (NAD) proof. Blocks 100% of decorative/SEO citations (`0/5` admitted), raises paired NAD from `0.375` to `0.913` (`5/5` positive), and publishes honest negative findings (`qwen3:4b` `0/6` GBNF thinking-token exhaustion and `9/19 -> 0/19` lexical over-supersession fix).

### `/evidence/` Ledger Row
- **ID:** `SIM-ANSWER-AIRLOCK-2026`
- **Date:** `2026-12-11`
- **Status:** Verified local-private runtime + public standalone fixture & replay bundle (`53/53` pytest, `0` axe violations)
- **Receipt:** `/sim/answer-airlock/answer_airlock_replay.json` + `/sim/answer-airlock/SHA256SUMS.txt`

### `/hire/` Systems-Proof Bullet
- **Answer-Airlock (`answer-moe`, Python + SQLite FTS5 + local CUDA `llama-server`):** Designed a contract-first, zero-mock 7-module research pipeline enforcing single-owner 12 GB GPU VRAM leases, SHA-256 content-addressed byte custody (`claim_truth = not_assessed`), bi-temporal supersession, and automated `git reset` rollback on paired NAD regressions.

### `/llms.txt` Entry
- `/sim/answer-airlock/`: Interactive 5-chamber Adversarial Airlock Explorer (`20/20` exam cases), bi-temporal SQLite time-travel scrubber (`2026-06-01` to `2026-12-01`), paired NAD lift (`0.375` to `0.913`), local GBNF benchmark including `qwen3:4b` `0/6` failure, and `bitemporal-schema.v1` contract.

## 3. Privacy & License Checklist
- **MIT `LICENSE`:** Confirmed by Jon locally (`answer_moe/LICENSE`); hold public GitHub push until explicit push authorization.
- **Zero private silos:** `TheLibrary`, `rsi_knowledge`, `Fort Knox`, and `Wikipedia ZIM` are never bundled.
- **Zero non-commercial model weights:** `qwen2.5:3b` and `bespoke-minicheck:7b` weights are never bundled.
- **Zero GPL core dependencies:** `libzim` isolated behind optional `[zim]` extra in `pyproject.toml`.
