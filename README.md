# answer-moe (Answer-Airlock)

MIT-licensed local-first federated Mixture-of-Experts and bi-temporal SQLite knowledge inventory for Simone Systems Research.

- Interactive 5-chamber explorer: https://simoneresearch.com/sim/answer-airlock/
- Bi-temporal schema proposal: `SCHEMA_PROPOSAL.md`
- Static strict-CSP web preview bundle: `web_preview/`

## Architecture

1. **Read-only local federation (`answer_moe.federation`)**: Sub-5 ms RRF + CPU Personalized PageRank (`networkx`) across local SQLite/JSONL silos with cryptographic zero-mutation guarantees, falling back cleanly to synthetic `data/public_fixtures/` when no private silos are configured.
2. **Static router & Tabu circuit breakers (`answer_moe.router`, `answer_moe.contracts`)**: Enforces `<= 150`-token Tier-1 cards, `<= 1,500`-token `AnswerPacket` budgets (`cl100k_base`), and 24 Tabu constraints.
3. **Single-owner GPU VRAM lease (`answer_moe.model_rack`)**: Coordinates local `llama-server` models inside a 12 GB consumer GPU ceiling (optional; CPU-only CI runs cleanly without a GPU).
4. **Verification Airlock & Bi-Temporal Ledger (`answer_moe.airlock`)**: Single-writer SHA-256 content-addressed storage (`cas`), quote-to-claim entailment gating, and bi-temporal supersession (`valid_at`/`invalid_at`/`superseded_by`) instead of destructive overwrites.
5. **Paired Decision-Delta (NAD) evaluator & sleep worker (`answer_moe.evaluator`)**: Automated git-ratchet rollback on regressions plus TTL staleness and contradiction checks.
6. **AST-sandboxed SymPy verifier (`ssr_sympy_verifier`, optional `.[math]` extra)**: Zero-arbitrary-code-execution symbolic/numeric verification for math assertions.

## Quickstart (CPU-only on Public Fixtures)

```bash
pip install -e ".[dev,math]"
pytest -q
```

Set `ANSWER_MOE_RUN_LIVE_SCOUTS=1` to include live external scout tests (arXiv/GitHub/Asta), or point `ANSWER_MOE_*` environment variables (see `src/answer_moe/config.py`) at your own read-only silos and local `llama-server` weights.

## Scope & Limits

- **v0.2.0 Apache-2.0/MIT Local Default Stack (`data/benchmarks/v02_shootout_receipt.json`):** Default specialist models are 100% permissively licensed (`bge-m3:latest` MIT + `qwen3:8b` Apache-2.0 with `--reasoning off` + `hf.co/ibm-granite/granite-guardian-3.3-8b-GGUF:latest` Apache-2.0 via inverted-polarity `GraniteGuardianAdapter`). Measured on a clean git commit (`e40cae1`, `63/63` executed source files hashed) on a single 12 GB consumer GPU under the enforced `885s` (`<= 900s`) Job Object cap with zero cloud/Squire dependencies (`7,940 MiB` continuous peak VRAM `<= 11,600 MiB`, `0` leaked PIDs):
  - **8-task strict GBNF JSON:** `qwen3:8b` (`reasoning_off=True`) `8/8` (`0` errors), `mistral-nemo:12b` `8/8` (`0` errors), `qwen2.5-coder:7b` `7/8` (`0` errors).
  - **30-case paired entailment:** Apache-2.0 `granite-guardian-3.3-8b` scored `28/30` (`13/15` authentic, `0/10` decorative false admits, `5/5` positive Chamber 3a math) vs CC-BY-NC `bespoke-minicheck:7b` control arm `27/30` (`12/15` authentic, `0/10` FP, `5/5` math).
  - **60-case end-to-end Airlock (controlled engineering fixtures):** `53/60` (`5/5` URI/SSRF, `10/10` ambiguous, `10/10` Chamber 3a math, `10/10` decorative, `12/15` authentic [1 `TABU-MOE-08` literal-phrase block], `6/10` multi-hop [4 strict quote-drift rejections by Granite Guardian]).
  - **5-task live paired NAD (isolated synthetic public fixtures, full raw MoE `AnswerPacket` + eval text persisted):** bare Apache-2.0 `qwen3:8b` `0.375` -> Answer-MoE `1.000` (`+0.625` lift, `5/5` positive, `0` forbidden hits).
  - **Live hardware pytest suite:** `3/3` passed (`31.79s`; `test_m3` sequential MIT+Apache-2.0 lease, `test_m5` `20/20` Adversarial Airlock exam with Apache-2.0 Granite Guardian, `test_m6` live paired NAD).
- **Historical v0.1.0 Web Exhibit (`v1.0` replay JSON):** Live GPU numbers on https://simoneresearch.com/sim/answer-airlock/ (`20/20` adversarial exam, `+0.5383` paired NAD over bare `qwen2.5:3b`, and the `qwen3:4b` `0/6` thinking-token negative finding) remain preserved byte-identically in `data/public_replay/answer_airlock_replay.json`.
- Public CI verifies all contracts, federation on synthetic `data/public_fixtures/`, bi-temporal airlock invariants, topic-keyed supersession, `>=1,000`-case security fuzzing (`0` escapes), fail-closed VRAM/Job-Object safety tools, ratchet rollback, SymPy sandbox security, and the static `web_preview/` bundle without requiring private data or a GPU.

## License

MIT.
