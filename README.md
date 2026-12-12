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

- Live GPU numbers reported on https://simoneresearch.com/sim/answer-airlock/ (20/20 adversarial airlock exam, +0.5383 paired NAD lift over bare `qwen2.5:3b`, and negative findings including `qwen3:4b` 0/6 under a 160-token GBNF wall) were measured by Jonathan Simone on a single 12 GB consumer GPU.
- Public CI verifies all contracts, federation on synthetic `data/public_fixtures/`, bi-temporal airlock invariants, topic-keyed supersession, ratchet rollback, SymPy sandbox security, and the static `web_preview/` bundle without requiring private data or a GPU.

## License

MIT.
