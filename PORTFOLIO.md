# `answer-moe` Portfolio Index & Small-Context Module Map

**Lane:** `PROG-06` / `06-answer-moe` (Answer-Finder MoE & Answer-Airlock)
**License:** MIT (`LICENSE`) | **Public Repo:** `https://github.com/thisisntjon/answer-moe` (`v0.1.0` @ `c11be20`; local `v0.2.0` ready, push on Jon HOLD)
**Live Web Exhibit:** `https://simoneresearch.com/sim/answer-airlock/` (`PR #741` + `PR #746`)
**Phased Improvement Plan:** [workflow/PLAN.md](workflow/PLAN.md) | **Schema Proposal:** [SCHEMA_PROPOSAL.md](SCHEMA_PROPOSAL.md)

---

## Small-Context Module Map (`<2k` tokens per module)

Read only the single module you are editing plus `src/answer_moe/contracts/schemas.py`.

| Module | Directory / Owned Files | Role & Boundary | Non-Comment LOC Ceiling |
|---|---|---|---|
| **Config** | `src/answer_moe/{__init__,__main__,config}.py` | Env-var silo resolution & public fixture fallback (`0` hardcoded host paths). | `<= 150` |
| **M0 Contracts** | `src/answer_moe/contracts/{schemas,tabu,budget}.py` | Frozen Pydantic `extra="forbid"` boundary models, `cl100k_base` token budgets, `TabuGate` (`TABU-MOE-01..10`). | `<= 650` |
| **M1 Federation** | `src/answer_moe/federation/{adapters,hybrid,inventory_store,mcp_server,public_fixtures}.py` | Strict `mode=ro` SQLite/JSONL/optional-ZIM federation, RRF + HippoRAG 2 CPU PPR, FastMCP server. | `<= 1,400` |
| **M2 Router** | `src/answer_moe/router/{policy,skeleton,cli}.py` | Static 6-class task routing, local-sufficiency check, mandatory skeptic packing (`<= 1,500` tok), CLI. | `<= 600` |
| **M3 Model Rack** | `src/answer_moe/model_rack/{gpu_lease,client,entailment}.py` | Single-owner ephemeral `llama-server` lease (`11600 MiB` fail-closed VRAM gate + continuous peak sampling), 100% Apache-2.0/MIT defaults, inverted-polarity `GraniteGuardianAdapter`, opt-in OpenAI-compat transport. | `<= 650` |
| **M4 Scouts** | `src/answer_moe/scouts/{asta_academic,github_code,people_radar,skeptic_falsifier,combinator,orchestrator,common}.py` | Read-only parallel external experts + mandatory falsifier (`ANSWER_MOE_RUN_LIVE_SCOUTS=1` gated in CI). | `<= 950` |
| **M5 Airlock** | `src/answer_moe/airlock/{claimify_verify,math_verify,pipeline,cas,inventory_db,wiki_compiler}.py` | Single-writer gate: URI firewall -> Claimify -> Chamber 3a SymPy -> Chamber 3b entailment -> SHA-256 CAS -> bi-temporal SQLite + Obsidian wiki. | `<= 1,050` |
| **M6 Evaluator** | `src/answer_moe/evaluator/{nad_eval,export_replay,sleep_worker,shootout}.py` | Paired NAD benchmark + GEPA ratchet, `<= 120 KB` LF replay JSON exporter, sleep-time drift checker, standalone 60-case + 8-GBNF shootout harness. | `<= 1,100` |
| **Delivery Tools** | `tools/{bounded_command,run_v02_shootout}.py` | Windows Job Object (`KILL_ON_JOB_CLOSE`) hard-timeout wrapper with kernel PID-reuse-safe cleanup proof & fail-closed GPU shootout evidence runner. | Outside `src/` |
| **SymPy Verifier** | `src/ssr_sympy_verifier/{__init__,__main__,verifier}.py` | Standalone MIT AST-sandboxed symbolic/numeric verifier (`[math]` extra, finite-only + bit-length DoS bounded). | `<= 350` |
| **Web Preview** | `web_preview/{index.html,answer-airlock.css,*.js,og-answer-airlock.svg,SHA256SUMS.txt}` | Strict-CSP kinetic vector exhibit matching `/sim/answer-airlock/` (`<= 72 KB` HTML+CSS, `493 B` gz lazy loader). | `11` static assets |

---

## Verified Receipts & Baseline Metrics

| Artifact / Check | Verified Result | Location / Reference |
|---|---|---|
| Public MIT Release `v0.1.0` | Ubuntu CPU CI PASS (`51 passed, 5 skipped`, run `48909116853`) | `thisisntjon/answer-moe@c11be20` |
| Live Website Exhibit | `51,124 B` HTML+CSS, `0` axe-core violations, finite motion CSS (`1b17f54d`) | `simoneresearch.com/sim/answer-airlock/` |
| Static Replay Bundle (`v1.0`) | `39,254 B` LF (`a853106e...`), `20` Airlock cases (`0/5` decorative, `5/5` ambiguous, `5/5` superseded, `100%` CAS) | `data/public_replay/answer_airlock_replay.json` |
| Lexical Over-Supersession Fix | False supersessions dropped `9/19 -> 0/19` live mission records (`5/5` genuine kept) | `tests/unit/test_m5_airlock.py` |
| Paired NAD Baseline (`v1.0` receipt) | Bare `qwen2.5:3b` `0.375` -> Initial MoE `0.783` -> GEPA Ratchet `0.913`; **Phase 3 CPU local NAD lifted to `1.000` (`NAD-01` `0.57 -> 1.00`, 4/4 held-out Tabu queries pass)** | `data/public_replay/answer_airlock_replay.json`, `tests/unit/test_m6_evaluator.py` |
| Negative Finding (`qwen3:4b`) | `0/6` GBNF structured JSON pass rate (thinking-token budget exhaustion) | `data/public_replay/answer_airlock_replay.json` |
| Chamber 3a SymPy Hardening (Phase 1) | Closed `inf == inf` false positive + `(2**200)**200` DoS; wired lazily pre-GPU with fail-closed `ABSTAIN` | `src/ssr_sympy_verifier/verifier.py`, `src/answer_moe/airlock/math_verify.py` |
| Security Firewall & Fuzz Gate (Phase 2) | Hardened `_validate_primary_uri` (SSRF/IDN/userinfo/subdomains/shorteners), wired `TabuGate` + NFKC/homoglyph/JSON/domain/advisory split, 64-hex CAS, prompt/YAML/SQL escaping; `>=1,000`-case CPU fuzz (`0` escapes) | `tests/unit/test_security_fuzz.py`, `src/answer_moe/contracts/` |
| DB FK Safety, `v0.2` Suite & M3 Plumbing (Phase 3) | FK-safe insert-before-supersede + `ON CONFLICT DO UPDATE` + O(1) FTS5, `EVICTED_ZERO_NAD`, standalone 60-case + 8-GBNF `v0.2-permissive-shootout` (CPU preflight `20/20` + 3-hop chains), cross-process GPU lock + `nvidia-smi` headroom gate + inverted-polarity `GraniteGuardianAdapter` + opt-in `OpenAICompatBackend` | `data/benchmarks/v02_permissive_shootout.json`, `src/answer_moe/evaluator/shootout.py`, `src/answer_moe/model_rack/` |
| Apache-2.0 GPU Shootout & Native Safety (Phase 4 / `v0.2.0`) | Clean-commit run (`e40cae1`, `63/63` executed source files hashed `c0ac4dc1...`, enforced `885s <= 900s` Job Object cap, `PROG06-04-V02-CLEAN`): fail-closed VRAM (`0/0` rejected) + full multi-GB blob/header/DLL SHA-256 capture; `qwen3:8b` (`reasoning_off=True`) `8/8` GBNF, `mistral-nemo:12b` `8/8` GBNF; `granite-guardian-3.3-8b` `28/30` (`13/15` auth, `0/10` FP, `5/5` math) > CC-BY-NC MiniCheck `27/30`; live paired NAD `0.375 -> 1.000` (`+0.625`, `5/5`, complete raw `AnswerPacket` + eval text persisted); `3/3` live hardware pytest PASS (`31.79s`, `20/20` Airlock exam); continuous peak `7,940 MiB`, `0` live PIDs, `0` Squire/`:1234` calls | `data/benchmarks/v02_shootout_receipt.json`, `tools/{bounded_command,run_v02_shootout}.py` |

## Governance & Hold Rules
- Never commit runtime `data/living_inventory.db*`, `data/wiki/`, private silos (`TheLibrary`, `rsi_knowledge`, `Fort Knox`, Wikipedia ZIM), non-commercial model weights, or hardcoded local host paths.
- Local GPU missions, sleep-time watchers, and cross-repo `ssr-core-v1` schema migrations remain gated behind Jon/Leader clearance (`workflow/PLAN.md` Phases 4–5).
