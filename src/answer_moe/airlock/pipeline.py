"""Single-writer verification airlock orchestrating CAS -> Claimify -> bespoke-minicheck -> Bi-Temporal DB -> Wiki (M5)."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Optional, Sequence

from answer_moe.airlock.cas import DEFAULT_CAS_DIR, DEFAULT_QUARANTINE_DIR, LocalCAS, write_quarantine_receipt
from answer_moe.airlock.claimify_verify import AirlockVerdict, CandidateInput, verify_candidates_batch
from answer_moe.airlock.inventory_db import BiTemporalInventoryWriter
from answer_moe.airlock.wiki_compiler import DEFAULT_WIKI_DIR, compile_wiki
from answer_moe.contracts import ProvenanceAnchor, ScoutFinding, VerifiedRecord
from answer_moe.federation.inventory_store import DEFAULT_LIVING_DB
from answer_moe.model_rack import TASK_MODEL_MAP, LocalModelRack


@dataclass
class AirlockBatchReport:
    admitted: list[str] = field(default_factory=list)
    abstained: list[str] = field(default_factory=list)
    quarantined: list[str] = field(default_factory=list)
    superseded: list[str] = field(default_factory=list)
    cas_verified_count: int = 0
    verdicts: list[AirlockVerdict] = field(default_factory=list)


class SingleWriterAirlock:
    """Authoritative single-writer gate enforcing TABU-MOE-01, TABU-MOE-05, and TABU-MOE-08."""

    def __init__(
        self,
        *,
        db_path: Path = DEFAULT_LIVING_DB,
        cas_dir: Path = DEFAULT_CAS_DIR,
        quarantine_dir: Path = DEFAULT_QUARANTINE_DIR,
        wiki_dir: Path = DEFAULT_WIKI_DIR,
        rack: Optional[LocalModelRack] = None,
    ) -> None:
        self.cas = LocalCAS(cas_dir=cas_dir)
        self.quarantine_dir = quarantine_dir
        self.writer = BiTemporalInventoryWriter(db_path=db_path)
        self.wiki_dir = wiki_dir
        self.rack = rack or LocalModelRack()

    def process_candidates(
        self,
        candidates: Sequence[CandidateInput],
        *,
        use_llm_disambiguation: bool = False,
        enable_math_check: bool = True,
        rebuild_wiki: bool = True,
        entailment_model: Optional[str] = None,
    ) -> AirlockBatchReport:
        """Archive bytes -> Claimify + Chamber 3a SymPy + GPU entailment -> admit/quarantine -> wiki."""
        report = AirlockBatchReport()
        verdicts = verify_candidates_batch(
            candidates,
            rack=self.rack,
            use_llm_disambiguation=use_llm_disambiguation,
            enable_math_check=enable_math_check,
            entailment_model=entailment_model,
        )
        report.verdicts = verdicts

        for cand, verdict in zip(candidates, verdicts):
            if verdict.decision != "ADMIT":
                write_quarantine_receipt(
                    cand.item_id,
                    verdict.decision,
                    verdict.reason,
                    {
                        "statement": cand.statement,
                        "verbatim_quote": cand.verbatim_quote,
                        "source_uri": cand.source_uri,
                        "raw_verifier_output": verdict.raw_verifier_output,
                        "verifier_name": verdict.verifier_name,
                        "math_checks": list(verdict.math_checks),
                    },
                    quarantine_dir=self.quarantine_dir,
                )
                if verdict.decision == "ABSTAIN":
                    report.abstained.append(cand.item_id)
                else:
                    report.quarantined.append(cand.item_id)
                continue

            # Archive immutable raw bytes to local SHA-256 CAS and immediately verify byte reopen!
            raw_bytes = cand.verbatim_quote.encode("utf-8")
            sha256_hex, _ = self.cas.archive_bytes(raw_bytes, cand.source_uri)
            if not self.cas.verify(sha256_hex):
                raise RuntimeError(f"CAS SHA-256 verification failed immediately after write: {sha256_hex}")
            report.cas_verified_count += 1

            anchor = ProvenanceAnchor(
                source_uri=cand.source_uri,
                source_sha256=sha256_hex,
                verbatim_quote=cand.verbatim_quote[:600],
                retrieved_at=datetime.now(timezone.utc),
                is_primary_source=True,
            )
            record = VerifiedRecord(
                record_id=cand.item_id,
                record_type=cand.record_type,
                memory_network=cand.memory_network,
                claim_truth="not_assessed",
                epistemic_state="REPORTED",
                statement=verdict.cleaned_statement[:500],
                scope=cand.scope[:300],
                falsifier=cand.falsifier[:300],
                caveats=list(cand.caveats),
                entailment_verdict="ENTAILED",
                entailment_verifier=verdict.verifier_name or TASK_MODEL_MAP["entailment"],
                provenance=anchor,
                valid_at=date.fromisoformat(cand.valid_at[:10]),
                ttl_days=cand.ttl_days,
            )
            res = self.writer.admit_record(record, topic_key=cand.topic_key)
            report.admitted.append(res["admitted_id"])
            report.superseded.extend(res["superseded_ids"])

        if rebuild_wiki and report.admitted:
            compile_wiki(db_path=self.writer.db_path, wiki_dir=self.wiki_dir)
        return report

    def ingest_scout_findings(
        self,
        findings: Sequence[ScoutFinding],
        *,
        prefix: str = "EXT",
        primary_only: bool = True,
    ) -> AirlockBatchReport:
        """Convert M4 ScoutFindings into CandidateInputs and pass through the verification airlock."""
        candidates: list[CandidateInput] = []
        today_iso = date.today().isoformat()
        for idx, f in enumerate(findings, start=1):
            if primary_only and not f.provenance.source_uri.startswith(("https://", "http://")):
                continue
            cid = f"{prefix}-{f.expert_name.upper()}-{idx:03d}-{f.provenance.source_sha256[:8]}"
            candidates.append(
                CandidateInput(
                    item_id=cid,
                    statement=f.statement,
                    verbatim_quote=f.provenance.verbatim_quote,
                    source_uri=f.provenance.source_uri,
                    scope=f.scope,
                    falsifier=f.falsifier,
                    valid_at=today_iso,
                    ttl_days=90 if f.record_type in ("PERSON_PROFILE", "REPO_CARD") else 180,
                    record_type=f.record_type,
                    memory_network="WORLD",
                    caveats=tuple(f.caveats),
                )
            )
        return self.process_candidates(candidates)
