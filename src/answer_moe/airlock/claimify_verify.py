"""Claimify 3-stage abstention-capable extraction + bespoke-minicheck:7b entailment gate (M5)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal, Optional, Sequence

from pydantic import BaseModel, ConfigDict, Field

from answer_moe.contracts import ProvenanceAnchor
from answer_moe.model_rack import LocalModelRack

# Unresolved referential/deictic openers that lack a concrete named subject (Claimify Stage 2)
_AMBIGUOUS_LEAD_RE = re.compile(
    r"^\s*(?:it|its|they|their|them|our|this|that|these|those|he|she|we|the\s+(?:method|approach|system|model|paper|tool|framework|algorithm|authors?))\b",
    flags=re.IGNORECASE,
)
_PRONOUN_TOKEN_RE = re.compile(
    r"\b(?:it|its|they|their|them|this\s+(?:method|approach|system|model|tool)|that\s+(?:method|approach|system|model)|the\s+former|the\s+latter)\b",
    flags=re.IGNORECASE,
)
_SPECULATIVE_RE = re.compile(
    r"\b(?:maybe|perhaps|might\s+probably|we\s+think|could\s+possibly|rumored\s+to|unconfirmed)\b",
    flags=re.IGNORECASE,
)
_PROPER_ENTITY_RE = re.compile(r"\b(?:[A-Z][a-zA-Z0-9_-]{2,}|[A-Z]{2,}[0-9-]*)\b")


class ClaimifyAtom(BaseModel):
    """Structured Claimify output for disambiguated atomic claim extraction."""

    model_config = ConfigDict(extra="forbid")

    is_ambiguous: bool
    ambiguity_reason: str = ""
    atomic_claim: str = Field(default="", max_length=480)
    entity: str = Field(default="", max_length=120)
    metric_or_topic: str = Field(default="", max_length=120)


@dataclass(frozen=True)
class CandidateInput:
    """Raw claim + primary quote submitted to the Single-Writer Airlock."""

    item_id: str
    statement: str
    verbatim_quote: str
    source_uri: str
    scope: str = "Reported primary source span; unverified locally."
    falsifier: str = "Independent replication or newer contradicting source."
    valid_at: str = "2026-12-10"
    ttl_days: int = 180
    record_type: Literal["CLAIM", "PERSON_PROFILE", "REPO_CARD", "BORROWING_RECEIPT", "QUESTION"] = "CLAIM"
    memory_network: Literal["WORLD", "EXPERIENCE", "OBSERVATION", "OPINION"] = "WORLD"
    topic_key: Optional[str] = None
    caveats: tuple[str, ...] = ()


@dataclass(frozen=True)
class AirlockVerdict:
    item_id: str
    decision: Literal["ADMIT", "ABSTAIN", "QUARANTINE"]
    entailment_verdict: Literal["ENTAILED", "ABSTAINED", "QUARANTINED"]
    reason: str
    cleaned_statement: str
    raw_verifier_output: str = ""


def detect_referential_ambiguity(statement: str, quote: str) -> Optional[str]:
    """Deterministic Claimify Stage-2 ambiguity detector (fast zero-GPU abstention guard)."""
    stmt = " ".join(statement.split()).strip()
    if len(stmt) < 12:
        return "Statement too short to form a standalone verifiable claim."
    if _SPECULATIVE_RE.search(stmt):
        return "Non-verifiable speculative prose detected (Claimify Stage-1 selection filter)."

    # Check unresolved leading pronoun/deictic reference
    if _AMBIGUOUS_LEAD_RE.match(stmt):
        return f"Unresolved leading referential pronoun/deictic subject: '{stmt[:60]}'"

    # Check mid-sentence dangling pronouns when neither statement nor quote names a clear subject
    if _PRONOUN_TOKEN_RE.search(stmt):
        # Strip leading capitalized first word to test whether a genuine proper entity is named
        rest = stmt.split(" ", 1)[1] if " " in stmt else ""
        stmt_entities = _PROPER_ENTITY_RE.findall(rest)
        quote_entities = _PROPER_ENTITY_RE.findall(quote)
        # If statement has pronouns and lacks an explicit named entity (or refers to 'the former/latter')
        if re.search(r"\b(?:the\s+former|the\s+latter|that\s+approach|this\s+method|it\s+also)\b", stmt, re.I):
            return "Unresolved comparative/anaphoric reference ('the former/latter' or 'this method')."
        if not stmt_entities and len(quote_entities) <= 1:
            return "Pronoun-dependent statement without resolvable named entity."
    return None


def verify_candidates_batch(
    candidates: Sequence[CandidateInput],
    *,
    rack: Optional[LocalModelRack] = None,
    use_llm_disambiguation: bool = False,
) -> list[AirlockVerdict]:
    """Run Claimify abstention + SEO/URI check + batched bespoke-minicheck:7b entailment in ONE GPU lease."""
    if not candidates:
        return []

    model_rack = rack or LocalModelRack()
    prelim: dict[str, AirlockVerdict] = {}
    to_check_gpu: list[tuple[CandidateInput, str]] = []

    for c in candidates:
        # 1. Primary-source URI / SEO-aggregator check (TABU-MOE-05)
        try:
            ProvenanceAnchor(
                source_uri=c.source_uri,
                source_sha256="0" * 64,
                verbatim_quote=(c.verbatim_quote if len(c.verbatim_quote.strip()) >= 12 else "placeholder quote text"),
            )
        except Exception as exc:
            prelim[c.item_id] = AirlockVerdict(
                item_id=c.item_id,
                decision="QUARANTINE",
                entailment_verdict="QUARANTINED",
                reason=f"Primary-source URI rejected: {exc}",
                cleaned_statement=c.statement,
            )
            continue

        if len(c.verbatim_quote.strip()) < 12:
            prelim[c.item_id] = AirlockVerdict(
                item_id=c.item_id,
                decision="QUARANTINE",
                entailment_verdict="QUARANTINED",
                reason="Missing or too-short verbatim primary quote (<12 chars).",
                cleaned_statement=c.statement,
            )
            continue

        # 2. Claimify Stage 1 & 2 deterministic ambiguity / speculation abstention
        amb_reason = detect_referential_ambiguity(c.statement, c.verbatim_quote)
        if amb_reason is not None:
            prelim[c.item_id] = AirlockVerdict(
                item_id=c.item_id,
                decision="ABSTAIN",
                entailment_verdict="ABSTAINED",
                reason=f"Claimify abstention: {amb_reason}",
                cleaned_statement=c.statement,
            )
            continue

        cleaned = " ".join(c.statement.split()).strip()
        if use_llm_disambiguation:
            atom = model_rack.generate_structured(
                prompt=(
                    f"Source quote: {c.verbatim_quote}\n"
                    f"Candidate sentence: {cleaned}\n"
                    "If the candidate contains unresolved ambiguity or pronouns that cannot be uniquely resolved from the quote, "
                    "set is_ambiguous=true. Otherwise set is_ambiguous=false and output a standalone atomic_claim."
                ),
                schema_cls=ClaimifyAtom,
                model="qwen2.5:3b",
                num_ctx=2048,
                max_tokens=192,
            )
            if atom.is_ambiguous or not atom.atomic_claim.strip():
                prelim[c.item_id] = AirlockVerdict(
                    item_id=c.item_id,
                    decision="ABSTAIN",
                    entailment_verdict="ABSTAINED",
                    reason=f"Claimify LLM abstention: {atom.ambiguity_reason or 'ambiguous claim'}",
                    cleaned_statement=cleaned,
                )
                continue
            cleaned = atom.atomic_claim.strip()

        to_check_gpu.append((c, cleaned))

    # 3. Single batched bespoke-minicheck:7b GPU lease for ALL remaining candidates!
    if to_check_gpu:
        pairs = [(c.verbatim_quote, stmt) for c, stmt in to_check_gpu]
        entail_results = model_rack.verify_entailment_batch(pairs)
        for (c, stmt), (entailed, raw_out) in zip(to_check_gpu, entail_results):
            if entailed:
                prelim[c.item_id] = AirlockVerdict(
                    item_id=c.item_id,
                    decision="ADMIT",
                    entailment_verdict="ENTAILED",
                    reason="Verified primary-source quote entails atomic claim via bespoke-minicheck:7b.",
                    cleaned_statement=stmt,
                    raw_verifier_output=raw_out,
                )
            else:
                prelim[c.item_id] = AirlockVerdict(
                    item_id=c.item_id,
                    decision="QUARANTINE",
                    entailment_verdict="QUARANTINED",
                    reason=f"Entailment rejected by bespoke-minicheck:7b (output={raw_out!r}); decorative or unsupported citation.",
                    cleaned_statement=stmt,
                    raw_verifier_output=raw_out,
                )

    return [prelim[c.item_id] for c in candidates]
