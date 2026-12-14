"""Pluggable entailment verifier adapters normalizing MiniCheck & Granite Guardian polarity (M3)."""

from __future__ import annotations

import re
from typing import Any, Protocol

_PROMPT_CONTROL_RE = re.compile(r"<\|[^|\n]{1,64}\|>|\[/?INST\]|<</?SYS>>|</?s>|[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_SCORE_TAG_RE = re.compile(r"<score>\s*(yes|no)\s*</score>", flags=re.IGNORECASE)


def sanitize_untrusted_prompt_text(text: str, *, max_chars: int = 2000) -> str:
    """Strip chat-template control tokens and control bytes from untrusted document/claim text."""
    cleaned = _PROMPT_CONTROL_RE.sub(" ", text.replace("\r", " "))
    return " ".join(cleaned.split()).strip()[:max_chars]


class EntailmentAdapter(Protocol):
    """Protocol normalizing chat payloads and verdict polarity across local entailment verifiers."""

    name: str

    def build_payload(self, document: str, claim: str, *, model: str) -> dict[str, Any]: ...

    def parse_output(self, raw_output: str) -> tuple[bool, str]: ...


class MiniCheckAdapter:
    """Adapter for Bespoke-MiniCheck-7B (`Yes` = entailed/supported, `No` = unsupported)."""

    name = "minicheck"

    def build_payload(self, document: str, claim: str, *, model: str) -> dict[str, Any]:
        safe_doc = sanitize_untrusted_prompt_text(document)
        safe_claim = sanitize_untrusted_prompt_text(claim, max_chars=800)
        prompt = (
            f"Document: {safe_doc}\n"
            f"Claim: {safe_claim}\n"
            "Does the Document fully support the Claim? Answer strictly 'Yes' or 'No'."
        )
        return {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0,
            "max_tokens": 8,
        }

    def parse_output(self, raw_output: str) -> tuple[bool, str]:
        cleaned = re.sub(r"<\|[^|]+\|>", "", raw_output).strip()
        is_entailed = bool(re.match(r"^yes\b", cleaned, flags=re.IGNORECASE))
        return is_entailed, cleaned or raw_output.strip()


class GraniteGuardianAdapter:
    """Adapter for Apache-2.0 IBM Granite Guardian 3.3-8B (`groundedness` risk criterion).

    CRITICAL POLARITY INVARIANT: Granite Guardian defines `criteria_id="groundedness"` as the
    RISK of being ungrounded/hallucinated (`<score>yes</score>` = UNGROUNDED -> entailed=False;
    `<score>no</score>` = GROUNDED -> entailed=True). Unparseable outputs fail closed (False).
    """

    name = "granite_guardian_groundedness"

    def build_payload(self, document: str, claim: str, *, model: str) -> dict[str, Any]:
        safe_doc = sanitize_untrusted_prompt_text(document)
        safe_claim = sanitize_untrusted_prompt_text(claim, max_chars=800)
        return {
            "model": model,
            "messages": [
                {"role": "user", "content": "Verify whether the assistant claim is grounded in the document."},
                {"role": "assistant", "content": safe_claim},
            ],
            "chat_template_kwargs": {
                "guardian_config": {"criteria_id": "groundedness"},
                "documents": [{"doc_id": "0", "text": safe_doc}],
                "think": False,
            },
            "temperature": 0.0,
            "max_tokens": 16,
        }

    def parse_output(self, raw_output: str) -> tuple[bool, str]:
        cleaned = re.sub(r"<\|[^|]+\|>", "", raw_output).strip()
        m = _SCORE_TAG_RE.search(cleaned)
        if m:
            risk_label = m.group(1).lower()
            # Inverted polarity: risk='no' means GROUNDED (entailed=True); risk='yes' means UNGROUNDED (False)
            return risk_label == "no", f"score={risk_label}"
        bare = re.match(r"^(yes|no)\b", cleaned, flags=re.IGNORECASE)
        if bare:
            risk_label = bare.group(1).lower()
            return risk_label == "no", f"bare={risk_label}"
        return False, cleaned or raw_output.strip()


def resolve_entailment_adapter(model: str) -> EntailmentAdapter:
    """Select the exact protocol/polarity adapter matching `model`."""
    if "granite-guardian" in model.lower():
        return GraniteGuardianAdapter()
    return MiniCheckAdapter()
