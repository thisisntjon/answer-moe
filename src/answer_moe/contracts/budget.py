"""Deterministic cl100k_base token counting and budget enforcement (M0)."""

from __future__ import annotations

import json
from typing import Any

import tiktoken

TIER1_MAX_TOKENS = 150
TIER2_MAX_TOKENS = 350
ANSWER_PACKET_MAX_TOKENS = 1500
MIN_PACKET_BUDGET = 256

_ENCODER = tiktoken.get_encoding("cl100k_base")


def canonical_json(value: Any) -> str:
    """Serialize data deterministically for consistent token and digest accounting."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def count_tokens(text: str) -> int:
    """Count exact cl100k_base tokens in a string."""
    if not text:
        return 0
    return len(_ENCODER.encode(text, disallowed_special=()))


def count_json_tokens(value: Any) -> int:
    """Count exact cl100k_base tokens of canonical JSON serialization."""
    return count_tokens(canonical_json(value))


def truncate_to_tokens(text: str, max_tokens: int, suffix: str = "...") -> str:
    """Deterministically clip text to <= max_tokens cl100k_base tokens."""
    if max_tokens <= 0:
        return ""
    tokens = _ENCODER.encode(text, disallowed_special=())
    if len(tokens) <= max_tokens:
        return text
    suffix_tokens = _ENCODER.encode(suffix, disallowed_special=())
    keep = max(0, max_tokens - len(suffix_tokens))
    clipped = _ENCODER.decode(tokens[:keep]).rstrip()
    return f"{clipped}{suffix}" if clipped else suffix[:max_tokens]
