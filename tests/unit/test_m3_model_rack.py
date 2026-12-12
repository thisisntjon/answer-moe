"""LIVE hardware GPU VRAM lease & specialist verification tests for M3 (ZERO mocks)."""

from __future__ import annotations

import math

import pytest
from pydantic import BaseModel, ConfigDict, Field

from answer_moe.model_rack import MAX_SAFE_VRAM_MB, LocalModelRack, has_local_gpu_rack, query_vram_mb


class ExtractedPaperFact(BaseModel):
    model_config = ConfigDict(extra="forbid")

    system_name: str = Field(min_length=2)
    metric_value: float
    is_open_source: bool


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


@pytest.mark.skipif(not has_local_gpu_rack(), reason="Local llama-server GPU weights not configured")
def test_m3_sequential_gpu_lease_cycle_under_12gb_vram():
    """Sprint-2 Exit Gate #1: bge-m3 -> qwen2.5:3b (strict JSON) -> bespoke-minicheck:7b -> 0 leaked VRAM."""
    baseline = query_vram_mb()
    rack = LocalModelRack()
    models = rack.available_models()
    assert "bge-m3:latest" in models
    assert "qwen2.5:3b" in models
    assert "bespoke-minicheck:7b" in models
    assert "gpt-oss:20b" in models
    assert "qwen3:30b-a3b" in models

    # Stage 1: bge-m3 local embeddings
    vecs = rack.embed(
        [
            "Bi-temporal knowledge graph invalidates outdated facts with valid_at and invalid_at.",
            "Temporal edge supersession prevents append-only memory conflicts.",
            "Recipe for chocolate sourdough pancakes with butter.",
        ]
    )
    assert len(vecs) == 3 and len(vecs[0]) == 1024
    assert _cosine(vecs[0], vecs[1]) > _cosine(vecs[0], vecs[2]) + 0.15

    # Stage 2: Strict GBNF json_schema structured extraction on qwen2.5:3b
    extracted = rack.generate_structured(
        prompt=(
            "Extract the structured fields from this sentence:\n"
            "'Hindsight (MIT open source) scored 91.4 on LongMemEval.'"
        ),
        schema_cls=ExtractedPaperFact,
        model="qwen2.5:3b",
        num_ctx=2048,
        max_tokens=128,
    )
    assert "hindsight" in extracted.system_name.lower()
    assert abs(extracted.metric_value - 91.4) < 0.01
    assert extracted.is_open_source is True

    # Stage 3: Batched bespoke-minicheck:7b quote-to-claim entailment in ONE lease!
    verdicts = rack.verify_entailment_batch(
        [
            (
                "Graphiti stores four timestamps per edge: valid_at, invalid_at, created_at, and expired_at.",
                "Graphiti tracks four timestamps on each graph edge.",
            ),
            (
                "Graphiti stores four timestamps per edge: valid_at, invalid_at, created_at, and expired_at.",
                "Graphiti requires an Oracle 19c cluster and permanently deletes old facts.",
            ),
        ]
    )
    assert verdicts[0][0] is True, f"Expected Yes entailment, got: {verdicts[0]}"
    assert verdicts[1][0] is False, f"Expected No contradiction, got: {verdicts[1]}"

    # Verify safe VRAM ceiling AND deterministic VRAM release back near baseline
    after = query_vram_mb()
    assert rack.lease.peak_vram_mb <= MAX_SAFE_VRAM_MB, (
        f"Peak VRAM {rack.lease.peak_vram_mb} MB exceeded {MAX_SAFE_VRAM_MB} MB ceiling! "
        f"History: {rack.lease.lease_history}"
    )
    assert after.used_mb <= baseline.used_mb + 250, (
        f"VRAM leak detected! baseline={baseline.used_mb} MB, after={after.used_mb} MB"
    )
    print("\nM3 LIVE GPU LEASE HISTORY:", rack.lease.lease_history)
