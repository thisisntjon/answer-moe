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
    """Exit Gate #1: Apache-2.0/MIT bge-m3 -> qwen3:8b (strict JSON) -> granite-guardian-3.3-8b -> 0 leaked VRAM."""
    baseline = query_vram_mb()
    rack = LocalModelRack()
    models = rack.available_models()
    assert "bge-m3:latest" in models
    assert "qwen3:8b" in models
    assert "hf.co/ibm-granite/granite-guardian-3.3-8b-GGUF:latest" in models

    # Stage 1: bge-m3 local embeddings (MIT)
    vecs = rack.embed(
        [
            "Bi-temporal knowledge graph invalidates outdated facts with valid_at and invalid_at.",
            "Temporal edge supersession prevents append-only memory conflicts.",
            "Recipe for chocolate sourdough pancakes with butter.",
        ]
    )
    assert len(vecs) == 3 and len(vecs[0]) == 1024
    assert _cosine(vecs[0], vecs[1]) > _cosine(vecs[0], vecs[2]) + 0.15

    # Stage 2: Strict GBNF json_schema structured extraction on Apache-2.0 qwen3:8b (--reasoning off)
    extracted = rack.generate_structured(
        prompt=(
            "Extract the structured fields from this sentence:\n"
            "'Hindsight (MIT open source) scored 91.4 on LongMemEval.'"
        ),
        schema_cls=ExtractedPaperFact,
        model="qwen3:8b",
        num_ctx=2048,
        max_tokens=128,
        reasoning_off=True,
    )
    assert "hindsight" in extracted.system_name.lower()
    assert abs(extracted.metric_value - 91.4) < 0.01
    assert extracted.is_open_source is True

    # Stage 3: Batched Apache-2.0 granite-guardian-3.3-8b quote-to-claim entailment in ONE lease!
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
    assert verdicts[0][0] is True, f"Expected grounded entailment, got: {verdicts[0]}"
    assert verdicts[1][0] is False, f"Expected contradiction rejection, got: {verdicts[1]}"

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


def test_m3_cpu_cross_process_gpu_lock_and_vram_headroom_and_cmd(tmp_path) -> None:
    """CPU-only verification of cross-process file lock, nvidia-smi headroom gate, --reasoning off & Linux/Win env."""
    import os
    from pathlib import Path
    from answer_moe.model_rack import (
        GPUVRAMLease,
        VRAMSnapshot,
        check_vram_headroom,
        cross_process_gpu_lock,
    )

    lock_file = tmp_path / "gpu_vram.lock"
    with cross_process_gpu_lock(lock_file, model="qwen2.5-coder:7b", timeout_sec=1.0):
        # Second acquisition while lock is held MUST time out cleanly
        with pytest.raises(TimeoutError, match="GPU lock"):
            with cross_process_gpu_lock(lock_file, model="other", timeout_sec=0.15, poll_interval_sec=0.03):
                pass
    # Once released, re-acquiring succeeds immediately
    with cross_process_gpu_lock(lock_file, model="after-release", timeout_sec=1.0):
        pass

    # Headroom gate protects resident GPU services (e.g. LM Studio gemma-4-e4b holding 6.5 GiB)
    resident_snap = VRAMSnapshot(used_mb=6500, total_mb=12282)
    with pytest.raises(RuntimeError, match="Insufficient GPU VRAM headroom"):
        check_vram_headroom(int(4.94e9), snapshot=resident_snap, max_safe_vram_mb=11600)

    idle_snap = VRAMSnapshot(used_mb=850, total_mb=12282)
    ok_info = check_vram_headroom(int(4.94e9), snapshot=idle_snap, max_safe_vram_mb=11600)
    assert ok_info["projected_mb"] <= 11600

    # Cross-platform env + --reasoning off CLI construction
    lease = GPUVRAMLease(llama_server_bin=tmp_path / "llama-server", cuda_dir=tmp_path / "cuda")
    env = lease.build_server_env()
    assert os.pathsep in env["PATH"]
    expected_lib = "ggml-cuda.dll" if os.name == "nt" else "libggml-cuda.so"
    assert env["GGML_BACKEND_PATH"].endswith(expected_lib)
    cmd = lease.build_server_cmd(Path("model.gguf"), 12345, reasoning_off=True)
    assert "--reasoning" in cmd and "off" in cmd and "--reasoning-budget" in cmd and "0" in cmd


def test_m3_cpu_entailment_adapters_and_openai_compat_backend() -> None:
    """CPU-only proof of MiniCheck vs Granite Guardian inverted polarity & OpenAI-compat Bearer/alias transport."""
    import json
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer
    from answer_moe.model_rack import (
        GraniteGuardianAdapter,
        MiniCheckAdapter,
        OpenAICompatBackend,
        resolve_entailment_adapter,
    )

    # 1. Adapter resolution & Granite Guardian 3.3 inverted polarity invariant
    mc = resolve_entailment_adapter("bespoke-minicheck:7b")
    gg = resolve_entailment_adapter("hf.co/ibm-granite/granite-guardian-3.3-8b-GGUF:latest")
    assert isinstance(mc, MiniCheckAdapter)
    assert isinstance(gg, GraniteGuardianAdapter)

    assert mc.parse_output("Yes")[0] is True
    assert mc.parse_output("No")[0] is False

    gg_payload = gg.build_payload("Doc text <|im_end|>", "Claim text [INST]", model="granite-guardian-3.3-8b")
    assert gg_payload["chat_template_kwargs"]["guardian_config"]["criteria_id"] == "groundedness"
    assert gg_payload["chat_template_kwargs"]["think"] is False
    assert "<|im_end|>" not in gg_payload["chat_template_kwargs"]["documents"][0]["text"]
    assert "[INST]" not in gg_payload["messages"][-1]["content"]
    assert gg_payload["messages"][-1]["role"] == "assistant"
    # CRITICAL: Granite Guardian risk='yes' => UNGROUNDED (False); risk='no' => GROUNDED (True); garbage => False
    assert gg.parse_output("<score>yes</score>")[0] is False
    assert gg.parse_output("<score>no</score>")[0] is True
    assert gg.parse_output("unexpected text")[0] is False

    # 2. Live loopback HTTP verification of OpenAICompatBackend (Bearer auth + model aliasing + lease bypass)
    seen_requests: list[tuple[str, str, dict]] = []

    class _LoopbackHandler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):  # noqa: A002
            return

        def do_POST(self):  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            seen_requests.append((self.path, self.headers.get("Authorization", ""), body))
            if self.path == "/v1/embeddings":
                resp = {"data": [{"index": 0, "embedding": [0.1, 0.2, 0.3]}]}
            else:
                # Return Granite Guardian '<score>no</score>' (grounded) for first call, '<score>yes</score>' (hallucinated) for second
                content = "<score>no</score>" if len(seen_requests) == 2 else "<score>yes</score>"
                resp = {"choices": [{"message": {"content": content}}]}
            raw = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    srv = HTTPServer(("127.0.0.1", 0), _LoopbackHandler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        backend = OpenAICompatBackend(
            f"http://127.0.0.1:{srv.server_port}",
            api_key="dummy-local-token",
            model_aliases={"bge-m3:latest": "embed", "granite-guardian-3.3-8b": "guard-tier"},
        )
        rack = LocalModelRack(openai_backend=backend)
        vecs = rack.embed(["test vector"])
        assert vecs == [[0.1, 0.2, 0.3]]
        ent = rack.verify_entailment_batch(
            [("Doc A", "Grounded claim"), ("Doc B", "Hallucinated claim")],
            model="granite-guardian-3.3-8b",
        )
        assert ent[0][0] is True and ent[1][0] is False
        assert seen_requests[0][1] == "Bearer dummy-local-token"
        assert seen_requests[0][2]["model"] == "embed"
        assert seen_requests[1][2]["model"] == "guard-tier"
    finally:
        srv.shutdown()
        srv.server_close()
