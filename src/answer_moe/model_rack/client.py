"""Typed local specialist model rack over direct cuda_v12 llama-server (M3)."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Optional, TypeVar

import httpx
from pydantic import BaseModel, ValidationError

from answer_moe.model_rack.gpu_lease import (
    DEFAULT_NVME_HOT_CACHE,
    DEFAULT_OLLAMA_MODELS_DIR,
    GPUVRAMLease,
    list_local_models,
)

T = TypeVar("T", bound=BaseModel)

TASK_MODEL_MAP: dict[str, str] = {
    "embed": "bge-m3:latest",
    "entailment": "bespoke-minicheck:7b",
    "fast_json": "qwen2.5:3b",
    "extract": "qwen3:14b",
    "synthesis": "gpt-oss:20b",
    "deep_code_research": "qwen3:30b-a3b",
    "guard": "hf.co/ibm-granite/granite-guardian-3.3-8b-GGUF:latest",
}


def _strip_json_fences(raw: str) -> str:
    text = raw.strip()
    text = re.sub(r"^<think>.*?</think>\s*", "", text, flags=re.DOTALL)
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    return text.strip()


class LocalModelRack:
    """Sequential, strongly typed local specialist rack for RTX 4070 SUPER (12 GB)."""

    def __init__(
        self,
        *,
        ollama_dir: Path = DEFAULT_OLLAMA_MODELS_DIR,
        hot_cache_dir: Path = DEFAULT_NVME_HOT_CACHE,
        timeout_sec: float = 120.0,
    ) -> None:
        self.timeout_sec = timeout_sec
        self.lease = GPUVRAMLease(ollama_dir=ollama_dir, hot_cache_dir=hot_cache_dir)

    def available_models(self) -> list[str]:
        return list_local_models(ollama_dir=self.lease.ollama_dir, lmstudio_dir=self.lease.lmstudio_dir)

    def embed(
        self,
        texts: list[str],
        *,
        model: str = TASK_MODEL_MAP["embed"],
    ) -> list[list[float]]:
        """Generate dense local embeddings using bge-m3 under exclusive GPU VRAM lease."""
        if not texts:
            return []
        with self.lease.acquire(model, mode="embed", num_ctx=2048) as srv:
            r = httpx.post(
                f"{srv.base_url}/v1/embeddings",
                json={"input": texts},
                timeout=self.timeout_sec,
            )
            r.raise_for_status()
            rows = sorted(r.json()["data"], key=lambda item: int(item["index"]))
            return [list(map(float, row["embedding"])) for row in rows]

    def generate_structured(
        self,
        prompt: str,
        schema_cls: type[T],
        *,
        model: str = TASK_MODEL_MAP["fast_json"],
        system: str = "Respond strictly with valid JSON matching the requested schema.",
        num_ctx: int = 4096,
        max_tokens: int = 512,
        n_cpu_moe: Optional[int] = None,
        max_retries: int = 1,
    ) -> T:
        """Run GBNF json_schema constrained local generation with Pydantic ValidationError repair."""
        schema = schema_cls.model_json_schema()
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ]
        last_err: Optional[Exception] = None
        with self.lease.acquire(model, mode="chat", num_ctx=num_ctx, n_cpu_moe=n_cpu_moe) as srv:
            for attempt in range(max_retries + 1):
                payload = {
                    "messages": messages,
                    "response_format": {
                        "type": "json_schema",
                        "json_schema": {"name": schema_cls.__name__, "strict": True, "schema": schema},
                    },
                    "temperature": 0.0,
                    "max_tokens": max_tokens,
                }
                r = httpx.post(
                    f"{srv.base_url}/v1/chat/completions",
                    json=payload,
                    timeout=self.timeout_sec,
                )
                r.raise_for_status()
                msg = r.json()["choices"][0]["message"]
                content = _strip_json_fences(str(msg.get("content") or ""))
                try:
                    return schema_cls.model_validate_json(content)
                except (ValidationError, ValueError) as exc:
                    last_err = exc
                    if attempt >= max_retries:
                        break
                    messages.append({"role": "assistant", "content": content})
                    messages.append(
                        {
                            "role": "user",
                            "content": f"JSON failed schema validation: {exc}. Output corrected JSON only.",
                        }
                    )
        raise ValueError(f"Structured generation failed for {schema_cls.__name__} on {model}: {last_err}")

    def verify_entailment_batch(
        self,
        pairs: list[tuple[str, str]],
        *,
        model: str = TASK_MODEL_MAP["entailment"],
        num_ctx: int = 4096,
    ) -> list[tuple[bool, str]]:
        """Batch quote-to-claim groundedness verification in ONE GPU lease (TABU-MOE-05)."""
        if not pairs:
            return []
        results: list[tuple[bool, str]] = []
        with self.lease.acquire(model, mode="chat", num_ctx=num_ctx) as srv:
            for document, claim in pairs:
                prompt = (
                    f"Document: {document.strip()}\n"
                    f"Claim: {claim.strip()}\n"
                    "Does the Document fully support the Claim? Answer strictly 'Yes' or 'No'."
                )
                r = httpx.post(
                    f"{srv.base_url}/v1/chat/completions",
                    json={
                        "messages": [{"role": "user", "content": prompt}],
                        "temperature": 0.0,
                        "max_tokens": 8,
                    },
                    timeout=self.timeout_sec,
                )
                r.raise_for_status()
                raw = str(r.json()["choices"][0]["message"].get("content") or "").strip()
                cleaned = re.sub(r"<\|[^|]+\|>", "", raw).strip()
                is_yes = bool(re.match(r"^yes\b", cleaned, flags=re.IGNORECASE))
                results.append((is_yes, cleaned or raw))
        return results

    def verify_entailment(
        self,
        document: str,
        claim: str,
        *,
        model: str = TASK_MODEL_MAP["entailment"],
    ) -> tuple[bool, str]:
        return self.verify_entailment_batch([(document, claim)], model=model)[0]
