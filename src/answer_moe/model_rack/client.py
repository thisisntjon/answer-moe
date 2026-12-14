"""Typed local specialist model rack over direct cuda_v12 llama-server (M3)."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Optional, TypeVar

import httpx
from pydantic import BaseModel, ValidationError

from answer_moe.model_rack.entailment import (
    EntailmentAdapter,
    resolve_entailment_adapter,
    sanitize_untrusted_prompt_text,
)
from answer_moe.model_rack.gpu_lease import (
    DEFAULT_NVME_HOT_CACHE,
    DEFAULT_OLLAMA_MODELS_DIR,
    GPUVRAMLease,
    list_local_models,
)

T = TypeVar("T", bound=BaseModel)

TASK_MODEL_MAP: dict[str, str] = {
    "embed": "bge-m3:latest",
    "entailment": "hf.co/ibm-granite/granite-guardian-3.3-8b-GGUF:latest",
    "fast_json": "qwen3:8b",
    "extract": "qwen3:14b",
    "synthesis": "gpt-oss:20b",
    "deep_code_research": "qwen3:30b-a3b",
    "guard": "hf.co/ibm-granite/granite-guardian-3.3-8b-GGUF:latest",
}


class OpenAICompatBackend:
    """Opt-in OpenAI-compatible HTTP transport (e.g. local Squire :4000 gateway) with Bearer auth & model aliases."""

    def __init__(
        self,
        base_url: str,
        *,
        api_key: str = "",
        model_aliases: Optional[dict[str, str]] = None,
        timeout_sec: float = 120.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model_aliases = dict(model_aliases or {})
        self.timeout_sec = timeout_sec

    @classmethod
    def from_env(cls, *, timeout_sec: float = 120.0) -> Optional["OpenAICompatBackend"]:
        url = os.environ.get("ANSWER_MOE_OPENAI_BASE_URL", "").strip()
        if not url:
            return None
        key = os.environ.get("ANSWER_MOE_OPENAI_API_KEY", "").strip()
        raw_map = os.environ.get("ANSWER_MOE_MODEL_ALIASES", "").strip()
        aliases = json.loads(raw_map) if raw_map else {}
        return cls(url, api_key=key, model_aliases=aliases, timeout_sec=timeout_sec)

    def resolve_model(self, model: str) -> str:
        return self.model_aliases.get(model, model)

    def headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}

    def post_json(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        req = dict(payload)
        if "model" in req:
            req["model"] = self.resolve_model(str(req["model"]))
        r = httpx.post(f"{self.base_url}{path}", json=req, headers=self.headers(), timeout=self.timeout_sec)
        r.raise_for_status()
        return dict(r.json())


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
        ollama_dir: Optional[Path] = None,
        hot_cache_dir: Optional[Path] = None,
        timeout_sec: float = 120.0,
        openai_backend: Optional[OpenAICompatBackend] = None,
    ) -> None:
        self.timeout_sec = timeout_sec
        self.lease = GPUVRAMLease(ollama_dir=ollama_dir, hot_cache_dir=hot_cache_dir)
        self.openai_backend = openai_backend if openai_backend is not None else OpenAICompatBackend.from_env(timeout_sec=timeout_sec)

    def available_models(self) -> list[str]:
        return list_local_models(ollama_dir=self.lease.ollama_dir, lmstudio_dir=self.lease.lmstudio_dir)

    def _post_ephemeral(self, base_url: Optional[str], path: str, payload: dict[str, Any]) -> dict[str, Any]:
        if base_url is None:
            assert self.openai_backend is not None
            return self.openai_backend.post_json(path, payload)
        r = httpx.post(f"{base_url}{path}", json=payload, timeout=self.timeout_sec)
        r.raise_for_status()
        return dict(r.json())

    def embed(self, texts: list[str], *, model: str = TASK_MODEL_MAP["embed"]) -> list[list[float]]:
        """Generate dense local embeddings using bge-m3 under exclusive GPU VRAM lease or opt-in OpenAI backend."""
        if not texts:
            return []
        payload = {"model": model, "input": texts}
        if self.openai_backend is not None:
            data = self._post_ephemeral(None, "/v1/embeddings", payload)
        else:
            with self.lease.acquire(model, mode="embed", num_ctx=2048) as srv:
                data = self._post_ephemeral(srv.base_url, "/v1/embeddings", payload)
        rows = sorted(data["data"], key=lambda item: int(item["index"]))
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
        reasoning_off: bool = True,
        max_retries: int = 1,
    ) -> T:
        """Run GBNF json_schema constrained local generation with Pydantic ValidationError repair."""
        schema = schema_cls.model_json_schema()
        messages = [{"role": "system", "content": system}, {"role": "user", "content": prompt}]

        def _run_loop(base_url: Optional[str]) -> T:
            last_err: Optional[Exception] = None
            for attempt in range(max_retries + 1):
                payload: dict[str, Any] = {
                    "model": model,
                    "messages": messages,
                    "response_format": {"type": "json_schema", "json_schema": {"name": schema_cls.__name__, "strict": True, "schema": schema}},
                    "temperature": 0.0,
                    "max_tokens": max_tokens,
                }
                if reasoning_off:
                    payload["chat_template_kwargs"] = {"enable_thinking": False}
                data = self._post_ephemeral(base_url, "/v1/chat/completions", payload)
                content = _strip_json_fences(str(data["choices"][0]["message"].get("content") or ""))
                try:
                    return schema_cls.model_validate_json(content)
                except (ValidationError, ValueError) as exc:
                    last_err = exc
                    if attempt >= max_retries:
                        break
                    messages.extend([
                        {"role": "assistant", "content": content},
                        {"role": "user", "content": f"JSON failed schema validation: {exc}. Output corrected JSON only."},
                    ])
            raise ValueError(f"Structured generation failed for {schema_cls.__name__} on {model}: {last_err}")

        if self.openai_backend is not None:
            return _run_loop(None)
        with self.lease.acquire(model, mode="chat", num_ctx=num_ctx, n_cpu_moe=n_cpu_moe, reasoning_off=reasoning_off) as srv:
            return _run_loop(srv.base_url)

    def verify_entailment_batch(
        self,
        pairs: list[tuple[str, str]],
        *,
        model: str = TASK_MODEL_MAP["entailment"],
        num_ctx: int = 4096,
        adapter: Optional[EntailmentAdapter] = None,
    ) -> list[tuple[bool, str]]:
        """Batch quote-to-claim groundedness verification in ONE GPU lease with adapter-normalized polarity."""
        if not pairs:
            return []
        ent_adapter = adapter or resolve_entailment_adapter(model)

        def _eval_all(base_url: Optional[str]) -> list[tuple[bool, str]]:
            out: list[tuple[bool, str]] = []
            for document, claim in pairs:
                data = self._post_ephemeral(base_url, "/v1/chat/completions", ent_adapter.build_payload(document, claim, model=model))
                raw = str(data["choices"][0]["message"].get("content") or "").strip()
                out.append(ent_adapter.parse_output(raw))
            return out

        if self.openai_backend is not None:
            return _eval_all(None)
        with self.lease.acquire(model, mode="chat", num_ctx=num_ctx) as srv:
            return _eval_all(srv.base_url)

    def verify_entailment(
        self,
        document: str,
        claim: str,
        *,
        model: str = TASK_MODEL_MAP["entailment"],
    ) -> tuple[bool, str]:
        return self.verify_entailment_batch([(document, claim)], model=model)[0]
