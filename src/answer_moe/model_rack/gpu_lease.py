"""Single-owner 12 GB GPU VRAM lease via direct cuda_v12 llama-server (M3).

Uses Ollama's bundled llama-server pinned to cuda_v12 (guaranteeing 100% deterministic
VRAM release on process exit). Resolves configured Ollama manifests, LM Studio GGUF files,
and an optional fast NVMe hot-cache directory via environment variables (answer_moe.config).
"""

from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Optional

import httpx

from answer_moe.config import (
    get_cuda_backend_dir,
    get_llama_server_bin,
    get_lmstudio_dir,
    get_nvme_hot_cache_dir,
    get_ollama_lib_dir,
    get_ollama_models_dir,
)

DEFAULT_OLLAMA_LIB = get_ollama_lib_dir()
DEFAULT_LLAMA_SERVER = get_llama_server_bin()
DEFAULT_CUDA_DIR = get_cuda_backend_dir()
DEFAULT_OLLAMA_MODELS_DIR = get_ollama_models_dir()
DEFAULT_LMSTUDIO_DIR = get_lmstudio_dir()
DEFAULT_NVME_HOT_CACHE = get_nvme_hot_cache_dir()
MAX_SAFE_VRAM_MB = 11600  # Conservative ceiling for 12 GB consumer GPU


@dataclass(frozen=True)
class VRAMSnapshot:
    used_mb: int
    total_mb: int


@dataclass(frozen=True)
class LeasedServer:
    model: str
    blob_path: Path
    base_url: str
    load_seconds: float


def query_vram_mb() -> VRAMSnapshot:
    """Read live GPU VRAM usage via nvidia-smi (returns 0/0 if unavailable)."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5.0,
            stderr=subprocess.DEVNULL,
        ).strip()
        first = out.splitlines()[0].split(",")
        return VRAMSnapshot(used_mb=int(first[0].strip()), total_mb=int(first[1].strip()))
    except Exception:
        return VRAMSnapshot(used_mb=0, total_mb=0)


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def list_local_models(
    ollama_dir: Path = DEFAULT_OLLAMA_MODELS_DIR,
    lmstudio_dir: Path = DEFAULT_LMSTUDIO_DIR,
) -> list[str]:
    """List all locally available Ollama manifest models and LM Studio GGUFs."""
    names: list[str] = []
    lib_root = ollama_dir / "manifests" / "registry.ollama.ai" / "library"
    if lib_root.exists():
        for f in sorted(lib_root.rglob("*")):
            if f.is_file():
                rel = f.relative_to(lib_root)
                names.append(f"{rel.parent.as_posix()}:{rel.name}")
    hf_root = ollama_dir / "manifests" / "hf.co"
    if hf_root.exists():
        for f in sorted(hf_root.rglob("*")):
            if f.is_file():
                rel = f.relative_to(hf_root)
                names.append(f"hf.co/{rel.parent.as_posix()}:{rel.name}")
    if lmstudio_dir.exists():
        for g in sorted(lmstudio_dir.rglob("*.gguf")):
            if not g.name.lower().startswith("mmproj"):
                names.append(f"lmstudio:{g.stem}")
    return sorted(set(names))


def has_local_gpu_rack(required_models: tuple[str, ...] = ("bge-m3:latest", "qwen2.5:3b", "bespoke-minicheck:7b")) -> bool:
    """Return True only when local llama-server binary and requested model weights are available."""
    if not DEFAULT_LLAMA_SERVER.exists():
        return False
    avail = set(list_local_models(ollama_dir=DEFAULT_OLLAMA_MODELS_DIR, lmstudio_dir=DEFAULT_LMSTUDIO_DIR))
    return all(m in avail for m in required_models)


def resolve_model_blob(
    model: str,
    *,
    ollama_dir: Path = DEFAULT_OLLAMA_MODELS_DIR,
    lmstudio_dir: Path = DEFAULT_LMSTUDIO_DIR,
    hot_cache_dir: Path = DEFAULT_NVME_HOT_CACHE,
) -> Path:
    """Resolve an Ollama model tag, LM Studio GGUF name, or direct path to its GGUF blob."""
    direct = Path(model)
    if direct.exists() and direct.is_file():
        return direct

    if model.startswith("lmstudio:"):
        stem = model.split(":", 1)[1].lower()
        if hot_cache_dir.exists():
            for g in hot_cache_dir.glob("*.gguf"):
                if g.stem.lower() == stem and g.stat().st_size > 0:
                    return g
        for g in lmstudio_dir.rglob("*.gguf"):
            if g.stem.lower() == stem:
                return g
        raise FileNotFoundError(f"LM Studio GGUF not found: {model}")

    # Resolve Ollama manifest (registry.ollama.ai/library/<name>/<tag> or hf.co/<repo>/<tag>)
    if ":" in model:
        repo, tag = model.rsplit(":", 1)
    else:
        repo, tag = model, "latest"

    if repo.startswith("hf.co/"):
        mf_path = ollama_dir / "manifests" / repo / tag
    else:
        mf_path = ollama_dir / "manifests" / "registry.ollama.ai" / "library" / repo / tag
    if not mf_path.exists():
        raise FileNotFoundError(f"Ollama manifest not found for '{model}': {mf_path}")

    mf = json.loads(mf_path.read_text(encoding="utf-8"))
    digest: Optional[str] = None
    for layer in mf.get("layers", []):
        if layer.get("mediaType") == "application/vnd.ollama.image.model":
            digest = str(layer["digest"]).replace(":", "-")
            break
    if not digest:
        raise ValueError(f"No model weight layer found in manifest: {mf_path}")

    # Prefer fast NVMe hot-cache copy if present (avoids cold SATA QLC read lag on V:)
    cached = hot_cache_dir / f"{digest}.gguf"
    if cached.exists() and cached.stat().st_size > 0:
        return cached

    blob = ollama_dir / "blobs" / digest
    if not blob.exists():
        raise FileNotFoundError(f"Ollama blob missing on disk: {blob}")
    return blob


def cache_model_to_nvme(
    model: str,
    *,
    ollama_dir: Path = DEFAULT_OLLAMA_MODELS_DIR,
    lmstudio_dir: Path = DEFAULT_LMSTUDIO_DIR,
    hot_cache_dir: Path = DEFAULT_NVME_HOT_CACHE,
) -> dict[str, str | float | bool]:
    """Copy a cold SATA QLC model blob onto fast local NVMe cache atomically (idempotent)."""
    # Resolve source directly bypassing existing cache check so we verify source size
    src = resolve_model_blob(
        model,
        ollama_dir=ollama_dir,
        lmstudio_dir=lmstudio_dir,
        hot_cache_dir=Path("__bypass_hot_cache__"),
    )
    hot_cache_dir.mkdir(parents=True, exist_ok=True)
    target_name = src.name if src.name.endswith(".gguf") else f"{src.name}.gguf"
    dst = hot_cache_dir / target_name
    src_size = src.stat().st_size
    if dst.exists() and dst.stat().st_size == src_size:
        return {
            "model": model,
            "source": str(src),
            "cached_path": str(dst),
            "size_gb": round(src_size / 1e9, 2),
            "copied": False,
            "elapsed_s": 0.0,
        }
    t0 = time.perf_counter()
    tmp = dst.with_suffix(".tmp")
    shutil.copy2(src, tmp)
    tmp.replace(dst)
    return {
        "model": model,
        "source": str(src),
        "cached_path": str(dst),
        "size_gb": round(src_size / 1e9, 2),
        "copied": True,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


class GPUVRAMLease:
    """Single-owner sequential 12 GB VRAM lock over direct cuda_v12 llama-server.exe."""

    def __init__(
        self,
        *,
        llama_server_bin: Path = DEFAULT_LLAMA_SERVER,
        cuda_dir: Path = DEFAULT_CUDA_DIR,
        ollama_dir: Path = DEFAULT_OLLAMA_MODELS_DIR,
        lmstudio_dir: Path = DEFAULT_LMSTUDIO_DIR,
        hot_cache_dir: Path = DEFAULT_NVME_HOT_CACHE,
    ) -> None:
        self.llama_server_bin = llama_server_bin
        self.cuda_dir = cuda_dir
        self.ollama_dir = ollama_dir
        self.lmstudio_dir = lmstudio_dir
        self.hot_cache_dir = hot_cache_dir
        self._lock = threading.Lock()
        self.peak_vram_mb: int = 0
        self.lease_history: list[dict[str, int | float | str]] = []

    @contextmanager
    def acquire(
        self,
        model: str,
        *,
        mode: str = "chat",
        num_ctx: int = 4096,
        n_cpu_moe: Optional[int] = None,
        load_timeout_sec: float = 450.0,
    ) -> Iterator[LeasedServer]:
        """Boot one specialist model on CUDA0, yield its OpenAI URL, then terminate cleanly."""
        if not self.llama_server_bin.exists():
            raise FileNotFoundError(f"llama-server.exe not found: {self.llama_server_bin}")
        blob = resolve_model_blob(
            model,
            ollama_dir=self.ollama_dir,
            lmstudio_dir=self.lmstudio_dir,
            hot_cache_dir=self.hot_cache_dir,
        )
        with self._lock:
            port = _free_port()
            env = os.environ.copy()
            env["PATH"] = f"{self.cuda_dir};{self.llama_server_bin.parent};" + env.get("PATH", "")
            env["GGML_BACKEND_PATH"] = str(self.cuda_dir / "ggml-cuda.dll")
            env["CUDA_VISIBLE_DEVICES"] = "0"

            cmd = [
                str(self.llama_server_bin),
                "-m", str(blob),
                "--port", str(port),
                "--host", "127.0.0.1",
                "-c", str(num_ctx),
                "-np", "1",
                "-t", "8",  # Pin CPU layers/prep to i9-12900K's 8 fast P-cores
                "--no-webui",
                "--offline",
                "--load-mode", "mmap",
            ]
            if mode == "embed":
                cmd.append("--embeddings")
            if n_cpu_moe is not None and n_cpu_moe > 0:
                cmd.extend(["--n-cpu-moe", str(n_cpu_moe)])

            before = query_vram_mb()
            t0 = time.perf_counter()
            proc = subprocess.Popen(cmd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            base_url = f"http://127.0.0.1:{port}"
            try:
                deadline = time.monotonic() + load_timeout_sec
                ready = False
                while time.monotonic() < deadline:
                    if proc.poll() is not None:
                        raise RuntimeError(f"llama-server exited early (code={proc.returncode}) loading {model}")
                    try:
                        if httpx.get(f"{base_url}/health", timeout=0.5).status_code == 200:
                            ready = True
                            break
                    except Exception:
                        pass
                    time.sleep(0.25)
                if not ready:
                    raise TimeoutError(f"Timed out after {load_timeout_sec}s loading {model} ({blob})")

                load_s = round(time.perf_counter() - t0, 2)
                yield LeasedServer(model=model, blob_path=blob, base_url=base_url, load_seconds=load_s)
            finally:
                during = query_vram_mb()
                self.peak_vram_mb = max(self.peak_vram_mb, before.used_mb, during.used_mb)
                proc.terminate()
                try:
                    proc.wait(timeout=4.0)
                except Exception:
                    proc.kill()
                    proc.wait(timeout=2.0)
                time.sleep(0.25)
                after = query_vram_mb()
                self.lease_history.append(
                    {
                        "model": model,
                        "blob_gb": round(blob.stat().st_size / 1e9, 2),
                        "load_seconds": round(time.perf_counter() - t0, 2),
                        "vram_before_mb": before.used_mb,
                        "vram_during_mb": during.used_mb,
                        "vram_after_mb": after.used_mb,
                        "vram_total_mb": during.total_mb,
                    }
                )
