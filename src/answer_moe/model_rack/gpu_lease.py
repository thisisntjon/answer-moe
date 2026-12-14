"""Single-owner 12 GB GPU VRAM lease via direct cuda_v12 llama-server (M3).

Uses Ollama's bundled llama-server pinned to cuda_v12 (guaranteeing 100% deterministic
VRAM release on process exit). Resolves configured Ollama manifests, LM Studio GGUF files,
and an optional fast NVMe hot-cache directory via environment variables (answer_moe.config).
"""

from __future__ import annotations

import json
import math
import os
import shutil
import socket
import subprocess
import tempfile
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator, Optional

if os.name == "nt":
    import msvcrt
else:  # pragma: no cover - POSIX branch
    import fcntl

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
MAX_SAFE_VRAM_MB = 11600  # Conservative ceiling for 12 GB consumer GPU (11600 MiB)
DEFAULT_KV_OVERHEAD_MB = 1024


def get_gpu_lock_path() -> Path:
    """Resolve host-wide cross-process GPU lockfile path from env or system temp directory."""
    env_val = os.environ.get("ANSWER_MOE_GPU_LOCK_PATH", "").strip()
    if env_val:
        return Path(env_val).expanduser()
    return Path(tempfile.gettempdir()) / "answer_moe_gpu_vram.lock"


@contextmanager
def cross_process_gpu_lock(
    lock_path: Optional[Path] = None,
    *,
    model: str = "unknown",
    timeout_sec: float = 30.0,
    poll_interval_sec: float = 0.05,
) -> Iterator[Path]:
    """Host-wide exclusive OS file lock preventing concurrent Python GPU callers from colliding."""
    target = lock_path or get_gpu_lock_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(target), os.O_CREAT | os.O_RDWR, 0o600)
    acquired = False
    deadline = time.monotonic() + timeout_sec
    try:
        while True:
            try:
                if os.name == "nt":
                    os.lseek(fd, 0, os.SEEK_SET)
                    msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
                else:  # pragma: no cover - POSIX branch
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                acquired = True
                break
            except OSError as exc:
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"Timed out after {timeout_sec:.1f}s waiting for GPU lock: {target}") from exc
                time.sleep(poll_interval_sec)
        meta = json.dumps({"pid": os.getpid(), "model": model, "acquired_at": datetime.now(timezone.utc).isoformat()}).encode("utf-8")
        os.lseek(fd, 0, os.SEEK_SET)
        os.ftruncate(fd, 0)
        os.write(fd, meta)
        yield target
    finally:
        if acquired:
            try:
                if os.name == "nt":
                    os.lseek(fd, 0, os.SEEK_SET)
                    msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
                else:  # pragma: no cover - POSIX branch
                    fcntl.flock(fd, fcntl.LOCK_UN)
            except OSError:
                pass
        os.close(fd)


def check_vram_headroom(
    blob_bytes: int,
    *,
    snapshot: Optional[VRAMSnapshot] = None,
    max_safe_vram_mb: int = MAX_SAFE_VRAM_MB,
    kv_overhead_mb: int = DEFAULT_KV_OVERHEAD_MB,
    reserve_margin_mb: int = 400,
) -> dict[str, int]:
    """Fail closed before spawning llama-server if VRAM telemetry is unavailable/invalid or headroom is insufficient."""
    snap = snapshot if snapshot is not None else query_vram_mb()
    if snap.total_mb <= 0 or snap.used_mb < 0 or snap.used_mb > snap.total_mb:
        raise RuntimeError(f"Unavailable or invalid GPU VRAM measurement (used={snap.used_mb} MiB, total={snap.total_mb} MiB); aborting spawn.")
    blob_mb = math.ceil(max(0, blob_bytes) / 1_048_576)
    projected_mb = snap.used_mb + blob_mb + kv_overhead_mb
    effective_cap = min(max_safe_vram_mb, snap.total_mb - reserve_margin_mb)
    if effective_cap <= 0 or projected_mb > effective_cap:
        raise RuntimeError(
            f"Insufficient GPU VRAM headroom: resident={snap.used_mb} MiB + blob={blob_mb} MiB + "
            f"kv={kv_overhead_mb} MiB = {projected_mb} MiB > safe cap {effective_cap} MiB "
            f"(total={snap.total_mb} MiB). Preserve resident services; aborting spawn."
        )
    return {"used_mb": snap.used_mb, "total_mb": snap.total_mb, "blob_mb": blob_mb, "projected_mb": projected_mb, "cap_mb": effective_cap}


def has_local_gpu_rack(
    required_models: tuple[str, ...] = ("bge-m3:latest", "qwen3:8b", "hf.co/ibm-granite/granite-guardian-3.3-8b-GGUF:latest"),
) -> bool:
    """Return True only when local llama-server binary and requested model weights are available."""
    if not get_llama_server_bin().exists():
        return False
    avail = set(list_local_models(ollama_dir=get_ollama_models_dir(), lmstudio_dir=get_lmstudio_dir()))
    return all(m in avail for m in required_models)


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
    src = resolve_model_blob(model, ollama_dir=ollama_dir, lmstudio_dir=lmstudio_dir, hot_cache_dir=Path("__bypass_hot_cache__"))
    hot_cache_dir.mkdir(parents=True, exist_ok=True)
    target_name = src.name if src.name.endswith(".gguf") else f"{src.name}.gguf"
    dst = hot_cache_dir / target_name
    src_size = src.stat().st_size
    if dst.exists() and dst.stat().st_size == src_size:
        return {"model": model, "source": str(src), "cached_path": str(dst), "size_gb": round(src_size / 1e9, 2), "copied": False, "elapsed_s": 0.0}
    t0 = time.perf_counter()
    tmp = dst.with_suffix(".tmp")
    shutil.copy2(src, tmp)
    tmp.replace(dst)
    return {"model": model, "source": str(src), "cached_path": str(dst), "size_gb": round(src_size / 1e9, 2), "copied": True, "elapsed_s": round(time.perf_counter() - t0, 2)}


class GPUVRAMLease:
    """Single-owner sequential 12 GB VRAM lock over direct cuda_v12 llama-server."""

    def __init__(
        self,
        *,
        llama_server_bin: Optional[Path] = None,
        cuda_dir: Optional[Path] = None,
        ollama_dir: Optional[Path] = None,
        lmstudio_dir: Optional[Path] = None,
        hot_cache_dir: Optional[Path] = None,
        lock_path: Optional[Path] = None,
        max_safe_vram_mb: int = MAX_SAFE_VRAM_MB,
    ) -> None:
        self.llama_server_bin = llama_server_bin if llama_server_bin is not None else get_llama_server_bin()
        self.cuda_dir = cuda_dir if cuda_dir is not None else get_cuda_backend_dir()
        self.ollama_dir = ollama_dir if ollama_dir is not None else get_ollama_models_dir()
        self.lmstudio_dir = lmstudio_dir if lmstudio_dir is not None else get_lmstudio_dir()
        self.hot_cache_dir = hot_cache_dir if hot_cache_dir is not None else get_nvme_hot_cache_dir()
        self.lock_path = lock_path
        self.max_safe_vram_mb = max_safe_vram_mb
        self._lock = threading.Lock()
        self.peak_vram_mb: int = 0
        self.lease_history: list[dict[str, int | float | str]] = []

    def build_server_env(self) -> dict[str, str]:
        """Build cross-platform Windows/Linux CUDA environment for llama-server."""
        env = os.environ.copy()
        path_entries = f"{self.cuda_dir}{os.pathsep}{self.llama_server_bin.parent}"
        env["PATH"] = f"{path_entries}{os.pathsep}{env.get('PATH', '')}"
        cuda_lib = "ggml-cuda.dll" if os.name == "nt" else "libggml-cuda.so"
        env["GGML_BACKEND_PATH"] = str(self.cuda_dir / cuda_lib)
        env["CUDA_VISIBLE_DEVICES"] = "0"
        return env

    def build_server_cmd(
        self,
        blob: Path,
        port: int,
        *,
        mode: str = "chat",
        num_ctx: int = 4096,
        n_cpu_moe: Optional[int] = None,
        reasoning_off: bool = False,
    ) -> list[str]:
        """Build deterministic llama-server CLI invocation (incl. optional --reasoning off)."""
        cmd = [
            str(self.llama_server_bin), "-m", str(blob), "--port", str(port), "--host", "127.0.0.1",
            "-c", str(num_ctx), "-np", "1", "-t", "8", "--no-webui", "--offline", "--load-mode", "mmap",
        ]
        if mode == "embed":
            cmd.append("--embeddings")
        if n_cpu_moe is not None and n_cpu_moe > 0:
            cmd.extend(["--n-cpu-moe", str(n_cpu_moe)])
        if reasoning_off:
            cmd.extend(["--reasoning", "off", "--reasoning-budget", "0"])
        return cmd

    @contextmanager
    def acquire(
        self,
        model: str,
        *,
        mode: str = "chat",
        num_ctx: int = 4096,
        n_cpu_moe: Optional[int] = None,
        reasoning_off: bool = False,
        load_timeout_sec: float = 450.0,
        lock_timeout_sec: float = 30.0,
    ) -> Iterator[LeasedServer]:
        """Boot one specialist model on CUDA0 under cross-process lock + VRAM gate, then terminate cleanly."""
        if not self.llama_server_bin.exists():
            raise FileNotFoundError(f"llama-server binary not found: {self.llama_server_bin}")
        blob = resolve_model_blob(model, ollama_dir=self.ollama_dir, lmstudio_dir=self.lmstudio_dir, hot_cache_dir=self.hot_cache_dir)
        with self._lock, cross_process_gpu_lock(self.lock_path, model=model, timeout_sec=lock_timeout_sec):
            before = query_vram_mb()
            check_vram_headroom(blob.stat().st_size, snapshot=before, max_safe_vram_mb=self.max_safe_vram_mb)
            port = _free_port()
            env = self.build_server_env()
            cmd = self.build_server_cmd(blob, port, mode=mode, num_ctx=num_ctx, n_cpu_moe=n_cpu_moe, reasoning_off=reasoning_off)
            t0 = time.perf_counter()
            proc = subprocess.Popen(cmd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            base_url = f"http://127.0.0.1:{port}"
            stop_poll, sampled_peak = threading.Event(), [before.used_mb]
            def _poll_vram() -> None:
                while not stop_poll.wait(0.25):
                    s = query_vram_mb()
                    if s.total_mb > 0 and s.used_mb > sampled_peak[0]:
                        sampled_peak[0] = s.used_mb
            poller = threading.Thread(target=_poll_vram, daemon=True)
            poller.start()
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
                yield LeasedServer(model=model, blob_path=blob, base_url=base_url, load_seconds=round(time.perf_counter() - t0, 2))
            finally:
                stop_poll.set()
                poller.join(timeout=1.0)
                during = query_vram_mb()
                lease_peak = max(before.used_mb, during.used_mb, sampled_peak[0])
                self.peak_vram_mb = max(self.peak_vram_mb, lease_peak)
                proc.terminate()
                try:
                    proc.wait(timeout=4.0)
                except Exception:
                    proc.kill()
                    proc.wait(timeout=2.0)
                time.sleep(0.25)
                after = query_vram_mb()
                self.lease_history.append({
                    "model": model, "pid": proc.pid, "returncode": proc.returncode if proc.returncode is not None else -1,
                    "blob_path": str(blob), "blob_gb": round(blob.stat().st_size / 1e9, 2),
                    "load_seconds": round(time.perf_counter() - t0, 2), "vram_before_mb": before.used_mb,
                    "vram_during_mb": during.used_mb, "vram_peak_sampled_mb": lease_peak,
                    "vram_after_mb": after.used_mb, "vram_total_mb": during.total_mb,
                })
