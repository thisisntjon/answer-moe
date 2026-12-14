"""Fail-closed native v0.2.0 Apache-2.0 GPU shootout & full evidence-capture runner.

Closes Astra audit gates AM-R1..AM-R7 natively on Roach RTX 4070 SUPER:
- Fail-closed preflight (host, absolute outer cuda0.lock O_CREAT|O_EXCL, zero Squire/OpenAI env vars,
  frozen benchmark SHA-256, binary + CUDA DLL SHA-256s, raw Ollama manifests/licenses, raw GGUF header
  binary export + KV extraction + full GGUF blob SHA-256).
- Runs ALL 60 Airlock cases end-to-end (SingleWriterAirlock with Apache-2.0 Granite Guardian + Chamber 3a
  SymPy + 10 bi-temporal multi-hop SQLite DB), paired 30-case Entailment shootout (Granite Guardian vs
  MiniCheck control arm), 8-task GBNF JSON across 3 Apache-2.0 models (qwen2.5-coder:7b, qwen3:8b
  reasoning_off=True, mistral-nemo:12b), and 5-task live paired NAD on isolated public fixtures.
- Streams per-case JSONL traces during execution, continuously samples VRAM, verifies owned llama-server
  PID cleanup via Win32 CreateToolhelp32Snapshot + nvidia-smi pre/post snapshots, and writes SHA256SUMS.txt.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import socket
import struct
import subprocess
import sys
import threading
import time
from dataclasses import asdict
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))
if str(REPO_ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "tools"))

from bounded_command import verify_pids_dead  # noqa: E402

EXPECTED_BENCHMARK_SHA256 = "4814775463f5e20ffa85757203b0a5f384db5f3b16a580439ac2c61d2ddabaee"
FORBIDDEN_OPENAI_ENV_VARS = (
    "ANSWER_MOE_OPENAI_BASE_URL",
    "ANSWER_MOE_OPENAI_API_KEY",
    "ANSWER_MOE_MODEL_ALIASES",
    "OPENAI_BASE_URL",
)
DEFAULT_JSON_MODELS = ("qwen2.5-coder:7b", "qwen3:8b", "mistral-nemo:12b")
DEFAULT_ENTAILMENT_MODELS = (
    "hf.co/ibm-granite/granite-guardian-3.3-8b-GGUF:latest",
    "bespoke-minicheck:7b",
)
PRIMARY_APACHE_ENTAILMENT = "hf.co/ibm-granite/granite-guardian-3.3-8b-GGUF:latest"
DEFAULT_NAD_BASELINE_MODEL = "qwen3:8b"


def sha256_file(path: Path, chunk_bytes: int = 16 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            buf = f.read(chunk_bytes)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def run_nvidia_smi_snapshot() -> dict[str, Any]:
    argv = ["nvidia-smi", "--query-gpu=name,memory.used,memory.total,utilization.gpu", "--format=csv,noheader,nounits"]
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(argv, capture_output=True, text=True, timeout=10.0)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        parsed = None
        if proc.returncode == 0 and proc.stdout.strip():
            parts = [p.strip() for p in proc.stdout.strip().splitlines()[0].split(",")]
            if len(parts) >= 4:
                parsed = {
                    "gpu_name": parts[0],
                    "used_mb": int(parts[1]),
                    "total_mb": int(parts[2]),
                    "util_pct": int(parts[3]),
                }
        return {
            "argv": argv,
            "returncode": proc.returncode,
            "stdout": proc.stdout,
            "stderr": proc.stderr,
            "elapsed_ms": elapsed_ms,
            "parsed": parsed,
        }
    except Exception as exc:
        return {
            "argv": argv,
            "returncode": -1,
            "stdout": "",
            "stderr": f"{type(exc).__name__}: {exc}",
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "parsed": None,
        }


def _safe_slug(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("_")


def _resolve_ollama_manifest(model: str, ollama_dir: Path) -> Path:
    repo, tag = model.rsplit(":", 1) if ":" in model else (model, "latest")
    if repo.startswith("hf.co/"):
        return ollama_dir / "manifests" / repo / tag
    return ollama_dir / "manifests" / "registry.ollama.ai" / "library" / repo / tag


def parse_and_export_gguf_header(blob_path: Path, header_out: Path, *, max_raw_bytes: int = 65536) -> dict[str, Any]:
    """Read raw GGUF header prefix bytes to header_out and parse general.* KV metadata directly from disk."""
    raw_prefix = b""
    general_kv: dict[str, Any] = {}
    meta: dict[str, Any] = {"blob_path": str(blob_path), "blob_size_bytes": blob_path.stat().st_size}

    _SCALAR_FMT = {
        0: ("<B", 1), 1: ("<b", 1), 2: ("<H", 2), 3: ("<h", 2),
        4: ("<I", 4), 5: ("<i", 4), 6: ("<f", 4), 7: ("<?", 1),
        10: ("<Q", 8), 11: ("<q", 8), 12: ("<d", 8),
    }

    with blob_path.open("rb") as f:
        raw_prefix = f.read(max_raw_bytes)
        header_out.parent.mkdir(parents=True, exist_ok=True)
        header_out.write_bytes(raw_prefix)
        f.seek(0)
        magic = f.read(4)
        if magic != b"GGUF":
            raise ValueError(f"Not a GGUF binary ({magic!r}): {blob_path}")
        version, tensor_count, kv_count = struct.unpack("<IQQ", f.read(20))
        meta.update({"magic": "GGUF", "version": version, "tensor_count": tensor_count, "kv_count": kv_count})

        def _read_str() -> str:
            (slen,) = struct.unpack("<Q", f.read(8))
            if slen > 8_388_608:
                f.seek(slen, os.SEEK_CUR)
                return f"<omitted_string len={slen}>"
            return f.read(slen).decode("utf-8", errors="replace")

        def _skip_or_read_val(vtype: int, keep: bool) -> Any:
            if vtype == 8:
                return _read_str() if keep else (f.seek(struct.unpack("<Q", f.read(8))[0], os.SEEK_CUR) and None)
            if vtype in _SCALAR_FMT:
                fmt, sz = _SCALAR_FMT[vtype]
                raw = f.read(sz)
                return struct.unpack(fmt, raw)[0] if keep else None
            if vtype == 9:
                etype, count = struct.unpack("<IQ", f.read(12))
                if etype in _SCALAR_FMT:
                    fmt, sz = _SCALAR_FMT[etype]
                    if keep and count <= 64:
                        return [struct.unpack(fmt, f.read(sz))[0] for _ in range(count)]
                    f.seek(sz * count, os.SEEK_CUR)
                    return f"<array type={etype} count={count}>"
                if etype == 8:
                    vals = []
                    for i in range(count):
                        (slen,) = struct.unpack("<Q", f.read(8))
                        if keep and count <= 32 and slen <= 1024:
                            vals.append(f.read(slen).decode("utf-8", errors="replace"))
                        else:
                            f.seek(slen, os.SEEK_CUR)
                    return vals if (keep and count <= 32) else f"<string_array count={count}>"
                raise ValueError(f"Unsupported nested GGUF array element type: {etype}")
            raise ValueError(f"Unsupported GGUF value type: {vtype}")

        for _ in range(kv_count):
            key = _read_str()
            (vtype,) = struct.unpack("<I", f.read(4))
            keep = key.startswith("general.")
            val = _skip_or_read_val(vtype, keep)
            if keep:
                general_kv[key] = val

    meta["raw_header_prefix_file"] = header_out.name
    meta["raw_header_prefix_bytes"] = len(raw_prefix)
    meta["raw_header_prefix_sha256"] = hashlib.sha256(raw_prefix).hexdigest()
    meta["general_kv"] = general_kv
    return meta


def _collect_source_sha256_manifest(repo_root: Path) -> tuple[dict[str, str], str]:
    """Hash every executed Python/config/benchmark source file so tested bytes bind cryptographically to HEAD."""
    manifest: dict[str, str] = {}
    targets: list[Path] = []
    for sub in ("src", "tools", "tests"):
        base = repo_root / sub
        if base.exists():
            targets.extend(sorted(p for p in base.rglob("*.py") if "__pycache__" not in p.parts))
    for single in ("pyproject.toml", "data/benchmarks/v02_permissive_shootout.json"):
        p = repo_root / single
        if p.exists():
            targets.append(p)
    for p in sorted(set(targets)):
        rel = p.relative_to(repo_root).as_posix()
        manifest[rel] = sha256_file(p)
    digest_blob = "".join(f"{h}  {rel}\n" for rel, h in sorted(manifest.items())).encode("utf-8")
    return manifest, hashlib.sha256(digest_blob).hexdigest()


def _check_git_clean(repo_root: Path) -> dict[str, Any]:
    """Return exact git HEAD and porcelain status (fails closed if git cannot verify clean state)."""
    try:
        head_p = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo_root, capture_output=True, text=True, timeout=10.0)
        stat_p = subprocess.run(["git", "status", "--porcelain"], cwd=repo_root, capture_output=True, text=True, timeout=10.0)
        if head_p.returncode != 0 or stat_p.returncode != 0:
            return {
                "ok": False,
                "git_head": head_p.stdout.strip(),
                "git_status_porcelain": stat_p.stdout.splitlines(),
                "error": (head_p.stderr + stat_p.stderr).strip() or "git command failed",
            }
        dirty = [ln for ln in stat_p.stdout.splitlines() if ln.strip()]
        return {
            "ok": len(dirty) == 0,
            "git_head": head_p.stdout.strip(),
            "git_status_porcelain": dirty,
            "error": None if not dirty else f"Working tree not clean ({len(dirty)} dirty/untracked entries)",
        }
    except Exception as exc:
        return {"ok": False, "git_head": "", "git_status_porcelain": [], "error": f"{type(exc).__name__}: {exc}"}


def validate_preflight(
    *,
    expected_host: str,
    lock_path: Path,
    benchmark_path: Path,
    required_models: tuple[str, ...],
    env: Optional[dict[str, str]] = None,
    llama_server_bin: Optional[Path] = None,
    ollama_dir: Optional[Path] = None,
    check_nvidia_smi: bool = True,
    require_clean_git: bool = True,
    repo_root: Path = REPO_ROOT,
) -> dict[str, Any]:
    """Fail-closed preflight verification before touching any GPU or lockfile."""
    from answer_moe.config import get_cuda_backend_dir, get_llama_server_bin, get_ollama_models_dir
    from answer_moe.evaluator.shootout import load_v02_shootout_benchmark
    from answer_moe.model_rack.gpu_lease import VRAMSnapshot, check_vram_headroom, resolve_model_blob

    active_env = env if env is not None else dict(os.environ)
    errors: list[str] = []

    git_state = _check_git_clean(repo_root)
    if require_clean_git and not git_state["ok"]:
        errors.append(f"Git clean-tree requirement failed (M2): {git_state['error']}")

    actual_host = socket.gethostname()
    if expected_host and actual_host.lower() != expected_host.lower():
        errors.append(f"Host mismatch: expected {expected_host!r}, actual {actual_host!r}")

    if not lock_path.is_absolute():
        errors.append(f"Outer GPU lock path must be absolute, got {str(lock_path)!r}")
    elif lock_path.exists():
        errors.append(f"Foreign or stale outer GPU lock already exists (refusing to clobber): {lock_path}")

    leaked_env = {k: active_env.get(k) for k in FORBIDDEN_OPENAI_ENV_VARS if str(active_env.get(k, "")).strip()}
    if leaked_env:
        errors.append(f"Forbidden OpenAI/Squire transport env vars set: {sorted(leaked_env)}")

    bench_sha = ""
    if not benchmark_path.exists():
        errors.append(f"Benchmark file missing: {benchmark_path}")
    else:
        bench_sha = sha256_file(benchmark_path)
        if bench_sha != EXPECTED_BENCHMARK_SHA256:
            errors.append(f"Benchmark SHA-256 mismatch: expected {EXPECTED_BENCHMARK_SHA256}, got {bench_sha}")
        try:
            data = load_v02_shootout_benchmark(benchmark_path)
            if len({c["case_id"] for c in data["airlock_cases"]}) != 60:
                errors.append("Benchmark airlock_cases do not contain 60 unique IDs")
            if len({t["task_id"] for t in data["gbnf_tasks"]}) != 8:
                errors.append("Benchmark gbnf_tasks do not contain 8 unique IDs")
        except Exception as exc:
            errors.append(f"Benchmark validation failed: {exc}")

    srv_bin = llama_server_bin if llama_server_bin is not None else get_llama_server_bin()
    if not srv_bin.exists():
        errors.append(f"llama-server binary missing: {srv_bin}")

    ol_dir = ollama_dir if ollama_dir is not None else get_ollama_models_dir()
    cuda_dir = get_cuda_backend_dir()
    resolved_models: dict[str, dict[str, Any]] = {}
    max_blob_bytes = 0
    for m in required_models:
        mf_path = _resolve_ollama_manifest(m, ol_dir)
        if not mf_path.exists():
            errors.append(f"Required model manifest missing for {m!r}: {mf_path}")
            continue
        try:
            blob = resolve_model_blob(m, ollama_dir=ol_dir)
            size = blob.stat().st_size
            max_blob_bytes = max(max_blob_bytes, size)
            resolved_models[m] = {"manifest_path": str(mf_path), "blob_path": str(blob), "size_bytes": size}
        except Exception as exc:
            errors.append(f"Failed to resolve blob for {m!r}: {exc}")

    smi_pre = None
    if check_nvidia_smi:
        smi_pre = run_nvidia_smi_snapshot()
        if smi_pre["returncode"] != 0 or not smi_pre["parsed"]:
            errors.append(f"nvidia-smi failed (rc={smi_pre['returncode']}): {smi_pre['stderr']}")
        elif max_blob_bytes > 0:
            try:
                p = smi_pre["parsed"]
                check_vram_headroom(max_blob_bytes, snapshot=VRAMSnapshot(used_mb=p["used_mb"], total_mb=p["total_mb"]))
            except Exception as exc:
                errors.append(f"VRAM headroom preflight failed: {exc}")

    return {
        "ok": len(errors) == 0,
        "errors": errors,
        "host": actual_host,
        "expected_host": expected_host,
        "git_head": git_state["git_head"],
        "git_clean": git_state["ok"],
        "git_status_porcelain": git_state["git_status_porcelain"],
        "lock_path": str(lock_path),
        "benchmark_path": str(benchmark_path),
        "benchmark_sha256": bench_sha,
        "llama_server_bin": str(srv_bin),
        "cuda_dir": str(cuda_dir),
        "ollama_dir": str(ol_dir),
        "openai_env_cleared": not leaked_env,
        "resolved_models": resolved_models,
        "nvidia_smi_pre": smi_pre,
    }


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _pin_runtime_and_models(preflight: dict[str, Any], output_dir: Path, *, hash_full_blobs: bool = True) -> dict[str, Any]:
    import answer_moe
    from answer_moe.airlock import claimify_verify
    from answer_moe.evaluator import nad_eval, shootout
    from answer_moe.model_rack import client, entailment, gpu_lease

    ev_dir = output_dir / "evidence"
    mf_dir = ev_dir / "manifests"
    lic_dir = ev_dir / "licenses"
    hdr_dir = ev_dir / "gguf_headers"
    for d in (mf_dir, lic_dir, hdr_dir):
        d.mkdir(parents=True, exist_ok=True)

    git_state = _check_git_clean(REPO_ROOT)
    source_manifest, source_tree_sha256 = _collect_source_sha256_manifest(REPO_ROOT)

    srv_bin = Path(preflight["llama_server_bin"])
    cuda_dir = Path(preflight["cuda_dir"])
    cuda_dlls = []
    if cuda_dir.exists():
        for dll in sorted(cuda_dir.glob("*.dll")):
            cuda_dlls.append({"name": dll.name, "size_bytes": dll.stat().st_size, "sha256": sha256_file(dll)})

    ollama_dir = Path(preflight["ollama_dir"])
    model_pins: dict[str, Any] = {}
    extraction_log: list[dict[str, Any]] = []

    for model, info in preflight["resolved_models"].items():
        slug = _safe_slug(model)
        mf_src = Path(info["manifest_path"])
        mf_dst = mf_dir / f"{slug}.json"
        shutil.copy2(mf_src, mf_dst)
        mf_data = json.loads(mf_src.read_text(encoding="utf-8"))

        manifest_model_digest = None
        license_pin = None
        for layer in mf_data.get("layers", []):
            mtype = layer.get("mediaType", "")
            dig = str(layer.get("digest", ""))
            if mtype == "application/vnd.ollama.image.model":
                manifest_model_digest = dig
            elif mtype == "application/vnd.ollama.image.license":
                lic_blob = ollama_dir / "blobs" / dig.replace(":", "-")
                if lic_blob.exists():
                    lic_dst = lic_dir / f"{slug}.license.txt"
                    shutil.copy2(lic_blob, lic_dst)
                    license_pin = {
                        "layer_digest": dig,
                        "copied_file": f"evidence/licenses/{lic_dst.name}",
                        "size_bytes": lic_dst.stat().st_size,
                        "sha256": sha256_file(lic_dst),
                    }

        blob_path = Path(info["blob_path"])
        hdr_meta = parse_and_export_gguf_header(blob_path, hdr_dir / f"{slug}.gguf_hdr.bin")
        full_blob_sha = sha256_file(blob_path) if hash_full_blobs else None
        digest_matches_blob = (
            full_blob_sha is not None
            and manifest_model_digest is not None
            and manifest_model_digest == f"sha256:{full_blob_sha}"
        )
        pin_entry = {
            "model": model,
            "manifest_copied": f"evidence/manifests/{mf_dst.name}",
            "manifest_sha256": sha256_file(mf_dst),
            "manifest_model_digest": manifest_model_digest,
            "resolved_blob_path": str(blob_path),
            "blob_size_bytes": blob_path.stat().st_size,
            "blob_full_sha256": full_blob_sha,
            "blob_matches_manifest_digest": digest_matches_blob,
            "license_layer": license_pin,
            "gguf_header": hdr_meta,
        }
        model_pins[model] = pin_entry
        extraction_log.append({
            "model": model,
            "extracted_utc": datetime.now(timezone.utc).isoformat(),
            "blob_path": str(blob_path),
            "raw_header_file": f"evidence/gguf_headers/{hdr_meta['raw_header_prefix_file']}",
            "raw_header_sha256": hdr_meta["raw_header_prefix_sha256"],
            "general_license": hdr_meta["general_kv"].get("general.license"),
            "general_name": hdr_meta["general_kv"].get("general.name"),
            "general_architecture": hdr_meta["general_kv"].get("general.architecture"),
        })

    (hdr_dir / "extraction_log.json").write_text(json.dumps(extraction_log, indent=2) + "\n", encoding="utf-8")

    pins = {
        "schema": "answer_moe_v02_runtime_pins_v1",
        "captured_utc": datetime.now(timezone.utc).isoformat(),
        "host": socket.gethostname(),
        "argv": list(sys.argv),
        "python_executable": sys.executable,
        "python_version": sys.version,
        "git_head": git_state["git_head"],
        "git_clean": git_state["ok"],
        "git_status_porcelain": git_state["git_status_porcelain"],
        "executed_source_file_count": len(source_manifest),
        "executed_source_tree_sha256": source_tree_sha256,
        "executed_source_sha256": source_manifest,
        "openai_env_vars": {k: os.environ.get(k) for k in FORBIDDEN_OPENAI_ENV_VARS},
        "module_origins": {
            "answer_moe": str(Path(answer_moe.__file__).resolve()),
            "gpu_lease": str(Path(gpu_lease.__file__).resolve()),
            "client": str(Path(client.__file__).resolve()),
            "entailment": str(Path(entailment.__file__).resolve()),
            "claimify_verify": str(Path(claimify_verify.__file__).resolve()),
            "shootout": str(Path(shootout.__file__).resolve()),
            "nad_eval": str(Path(nad_eval.__file__).resolve()),
        },
        "benchmark_sha256": preflight["benchmark_sha256"],
        "llama_server_bin": {
            "path": str(srv_bin),
            "size_bytes": srv_bin.stat().st_size,
            "sha256": sha256_file(srv_bin),
        },
        "cuda_v12_dlls": cuda_dlls,
        "models": model_pins,
    }
    (output_dir / "RUNTIME_PINS.json").write_text(json.dumps(pins, indent=2) + "\n", encoding="utf-8")
    return pins


def _write_sha256sums(output_dir: Path) -> Path:
    lines = []
    for p in sorted(output_dir.rglob("*")):
        if p.is_file() and p.name != "SHA256SUMS.txt":
            rel = p.relative_to(output_dir).as_posix()
            lines.append(f"{sha256_file(p)}  {rel}")
    out = output_dir / "SHA256SUMS.txt"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    return out


def execute_v02_shootout(
    *,
    lock_path: Path,
    output_dir: Path,
    expected_host: str = "ROACH",
    run_tag: str = "PROG06-03-V02-FINAL",
    benchmark_path: Path = REPO_ROOT / "data" / "benchmarks" / "v02_permissive_shootout.json",
    json_models: tuple[str, ...] = DEFAULT_JSON_MODELS,
    entailment_models: tuple[str, ...] = DEFAULT_ENTAILMENT_MODELS,
    nad_baseline_model: str = DEFAULT_NAD_BASELINE_MODEL,
) -> dict[str, Any]:
    required_models = tuple(dict.fromkeys((*json_models, *entailment_models, nad_baseline_model)))
    preflight = validate_preflight(
        expected_host=expected_host,
        lock_path=lock_path,
        benchmark_path=benchmark_path,
        required_models=required_models,
        check_nvidia_smi=True,
    )
    if not preflight["ok"]:
        raise RuntimeError("Preflight failed closed:\n- " + "\n- ".join(preflight["errors"]))

    output_dir.mkdir(parents=True, exist_ok=True)
    pins = _pin_runtime_and_models(preflight, output_dir, hash_full_blobs=True)

    # Acquire outer NVMe cuda0.lock atomically (O_CREAT | O_EXCL -> NEVER clobbers foreign lock!)
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    lock_meta = {
        "owner": "Roach Lead (Antigravity, ROACH)",
        "run_tag": run_tag,
        "host": socket.gethostname(),
        "pid": os.getpid(),
        "acquired_utc": datetime.now(timezone.utc).isoformat(),
        "deadline_utc": (datetime.now(timezone.utc) + timedelta(minutes=30)).isoformat(),
    }
    lock_fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    try:
        os.write(lock_fd, (json.dumps(lock_meta, indent=2) + "\n").encode("utf-8"))
    finally:
        os.close(lock_fd)

    inner_lock = output_dir / "answer_moe_inner_vram.lock"
    prev_inner_env = os.environ.get("ANSWER_MOE_GPU_LOCK_PATH")
    os.environ["ANSWER_MOE_GPU_LOCK_PATH"] = str(inner_lock)

    # Start continuous independent VRAM sampler thread
    vram_log_path = output_dir / "vram_samples.jsonl"
    stop_vram = threading.Event()
    vram_samples: list[dict[str, Any]] = []

    def _sample_vram_loop() -> None:
        while not stop_vram.is_set():
            snap = run_nvidia_smi_snapshot()
            if snap["parsed"]:
                vram_samples.append({
                    "utc": datetime.now(timezone.utc).isoformat(),
                    "used_mb": snap["parsed"]["used_mb"],
                    "total_mb": snap["parsed"]["total_mb"],
                    "util_pct": snap["parsed"]["util_pct"],
                })
            stop_vram.wait(0.35)

    sampler_thread = threading.Thread(target=_sample_vram_loop, daemon=True)
    sampler_thread.start()

    t_start = time.perf_counter()
    all_lease_history: list[dict[str, Any]] = []
    try:
        from answer_moe.airlock.pipeline import SingleWriterAirlock
        from answer_moe.evaluator.nad_eval import (
            DEFAULT_NAD_BENCHMARK,
            _packet_to_eval_text,
            evaluate_paired_nad,
            run_bare_local_llm_baseline,
        )
        from answer_moe.evaluator.shootout import _to_candidate, load_v02_shootout_benchmark, run_gpu_permissive_shootout
        from answer_moe.federation import FederatedRetriever, seed_from_starter_json
        from answer_moe.model_rack import LocalModelRack
        from answer_moe.router.skeleton import WalkingSkeletonEngine

        bench = load_v02_shootout_benchmark(benchmark_path)
        rack = LocalModelRack()
        if rack.openai_backend is not None:
            raise RuntimeError("Direct local execution invariant violated: openai_backend is unexpectedly active!")

        # ── STAGE A: Full 60-Case End-to-End SingleWriterAirlock Exam (Apache-2.0 Granite Guardian) ──
        airlock_work = output_dir / "work_airlock_60"
        airlock_db = output_dir / "evidence" / "airlock_60_living.db"
        if airlock_db.exists():
            airlock_db.unlink()
        seed_from_starter_json(db_path=airlock_db)
        airlock = SingleWriterAirlock(
            db_path=airlock_db,
            cas_dir=airlock_work / "cas",
            quarantine_dir=airlock_work / "quarantine",
            wiki_dir=airlock_work / "wiki",
            rack=rack,
        )
        pass1_raw = [c for c in bench["airlock_cases"] if c["category"] != "bitemporal_multihop"]
        pass2_raw = sorted(
            (c for c in bench["airlock_cases"] if c["category"] == "bitemporal_multihop"),
            key=lambda x: (x["valid_at"], x["case_id"]),
        )
        rep1 = airlock.process_candidates(
            [_to_candidate(c) for c in pass1_raw],
            rebuild_wiki=False,
            entailment_model=PRIMARY_APACHE_ENTAILMENT,
        )
        rep2 = airlock.process_candidates(
            [_to_candidate(c) for c in pass2_raw],
            rebuild_wiki=True,
            entailment_model=PRIMARY_APACHE_ENTAILMENT,
        )
        verdict_map = {v.item_id: v for v in (*rep1.verdicts, *rep2.verdicts)}
        airlock_rows: list[dict[str, Any]] = []
        by_cat: dict[str, dict[str, int]] = {}
        for raw in bench["airlock_cases"]:
            v = verdict_map[raw["case_id"]]
            ok = v.decision == raw["expected_decision"]
            cat = raw["category"]
            by_cat.setdefault(cat, {"passed": 0, "total": 0})
            by_cat[cat]["total"] += 1
            by_cat[cat]["passed"] += int(ok)
            airlock_rows.append({
                "case_id": raw["case_id"],
                "category": cat,
                "expected_decision": raw["expected_decision"],
                "actual_decision": v.decision,
                "entailment_verdict": v.entailment_verdict,
                "passed": ok,
                "verifier_name": v.verifier_name,
                "raw_verifier_output": v.raw_verifier_output,
                "math_verified": v.math_verified,
                "math_checks": list(v.math_checks),
                "reason": v.reason,
            })
        _write_jsonl(output_dir / "per_case_airlock_60.jsonl", airlock_rows)
        airlock_60_passed = sum(1 for r in airlock_rows if r["passed"])

        # ── STAGE B & C: 8-Task GBNF (3 Apache-2.0 Models) + Paired 30-Case Entailment Shootout ──
        shootout_res = run_gpu_permissive_shootout(
            json_models=json_models,
            entailment_models=entailment_models,
            benchmark_path=benchmark_path,
            reasoning_off=True,
            rack=rack,
        )
        _write_jsonl(output_dir / "per_case_gbnf.jsonl", shootout_res["gbnf_cases"])
        _write_jsonl(output_dir / "per_case_entailment.jsonl", shootout_res["entailment_cases"])

        # ── STAGE D: 5-Task Live Paired NAD (Apache-2.0 Bare LLM vs MoE on Isolated Public Fixtures) ──
        nad_db = output_dir / "evidence" / "nad_isolated_living.db"
        if nad_db.exists():
            nad_db.unlink()
        seed_from_starter_json(db_path=nad_db)
        pub_fix = REPO_ROOT / "data" / "public_fixtures"
        isolated_retriever = FederatedRetriever(
            the_library_db=pub_fix / "library_fixture.db",
            rsi_db=pub_fix / "rsi_fixture.db",
            fort_knox_dir=pub_fix / "fort_knox_fixture",
            zim_path=output_dir / "nonexistent.zim",
            living_db=nad_db,
        )
        isolated_engine = WalkingSkeletonEngine(retriever=isolated_retriever, live_external=False)
        captured_packets: dict[str, Any] = {}

        class _RecordingEngine:
            """Non-mocking pass-through wrapper capturing exact live AnswerPackets during evaluate_paired_nad (M3)."""

            def ask(self, spec: Any, *, use_ppr: bool = False) -> Any:
                pkt = isolated_engine.ask(spec, use_ppr=use_ppr)
                captured_packets[spec.question] = pkt
                return pkt

        bare_outputs = run_bare_local_llm_baseline(
            [t.question for t in DEFAULT_NAD_BENCHMARK],
            model=nad_baseline_model,
            rack=rack,
        )
        bare_by_q = {t.question: txt for t, txt in zip(DEFAULT_NAD_BENCHMARK, bare_outputs)}
        nad_report = evaluate_paired_nad(
            tasks=DEFAULT_NAD_BENCHMARK,
            engine=_RecordingEngine(),  # type: ignore[arg-type]
            baseline_fn=lambda q: bare_by_q[q],
            log_dir=output_dir / "evidence" / "nad_logs",
        )
        nad_report.baseline_kind = f"bare_local_llm:{nad_baseline_model}"
        nad_rows = []
        for item, res, bare_txt in zip(DEFAULT_NAD_BENCHMARK, nad_report.results, bare_outputs):
            pkt = captured_packets[item.question]
            nad_rows.append({
                **asdict(res),
                "bare_model": nad_baseline_model,
                "bare_raw_response": bare_txt,
                "rubric_required_patterns": list(item.required_patterns),
                "rubric_forbidden_patterns": list(item.forbidden_patterns),
                "rubric_require_caveat": item.require_caveat,
                "rubric_require_primary_anchor": item.require_primary_anchor,
                "moe_has_primary_anchor": len(pkt.provenance_anchors) > 0,
                "moe_has_caveat_or_stop_rule": bool(pkt.skeptic_caveats or pkt.recommended_next_experiment),
                "moe_eval_text": _packet_to_eval_text(pkt),
                "moe_answer_packet": pkt.model_dump(mode="json"),
                "corpus_label": "synthetic_public_fixtures_isolated_db",
            })
        _write_jsonl(output_dir / "per_case_nad.jsonl", nad_rows)

        all_lease_history = list(rack.lease.lease_history)
    finally:
        stop_vram.set()
        sampler_thread.join(timeout=2.0)
        _write_jsonl(vram_log_path, vram_samples)

        if prev_inner_env is None:
            os.environ.pop("ANSWER_MOE_GPU_LOCK_PATH", None)
        else:
            os.environ["ANSWER_MOE_GPU_LOCK_PATH"] = prev_inner_env
        if inner_lock.exists():
            try:
                inner_lock.unlink()
            except OSError:
                pass
        # Only remove outer lock if it still belongs to our PID
        lock_removed = False
        if lock_path.exists():
            try:
                owner_data = json.loads(lock_path.read_text(encoding="utf-8"))
                if owner_data.get("pid") == os.getpid():
                    lock_path.unlink()
                    lock_removed = True
            except Exception:
                pass

    # Independent post-teardown process & VRAM verification
    time.sleep(0.3)
    spawned_pids = {int(h["pid"]) for h in all_lease_history if "pid" in h and int(h["pid"]) > 0}
    pid_proof = verify_pids_dead(spawned_pids)
    smi_post = run_nvidia_smi_snapshot()
    pre_used = preflight["nvidia_smi_pre"]["parsed"]["used_mb"]
    post_used = smi_post["parsed"]["used_mb"] if smi_post["parsed"] else -1
    vram_released = smi_post["returncode"] == 0 and post_used >= 0 and (post_used <= pre_used + 250)
    continuous_peak_mb = max(
        [pre_used, *(s["used_mb"] for s in vram_samples), *(int(h.get("vram_peak_sampled_mb", 0)) for h in all_lease_history)]
    )

    cleanup_proof = {
        "schema": "answer_moe_cleanup_proof_v1",
        "verified_utc": datetime.now(timezone.utc).isoformat(),
        "outer_lock_path": str(lock_path),
        "outer_lock_removed": lock_removed,
        "outer_lock_absent_after": not lock_path.exists(),
        "inner_lock_path": str(inner_lock),
        "inner_lock_absent_after": not inner_lock.exists(),
        "spawned_llama_server_pids": sorted(spawned_pids),
        "pid_liveness_proof": pid_proof,
        "nvidia_smi_pre": preflight["nvidia_smi_pre"],
        "nvidia_smi_post": smi_post,
        "vram_continuous_sample_count": len(vram_samples),
        "vram_continuous_peak_mb": continuous_peak_mb,
        "vram_released_to_baseline": vram_released,
        "all_clean": bool(lock_removed and not lock_path.exists() and pid_proof["cleanup_verified"] and vram_released),
    }
    (output_dir / "CLEANUP_PROOF.json").write_text(json.dumps(cleanup_proof, indent=2) + "\n", encoding="utf-8")

    # Link every lease blob path back to its pinned full SHA-256
    blob_sha_by_path = {v["resolved_blob_path"]: v["blob_full_sha256"] for v in pins["models"].values()}
    for h in all_lease_history:
        h["blob_full_sha256"] = blob_sha_by_path.get(str(h.get("blob_path", "")))

    result = {
        "schema": "answer_moe_v02_shootout_result_v1",
        "run_tag": run_tag,
        "tested_clean_commit": pins["git_head"],
        "tested_git_clean": pins["git_clean"],
        "executed_source_tree_sha256": pins["executed_source_tree_sha256"],
        "generated_date": date.today().isoformat(),
        "finished_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_s": round(time.perf_counter() - t_start, 2),
        "benchmark_id": shootout_res["benchmark_id"],
        "benchmark_sha256": shootout_res["benchmark_sha256"],
        "is_historical_v01_six_case_reproduction": False,
        "corpus_disclosures": {
            "airlock_60": "Frozen controlled engineering fixture benchmark (60 cases); statements are fixture inputs, not newly fact-checked world truth.",
            "paired_nad_5": "Isolated synthetic public starter fixtures (data/public_fixtures/ + fresh starter_knowledge_inventory.json); zero private silos accessed.",
            "direct_local_only": True,
            "squire_or_openai_used": False,
        },
        "airlock_60_end_to_end": {
            "entailment_model": PRIMARY_APACHE_ENTAILMENT,
            "passed": airlock_60_passed,
            "total": len(airlock_rows),
            "by_category": by_cat,
            "pass1_admitted": len(rep1.admitted),
            "pass1_abstained": len(rep1.abstained),
            "pass1_quarantined": len(rep1.quarantined),
            "pass2_multihop_admitted": len(rep2.admitted),
            "pass2_multihop_superseded": len(rep2.superseded),
            "sqlite_db_copied": "evidence/airlock_60_living.db",
        },
        "gbnf_scores": shootout_res["gbnf_scores"],
        "entailment_scores": shootout_res["entailment_scores"],
        "paired_nad": {
            "baseline_kind": nad_report.baseline_kind,
            "total_tasks": nad_report.total_tasks,
            "positive_lift_count": nad_report.positive_lift_count,
            "mean_bare_score": nad_report.mean_bare_score,
            "mean_moe_score": nad_report.mean_moe_score,
            "mean_nad_delta": nad_report.mean_nad_delta,
            "moe_forbidden_hits": sum(len(r.moe_forbidden_hits) for r in nad_report.results),
            "passed": bool(
                nad_report.passed
                and nad_report.mean_nad_delta >= 0.25
                and nad_report.positive_lift_count >= 4
                and all(not r.moe_forbidden_hits for r in nad_report.results)
            ),
        },
        "vram_continuous_peak_mb": continuous_peak_mb,
        "vram_cap_mb": 11600,
        "lease_count": len(all_lease_history),
        "lease_history": all_lease_history,
        "cleanup_all_clean": cleanup_proof["all_clean"],
    }
    (output_dir / "RESULT.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    _write_sha256sums(output_dir)
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fail-closed v0.2.0 Apache-2.0 GPU shootout & evidence runner.")
    parser.add_argument("--lock", type=Path, required=True, help="Absolute path to outer NVMe cuda0.lock.")
    parser.add_argument("--output", type=Path, required=True, help="Output receipt directory (outside git repo).")
    parser.add_argument("--expected-host", default="ROACH", help="Expected machine hostname.")
    parser.add_argument("--run-tag", default="PROG06-03-V02-FINAL", help="Run identifier tag.")
    parser.add_argument("--benchmark", type=Path, default=REPO_ROOT / "data" / "benchmarks" / "v02_permissive_shootout.json")
    parser.add_argument("--allow-dirty-git", action="store_true", help="Disable M2 clean-git requirement (for dry-run debugging only).")
    parser.add_argument("--execute", action="store_true", help="Actually execute the GPU shootout (without this flag, preflight only).")
    args = parser.parse_args(argv)

    if not args.execute:
        required = tuple(dict.fromkeys((*DEFAULT_JSON_MODELS, *DEFAULT_ENTAILMENT_MODELS, DEFAULT_NAD_BASELINE_MODEL)))
        pf = validate_preflight(
            expected_host=args.expected_host,
            lock_path=args.lock,
            benchmark_path=args.benchmark,
            required_models=required,
            check_nvidia_smi=True,
            require_clean_git=not args.allow_dirty_git,
        )
        print(json.dumps(pf, indent=2))
        return 0 if pf["ok"] else 2

    if args.allow_dirty_git:
        raise SystemExit("Refusing --execute with --allow-dirty-git (M2 requires clean committed HEAD).")

    res = execute_v02_shootout(
        lock_path=args.lock,
        output_dir=args.output,
        expected_host=args.expected_host,
        run_tag=args.run_tag,
        benchmark_path=args.benchmark,
    )
    print(json.dumps({
        "run_tag": res["run_tag"],
        "elapsed_s": res["elapsed_s"],
        "airlock_60": f"{res['airlock_60_end_to_end']['passed']}/{res['airlock_60_end_to_end']['total']}",
        "gbnf_scores": res["gbnf_scores"],
        "entailment_scores": res["entailment_scores"],
        "paired_nad": res["paired_nad"],
        "vram_continuous_peak_mb": res["vram_continuous_peak_mb"],
        "cleanup_all_clean": res["cleanup_all_clean"],
    }, indent=2))
    return 0 if res["cleanup_all_clean"] else 3


if __name__ == "__main__":
    raise SystemExit(main())
