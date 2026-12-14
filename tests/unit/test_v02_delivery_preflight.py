"""CPU-only fail-closed preflight tests for tools/run_v02_shootout.py (0 GPU calls)."""

from __future__ import annotations

import socket
import sys
from pathlib import Path

from answer_moe.config import REPO_ROOT

sys.path.insert(0, str(REPO_ROOT / "tools"))
from run_v02_shootout import EXPECTED_BENCHMARK_SHA256, validate_preflight  # noqa: E402


def test_preflight_rejects_wrong_host_relative_lock_and_squire_env(tmp_path: Path) -> None:
    """Preflight fails closed on wrong host, relative lock path, and OpenAI/Squire env leakage."""
    res = validate_preflight(
        expected_host="NONEXISTENT_HOST_XYZ",
        lock_path=Path("relative/cuda0.lock"),
        benchmark_path=REPO_ROOT / "data" / "benchmarks" / "v02_permissive_shootout.json",
        required_models=(),
        env={"ANSWER_MOE_OPENAI_BASE_URL": "http://127.0.0.1:1234/v1"},
        llama_server_bin=tmp_path / "missing-llama-server.exe",
        ollama_dir=tmp_path / "empty_ollama",
        check_nvidia_smi=False,
        require_clean_git=False,
    )
    assert res["ok"] is False
    joined = "\n".join(res["errors"])
    assert "Host mismatch" in joined
    assert "must be absolute" in joined
    assert "Forbidden OpenAI/Squire" in joined
    assert "llama-server binary missing" in joined
    assert res["openai_env_cleared"] is False


def test_preflight_refuses_to_clobber_existing_foreign_lock(tmp_path: Path) -> None:
    """An existing outer cuda0.lock MUST block execution and remain intact on disk."""
    foreign_lock = tmp_path / "cuda0.lock"
    foreign_lock.write_text('{"owner": "foreign_job", "pid": 99999}', encoding="utf-8")
    fake_bin = tmp_path / "llama-server.exe"
    fake_bin.write_bytes(b"stub")

    res = validate_preflight(
        expected_host=socket.gethostname(),
        lock_path=foreign_lock,
        benchmark_path=REPO_ROOT / "data" / "benchmarks" / "v02_permissive_shootout.json",
        required_models=(),
        env={},
        llama_server_bin=fake_bin,
        ollama_dir=tmp_path / "ollama",
        check_nvidia_smi=False,
        require_clean_git=False,
    )
    assert res["ok"] is False
    assert any("refusing to clobber" in e for e in res["errors"])
    assert foreign_lock.exists()
    assert "foreign_job" in foreign_lock.read_text(encoding="utf-8")


def test_preflight_rejects_tampered_benchmark_and_missing_models(tmp_path: Path) -> None:
    """Tampered benchmark bytes and missing model manifests fail closed before touching GPU."""
    bad_bench = tmp_path / "tampered.json"
    bad_bench.write_text('{"benchmark_id": "tampered"}', encoding="utf-8")
    fake_bin = tmp_path / "llama-server.exe"
    fake_bin.write_bytes(b"stub")

    res = validate_preflight(
        expected_host=socket.gethostname(),
        lock_path=tmp_path / "cuda0.lock",
        benchmark_path=bad_bench,
        required_models=("qwen2.5-coder:7b",),
        env={},
        llama_server_bin=fake_bin,
        ollama_dir=tmp_path / "empty_ollama",
        check_nvidia_smi=False,
        require_clean_git=False,
    )
    assert res["ok"] is False
    joined = "\n".join(res["errors"])
    assert "Benchmark SHA-256 mismatch" in joined
    assert "Required model manifest missing" in joined


def test_preflight_passes_clean_cpu_contract(tmp_path: Path) -> None:
    """Valid host, absent absolute lock, clean env, frozen benchmark SHA, and binary pass preflight."""
    fake_bin = tmp_path / "llama-server.exe"
    fake_bin.write_bytes(b"stub")
    res = validate_preflight(
        expected_host=socket.gethostname(),
        lock_path=tmp_path / "cuda0.lock",
        benchmark_path=REPO_ROOT / "data" / "benchmarks" / "v02_permissive_shootout.json",
        required_models=(),
        env={},
        llama_server_bin=fake_bin,
        ollama_dir=tmp_path / "ollama",
        check_nvidia_smi=False,
        require_clean_git=False,
    )
    assert res["ok"] is True, f"Unexpected preflight errors: {res['errors']}"
    assert res["benchmark_sha256"] == EXPECTED_BENCHMARK_SHA256
    assert res["openai_env_cleared"] is True


def test_preflight_rejects_dirty_git_tree_when_clean_git_required(tmp_path: Path) -> None:
    """M2: Preflight fails closed when require_clean_git=True on a dirty scratch git repo."""
    import subprocess

    scratch_repo = tmp_path / "dirty_repo"
    scratch_repo.mkdir()
    subprocess.run(["git", "init"], cwd=scratch_repo, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    subprocess.run(["git", "config", "user.email", "test@local.invalid"], cwd=scratch_repo, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=scratch_repo, check=True)
    (scratch_repo / "a.txt").write_text("v1\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=scratch_repo, check=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=scratch_repo, check=True, stdout=subprocess.DEVNULL)
    # Introduce untracked/dirty change
    (scratch_repo / "a.txt").write_text("v2 dirty\n", encoding="utf-8")

    fake_bin = tmp_path / "llama-server.exe"
    fake_bin.write_bytes(b"stub")
    dirty_res = validate_preflight(
        expected_host=socket.gethostname(),
        lock_path=tmp_path / "cuda0.lock",
        benchmark_path=REPO_ROOT / "data" / "benchmarks" / "v02_permissive_shootout.json",
        required_models=(),
        env={},
        llama_server_bin=fake_bin,
        ollama_dir=tmp_path / "ollama",
        check_nvidia_smi=False,
        require_clean_git=True,
        repo_root=scratch_repo,
    )
    assert dirty_res["ok"] is False
    assert dirty_res["git_clean"] is False
    assert any("Git clean-tree requirement failed" in e for e in dirty_res["errors"])

    # Commit the change -> clean repo passes
    subprocess.run(["git", "add", "."], cwd=scratch_repo, check=True)
    subprocess.run(["git", "commit", "-m", "clean"], cwd=scratch_repo, check=True, stdout=subprocess.DEVNULL)
    clean_res = validate_preflight(
        expected_host=socket.gethostname(),
        lock_path=tmp_path / "cuda0.lock",
        benchmark_path=REPO_ROOT / "data" / "benchmarks" / "v02_permissive_shootout.json",
        required_models=(),
        env={},
        llama_server_bin=fake_bin,
        ollama_dir=tmp_path / "ollama",
        check_nvidia_smi=False,
        require_clean_git=True,
        repo_root=scratch_repo,
    )
    assert clean_res["ok"] is True
    assert clean_res["git_clean"] is True
    assert clean_res["git_status_porcelain"] == []
