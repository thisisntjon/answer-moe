"""Environment-driven path configuration with zero hardcoded machine-specific paths."""

from __future__ import annotations

import os
import shutil
from pathlib import Path

# Repo root when running from editable checkout (src/answer_moe/config.py -> repo root)
REPO_ROOT = Path(__file__).resolve().parents[2]


def _env_path(var_name: str, default: Path) -> Path:
    val = os.environ.get(var_name, "").strip()
    return Path(val).expanduser() if val else default


def get_data_dir() -> Path:
    return _env_path("ANSWER_MOE_DATA_DIR", REPO_ROOT / "data")


def get_public_fixtures_dir() -> Path:
    return _env_path("ANSWER_MOE_PUBLIC_FIXTURES_DIR", get_data_dir() / "public_fixtures")


def get_living_db() -> Path:
    return _env_path("ANSWER_MOE_LIVING_DB", get_data_dir() / "living_inventory.db")


def get_starter_json() -> Path:
    return _env_path("ANSWER_MOE_STARTER_JSON", get_data_dir() / "starter_knowledge_inventory.json")


def get_cas_dir() -> Path:
    return _env_path("ANSWER_MOE_CAS_DIR", get_data_dir() / "cas")


def get_quarantine_dir() -> Path:
    return _env_path("ANSWER_MOE_QUARANTINE_DIR", get_data_dir() / "quarantine")


def get_wiki_dir() -> Path:
    return _env_path("ANSWER_MOE_WIKI_DIR", get_data_dir() / "wiki")


def get_eval_logs_dir() -> Path:
    return _env_path("ANSWER_MOE_EVAL_LOGS_DIR", get_data_dir() / "eval_logs")


def get_sleep_reports_dir() -> Path:
    return _env_path("ANSWER_MOE_SLEEP_REPORTS_DIR", get_data_dir() / "sleep_reports")


def get_thelibrary_db() -> Path:
    return _env_path("ANSWER_MOE_THELIBRARY_DB", get_public_fixtures_dir() / "library_fixture.db")


def get_rsi_db() -> Path:
    return _env_path("ANSWER_MOE_RSI_DB", get_public_fixtures_dir() / "rsi_fixture.db")


def get_quarantined_stale_rsi_db() -> Path:
    return _env_path("ANSWER_MOE_QUARANTINED_RSI_DB", get_public_fixtures_dir() / "quarantined_stale_rsi.db")


def get_fort_knox_dir() -> Path:
    return _env_path("ANSWER_MOE_FORT_KNOX_DIR", get_public_fixtures_dir() / "fort_knox_fixture")


def get_zim_path() -> Path:
    return _env_path("ANSWER_MOE_ZIM_PATH", get_public_fixtures_dir() / "optional_wikipedia.zim")


def get_ollama_lib_dir() -> Path:
    env_val = os.environ.get("ANSWER_MOE_OLLAMA_LIB", "").strip()
    if env_val:
        return Path(env_val).expanduser()
    local_app = os.environ.get("LOCALAPPDATA", "").strip()
    if local_app:
        win_default = Path(local_app) / "Programs" / "Ollama" / "lib" / "ollama"
        if win_default.exists():
            return win_default
    which_srv = shutil.which("llama-server")
    if which_srv:
        return Path(which_srv).resolve().parent
    return Path.home() / ".local" / "lib" / "ollama"


def get_llama_server_bin() -> Path:
    env_val = os.environ.get("ANSWER_MOE_LLAMA_SERVER", "").strip()
    if env_val:
        return Path(env_val).expanduser()
    lib_dir = get_ollama_lib_dir()
    exe_name = "llama-server.exe" if os.name == "nt" else "llama-server"
    candidate = lib_dir / exe_name
    if candidate.exists():
        return candidate
    which_srv = shutil.which("llama-server")
    return Path(which_srv) if which_srv else candidate


def get_cuda_backend_dir() -> Path:
    return _env_path("ANSWER_MOE_CUDA_DIR", get_ollama_lib_dir() / "cuda_v12")


def get_ollama_models_dir() -> Path:
    env_val = os.environ.get("ANSWER_MOE_OLLAMA_MODELS_DIR") or os.environ.get("OLLAMA_MODELS") or ""
    if env_val.strip():
        return Path(env_val.strip()).expanduser()
    return Path.home() / ".ollama" / "models"


def get_lmstudio_dir() -> Path:
    return _env_path("ANSWER_MOE_LMSTUDIO_DIR", Path.home() / ".lmstudio" / "models")


def get_nvme_hot_cache_dir() -> Path:
    return _env_path("ANSWER_MOE_HOT_CACHE_DIR", Path.home() / ".cache" / "answer_moe_models")
