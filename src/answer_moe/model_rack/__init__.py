"""Public local GPU VRAM lease and specialist model rack exports (M3)."""

from answer_moe.model_rack.client import TASK_MODEL_MAP, LocalModelRack
from answer_moe.model_rack.gpu_lease import (
    DEFAULT_CUDA_DIR,
    DEFAULT_LLAMA_SERVER,
    DEFAULT_LMSTUDIO_DIR,
    DEFAULT_NVME_HOT_CACHE,
    DEFAULT_OLLAMA_MODELS_DIR,
    MAX_SAFE_VRAM_MB,
    GPUVRAMLease,
    LeasedServer,
    VRAMSnapshot,
    cache_model_to_nvme,
    has_local_gpu_rack,
    list_local_models,
    query_vram_mb,
    resolve_model_blob,
)

__all__ = [
    "DEFAULT_CUDA_DIR",
    "DEFAULT_LLAMA_SERVER",
    "DEFAULT_LMSTUDIO_DIR",
    "DEFAULT_NVME_HOT_CACHE",
    "DEFAULT_OLLAMA_MODELS_DIR",
    "MAX_SAFE_VRAM_MB",
    "TASK_MODEL_MAP",
    "GPUVRAMLease",
    "LeasedServer",
    "LocalModelRack",
    "VRAMSnapshot",
    "cache_model_to_nvme",
    "has_local_gpu_rack",
    "list_local_models",
    "query_vram_mb",
    "resolve_model_blob",
]
