"""Public local GPU VRAM lease, entailment adapter, and specialist model rack exports (M3)."""

from answer_moe.model_rack.client import TASK_MODEL_MAP, LocalModelRack, OpenAICompatBackend
from answer_moe.model_rack.entailment import (
    EntailmentAdapter, GraniteGuardianAdapter, MiniCheckAdapter,
    resolve_entailment_adapter, sanitize_untrusted_prompt_text,
)
from answer_moe.model_rack.gpu_lease import (
    DEFAULT_CUDA_DIR, DEFAULT_LLAMA_SERVER, DEFAULT_LMSTUDIO_DIR, DEFAULT_NVME_HOT_CACHE,
    DEFAULT_OLLAMA_MODELS_DIR, MAX_SAFE_VRAM_MB, GPUVRAMLease, LeasedServer, VRAMSnapshot,
    cache_model_to_nvme, check_vram_headroom, cross_process_gpu_lock, get_gpu_lock_path,
    has_local_gpu_rack, list_local_models, query_vram_mb, resolve_model_blob,
)

__all__ = [
    "DEFAULT_CUDA_DIR", "DEFAULT_LLAMA_SERVER", "DEFAULT_LMSTUDIO_DIR", "DEFAULT_NVME_HOT_CACHE",
    "DEFAULT_OLLAMA_MODELS_DIR", "MAX_SAFE_VRAM_MB", "TASK_MODEL_MAP", "EntailmentAdapter",
    "GPUVRAMLease", "GraniteGuardianAdapter", "LeasedServer", "LocalModelRack", "MiniCheckAdapter",
    "OpenAICompatBackend", "VRAMSnapshot", "cache_model_to_nvme", "check_vram_headroom",
    "cross_process_gpu_lock", "get_gpu_lock_path", "has_local_gpu_rack", "list_local_models",
    "query_vram_mb", "resolve_entailment_adapter", "resolve_model_blob", "sanitize_untrusted_prompt_text",
]
