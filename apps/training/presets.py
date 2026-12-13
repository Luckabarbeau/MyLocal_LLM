"""Training CLI model policies; historical presets are explicit research opt-ins."""

from mini_llm.config import ModelConfig
from mini_llm.model_registry import registry

MODEL_B_PRESETS = {
    "model-b": "model_b",
    "dual-resolution-matrix-pool-sparse-1024-20l": "model_b_348m_sparse16",
}

FOUNDATION_PRESETS = {**MODEL_B_PRESETS, "model-c": "model-c", "model-d": "model-d"}

RESEARCH_PRESETS = {
    "micro": "micro_debug",
    "mini": "mini",
    "small": "small",
    "medium": "medium",
    "medium-context-4k": "medium_context_4k",
    "moe-525m-context-4k": "moe_525m_context_4k",
    "moe-1b-context-4k": "moe_1b_context_4k",
    "wide-500m-context-4k": "wide_500m_context_4k",
    "wide-500m-context-8k": "wide_500m_context_8k",
    "wide-500m-context-16k": "wide_500m_context_16k",
    "wide-500m-context-32k": "wide_500m_context_32k",
    "wide-500m-context-64k": "wide_500m_context_64k",
    "wide-500m-memory-16k": "wide_500m_memory_16k",
    "wide-500m-memory-32k": "wide_500m_memory_32k",
    "wide-500m-memory-64k": "wide_500m_memory_64k",
    "deep-500m-memory-64k": "deep_500m_memory_64k",
    "wide24-500m-memory-64k": "wide24_500m_memory_64k",
    "wide24-500m-dense-memory-64k": "wide24_500m_dense_memory_64k",
    "ensemble-deep-512-dense-memory-64k": "ensemble_deep_512_dense_memory_64k",
    "ensemble-wide-768-dense-memory-64k": "ensemble_wide_768_dense_memory_64k",
    "ensemble-deep-512-dense-historical-64k": "ensemble_deep_512_dense_historical_64k",
    "ensemble-wide-768-dense-historical-64k": "ensemble_wide_768_dense_historical_64k",
    "ensemble-deep-512-dense-historical-hybrid-64k": "ensemble_deep_512_dense_historical_hybrid_64k",
    "ensemble-wide-768-dense-historical-hybrid-64k": "ensemble_wide_768_dense_historical_hybrid_64k",
    "ensemble-intermediate-768-20l-dense-historical-hybrid-64k": "ensemble_intermediate_768_20l_dense_historical_hybrid_64k",
    "ensemble-1024-16l-dense-historical-hybrid-64k": "ensemble_1024_16l_dense_historical_hybrid_64k",
    "ensemble-1024-20l-dense-historical-hybrid-64k": "ensemble_1024_20l_dense_historical_hybrid_64k",
    "dual-resolution-1024-20l": "dual_resolution_1024_20l",
    "dual-resolution-matrix-pool-1024-20l": "dual_resolution_matrix_pool_1024_20l",
    "ensemble-1024-20l-dense-direct-full-history-64k": "ensemble_1024_20l_dense_direct_full_history_64k",
    "ensemble-1024-22l-dense-historical-hybrid-64k": "ensemble_1024_22l_dense_historical_hybrid_64k",
    "ensemble-1024-24l-dense-historical-hybrid-64k": "ensemble_1024_24l_dense_historical_hybrid_64k",
    "ensemble-large-1536-36l-dense-historical-hybrid-64k": "ensemble_large_1536_36l_dense_historical_hybrid_64k",
    "ensemble-max-1792-32l-dense-historical-hybrid-64k": "ensemble_max_1792_32l_dense_historical_hybrid_64k",
    "ensemble-medium-wide-768-dense-memory-64k": "ensemble_medium_wide_768_dense_memory_64k",
    "large": "large",
}


def model_config_from_name(name: str) -> ModelConfig:
    if name in FOUNDATION_PRESETS:
        return registry.config(FOUNDATION_PRESETS[name])
    try:
        factory = RESEARCH_PRESETS[name]
    except KeyError:
        raise ValueError(f"unknown model preset: {name}") from None
    return getattr(ModelConfig, factory)()
