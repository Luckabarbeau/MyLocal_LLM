"""Central runtime profiles for the command-line training/inference entrypoints.

The low-level kernels intentionally continue to expose individual environment
variables for research and A/B testing.  Normal users should not have to know
all of them.  This module applies a small set of validated defaults with
``os.environ.setdefault`` so every explicit user override still wins.

Profiles
--------
``reference``
    Apply no performance defaults.  Low-level module defaults are used.
``gpu-fast``
    Enable the validated CuPy/BF16 fast paths without changing optimizer
    placement or LM-head memory policy.
``consumer-gpu``
    ``gpu-fast`` plus the memory-saving defaults used by the current wide
    ~500M local-training configuration (optimizer offload + chunked LM head).
``auto``
    NumPy -> reference.  CuPy -> gpu-fast, upgraded to consumer-gpu for large
    training configurations where local VRAM pressure is expected.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Mapping


PROFILE_CHOICES = ("auto", "reference", "gpu-fast", "consumer-gpu")
_FALSE = {"0", "false", "off", "no", ""}


# These are performance choices that have been validated together on the
# project's current CuPy/BF16 path.  Strict validator flags are deliberately
# excluded: unsupported layouts should fall back instead of making the default
# profile brittle on another GPU.
_GPU_FAST_DEFAULTS: dict[str, str] = {
    # The packed ExpertFFN GEMM was slower on the 32x512 dense model.
    # Retain the established default, including for dense FFNs.
    "MINI_LLM_FUSED_EXPERT_GEMM": "0",
    "MINI_LLM_FUSED_LOCAL_SOFTMAX": "1",
    "MINI_LLM_BF16_LOCAL_GEMM": "1",
    "MINI_LLM_FUSED_BF16_CE": "1",
    "MINI_LLM_DIRECT_RETRIEVAL_SCATTER": "1",
    "MINI_LLM_FUSED_SWIGLU": "1",
    # 0089L: aligned vec2 BF16 loads/stores reduced complete depth-20 F+B
    # latency in two independent baseline/candidate process pairs.
    "MINI_LLM_SWIGLU_VEC2": "1",
    "MINI_LLM_FUSED_BF16_LOCAL_PIPELINE": "1",
    "MINI_LLM_CONCURRENT_EXPERTS": "0",
    "MINI_LLM_FUSED_INDEXED_SOFTMAX": "1",
    "MINI_LLM_FUSED_BF16_INDEXED_PIPELINE": "1",
    "MINI_LLM_DIRECT_QUERY_POOL": "1",
    "MINI_LLM_DIRECT_QUERY_POOL_BACKWARD": "1",
    "MINI_LLM_FUSED_BF16_RETRIEVAL_PIPELINE": "1",
    "MINI_LLM_FUSED_BF16_RMSNORM": "1",
    "MINI_LLM_PACKED_QKV": "1",
    # 0089N: one packed-QKV kernel replaces forward Q/K RoPE arithmetic and
    # compact-V materialization, reducing depth-20 complete F+B latency.
    "MINI_LLM_FUSED_QKV_ROPE_FORWARD": "1",
    "MINI_LLM_FUSED_ROPE_BACKWARD": "1",
    "MINI_LLM_CUBLAS_GROUPED_LOCAL_GEMM": "1",
    "MINI_LLM_LOCAL_CUBLAS_MODE": "grouped",
    "MINI_LLM_CUBLAS_AUTOTUNE": "0",
    "MINI_LLM_FUSED_LOCAL_MULTI_CHUNK_SOFTMAX": "1",
    "MINI_LLM_CUBLAS_GROUPED_DILATED_GEMM": "1",
    "MINI_LLM_FUSED_DILATED_MULTI_CHUNK_SOFTMAX": "1",
    "MINI_LLM_INPLACE_BF16_CE": "1",
    "MINI_LLM_COMPACT_PACKED_V": "1",
    # 0089M: prepare RoPE positions once; avoid repeated grouped-cuBLAS
    # pointer uploads and dense descriptor construction.
    "MINI_LLM_ROPE_PREPARED_POSITIONS": "1",
    "MINI_LLM_CUBLAS_PACKED_POINTER_UPLOAD": "1",
    "MINI_LLM_CUBLAS_COMPACT_DESCRIPTORS": "1",
}

_GPU_FAST_TRAINING_DEFAULTS: dict[str, str] = {
    # 0089C: fusing the attention branch promotion/residual add into RMSNorm2
    # reduced complete B3/T2304 block F+B latency in two interleaved A/B runs.
    "MINI_LLM_FUSED_TRAIN_RESIDUAL_RMSNORM": "1",
    # 0089M: batch similarly sized autoregressive accumulation windows.
    "MINI_LLM_AR_ACCUM_LENGTH_BUCKETS": "1",
}

_CONSUMER_TRAINING_DEFAULTS: dict[str, str] = {
    "MINI_LLM_OPTIMIZER_OFFLOAD": "full",
    "MINI_LLM_OPTIMIZER_OFFLOAD_CHUNK_MB": "16",
    "MINI_LLM_LM_HEAD_CHUNK_TOKENS": "1024",
}

# Validated RTX 5080 production contract for the 348M matrix-pool Model B.
# Apply this before generic training defaults so Model B does not inherit the
# legacy AR bucketer. Explicit environment values still win through setdefault.
_MODEL_B_INFERENCE_DEFAULTS: dict[str, str] = {
    "MINI_LLM_DUAL_RESOLUTION_LOCAL_KERNEL": "triton",
    "MINI_LLM_DUAL_RESOLUTION_GLOBAL_KERNEL": "triton",
    "MINI_LLM_DUAL_RESOLUTION_COMPRESSION_KERNEL": "triton",
    "MINI_LLM_DUAL_RESOLUTION_SHAPE_BUCKET": "geometric",
    "MINI_LLM_DUAL_RESOLUTION_FAST_PROJECTIONS": "1",
    "MINI_LLM_DUAL_RESOLUTION_BF16_COMPRESSOR_QKV": "1",
    "MINI_LLM_DUAL_RESOLUTION_GLOBAL_BOUNDED": "1",
    "MINI_LLM_DUAL_RESOLUTION_GLOBAL_SKIP_EMPTY_TILES": "0",
    "MINI_LLM_DUAL_RESOLUTION_FUSED_POOLING": "0",
    "MINI_LLM_DUAL_RESOLUTION_FUSED_RMSNORM": "0",
    "MINI_LLM_DUAL_RESOLUTION_FUSED_GATE": "0",
    "MINI_LLM_MATRIX_POOL_PREPARED_GLOBAL_ROPE": "1",
    "MINI_LLM_MATRIX_POOL_PREPARED_LOCAL_ROPE": "1",
    "MINI_LLM_MATRIX_POOL_FUSED_FORWARD": "0",
    # Model B's attention branch topology is deliberately absent here.  It is
    # architecture, so it lives in config.json (dual_resolution.attention_branch_mode)
    # and is resolved once per configuration; materializing it in the environment
    # would silently override a pre-fork checkpoint's recorded architecture.
}


_MODEL_B_CONSUMER_TRAINING_DEFAULTS: dict[str, str] = {
    "MINI_LLM_BF16_MIXED_CONTEXT": "0",
    "MINI_LLM_GPU_MEMORY_AUDIT": "0",
    "MINI_LLM_GPU_MEMORY_TRIM_AFTER_CHECKPOINT": "1",
    "MINI_LLM_GPU_MEMORY_TRIM_AFTER_VALIDATION": "1",
    "MINI_LLM_GPU_MEMORY_TRIM_TRAIN_INTERVAL": "0",
    "MINI_LLM_AR_ACCUM_LENGTH_BUCKETS": "0",
    "MINI_LLM_AR_COMPACT_TARGET": "0",
    "MINI_LLM_DUAL_RESOLUTION_ACCUM_LENGTH_BUCKETS": "0",
    "MINI_LLM_DUAL_RESOLUTION_CHECKPOINT_THRESHOLD": "0",
    "MINI_LLM_DUAL_RESOLUTION_LOCAL_KERNEL": "triton",
    "MINI_LLM_DUAL_RESOLUTION_GLOBAL_KERNEL": "triton",
    "MINI_LLM_DUAL_RESOLUTION_COMPRESSION_KERNEL": "triton",
    "MINI_LLM_DUAL_RESOLUTION_SHAPE_BUCKET": "geometric",
    "MINI_LLM_DUAL_RESOLUTION_FAST_PROJECTIONS": "1",
    "MINI_LLM_DUAL_RESOLUTION_BF16_PROJECTION_GRADS": "1",
    "MINI_LLM_DUAL_RESOLUTION_BF16_COMPRESSOR_QKV": "1",
    "MINI_LLM_DUAL_RESOLUTION_BF16_OUTPUT_DX": "1",
    "MINI_LLM_DUAL_RESOLUTION_GLOBAL_BOUNDED": "1",
    "MINI_LLM_DUAL_RESOLUTION_GLOBAL_SKIP_EMPTY_TILES": "0",
    "MINI_LLM_DUAL_RESOLUTION_PACKED_BACKWARD_CHUNK_TOKENS": "0",
    "MINI_LLM_DUAL_RESOLUTION_FUSED_POOLING": "0",
    "MINI_LLM_DUAL_RESOLUTION_FUSED_RMSNORM": "0",
    "MINI_LLM_DUAL_RESOLUTION_FUSED_GATE": "0",
    "MINI_LLM_MATRIX_POOL_PREPARED_GLOBAL_ROPE": "1",
    "MINI_LLM_MATRIX_POOL_PREPARED_LOCAL_ROPE": "1",
    "MINI_LLM_MATRIX_POOL_FUSED_FORWARD": "0",
    "MINI_LLM_MATRIX_POOL_FUSED_BACKWARD": "1",
    "MINI_LLM_MATRIX_POOL_GRAD_SCATTER_INPLACE": "1",
    "MINI_LLM_MATRIX_POOL_R4_LOGITS_BACKWARD": "0",
    # Retain the 8Kx32K BF16 logits tile for backward instead of replaying the
    # vocabulary GEMM. Measured +4.36% complete F+B throughput for Model B at
    # a bounded 512 MiB activation cost; explicit 0 preserves low-memory mode.
    "MINI_LLM_LM_HEAD_CACHE_LOGITS": "1",
    "MINI_LLM_LOCAL_ATTN_RECOMPUTE_PROBS": "1",
}

_MODEL_C_CONSUMER_TRAINING_DEFAULTS: dict[str, str] = {
    "MINI_LLM_ACTIVATION_CHECKPOINT": "block",
    "MINI_LLM_DUAL_RESOLUTION_SHAPE_BUCKET": "fine",
    "MINI_LLM_BLOCK_REPLAY_OFFLOAD_THRESHOLD": "16384",
    "MINI_LLM_BLOCK_REPLAY_OFFLOAD_KEEP_LAYERS": "2",
    "MINI_LLM_DUAL_RESOLUTION_PACKED_BACKWARD_CHUNK_TOKENS": "8192",
    "MINI_LLM_LM_HEAD_CACHE_LOGITS": "0",
    "MINI_LLM_MATRIX_POOL_BF16_LOCAL_UPSTREAM": "1",
}

_MEMORY_MODEL_DEFAULTS: dict[str, str] = {
    "MINI_LLM_MEMORY_ROUTER_DIAGNOSTICS": "1",
    "MINI_LLM_MEMORY_ROUTER_DIAGNOSTICS_INTERVAL": "100",
    # Skip unsupervised trailing target rows without changing sampled tokens,
    # loss weighting, or gradients. This exact AR path has dedicated parity tests.
    "MINI_LLM_AR_COMPACT_TARGET": "1",
}


@dataclass(frozen=True)
class RuntimeProfileResult:
    requested: str
    resolved: str
    applied: tuple[tuple[str, str], ...]


def _normalize_profile(value: str | None) -> str:
    raw = value
    if raw is None:
        raw = os.environ.get("MINI_LLM_RUNTIME_PROFILE", "auto")
    profile = str(raw).strip().lower().replace("_", "-")
    aliases = {
        "none": "reference",
        "off": "reference",
        "debug": "reference",
        "gpu": "gpu-fast",
        "fast": "gpu-fast",
        "consumer": "consumer-gpu",
        "local": "consumer-gpu",
    }
    profile = aliases.get(profile, profile)
    if profile not in PROFILE_CHOICES:
        choices = ", ".join(PROFILE_CHOICES)
        raise ValueError(f"runtime profile must be one of: {choices}")
    return profile


def _is_large_local_model(config) -> bool:
    if config is None:
        return False
    try:
        params = int(config.estimated_parameter_count())
    except Exception:
        params = 0
    return params >= 300_000_000


def _is_memory_model(config) -> bool:
    memory = getattr(config, "memory_context", None)
    return bool(memory is not None and getattr(memory, "enabled", False))


def _is_model_b_training_family(config, *, precision: str | None) -> bool:
    """Return whether the validated matrix-pool Model B defaults apply."""
    dtype = str(precision or getattr(config, "dtype", "")).lower()
    if config is None or dtype not in {"bf16-mixed", "bfloat16", "bf16"}:
        return False
    dual = getattr(config, "dual_resolution", None)
    return bool(
        dual is not None
        and getattr(dual, "enabled", False)
        and getattr(dual, "compression_mode", None) == "matrix_pool"
        and int(getattr(config, "d_model", 0)) == 1024
        and int(getattr(config, "n_layers", 0)) == 20
        and int(getattr(config, "n_q_heads", 0)) == 16
        and int(getattr(config, "d_head", 0)) == 64
    )


def _use_fused_historical_decode(config, *, training: bool) -> bool:
    """Enable the measured BF16 one-token kernel only for its validated family."""
    if training or config is None:
        return False
    memory = getattr(config, "memory_context", None)
    return bool(
        memory is not None
        and getattr(memory, "enabled", False)
        and getattr(memory, "integration_mode", None) == "historical_read"
        and int(getattr(config, "d_head", 0)) == 64
        and str(getattr(config, "dtype", "")).lower() in {"bfloat16", "bf16"}
        and getattr(config, "attention_layers", None) is not None
    )


def _is_validated_historical_training_family(config, *, precision: str | None) -> bool:
    """0089T validated the Triton block sweep on this BF16 20L/1024 family.

    It is deliberately NOT enabled through the automatic profile: changing
    floating-point reduction order in an existing run is a reproducibility
    decision. Explicit gpu-fast/consumer-gpu selection opts into this measured
    mathematical-forward variant. Users can still override any flag with 0.
    """
    if config is None or str(precision).lower() != "bf16-mixed":
        return False
    memory = getattr(config, "memory_context", None)
    return bool(
        memory is not None
        and getattr(memory, "enabled", False)
        and getattr(memory, "integration_mode", None) == "historical_read"
        and int(getattr(config, "d_model", 0)) == 1024
        and int(getattr(config, "n_layers", 0)) == 20
        and int(getattr(config, "n_q_heads", 0)) == 16
        and int(getattr(config, "d_head", 0)) == 64
        and str(getattr(config, "dtype", "")).lower() in {"bfloat16", "bf16"}
    )


def _local_query_chunk_default(config) -> str | None:
    """VRAM-conscious query tiles; explicit user overrides take priority.

    0080BO increased 512d models from 512 to 1024 and triggered a batch-3
    backward OOM with retained local probabilities on a 16 GiB RTX 5080.
    Restore the previously working 512-row default for 512d models. The
    1024d historical-hybrid models use geometry-aware automatic chunking so
    full-current and sliding-window head groups receive different tiles.
    Keep the previously tuned 1536-row setting for other 768d+ models.
    """
    if config is None:
        return None
    try:
        width = int(config.d_model)
        active = int(config.context_length)
    except (AttributeError, TypeError, ValueError):
        return None
    if active < 4096:
        return None
    integration = getattr(
        getattr(config, "memory_context", None), "integration_mode", None
    )
    if width == 1024 and integration == "historical_read":
        return "auto"
    if width >= 768:
        return "1536"
    if width >= 512:
        return "512"
    return None


def _lm_head_chunk_default(
    config, *, training: bool, precision: str | None,
) -> str | None:
    """Return only LM-head tiles measured safe and faster for this model family."""
    if config is None or not training or str(precision).lower() != "bf16-mixed":
        return None
    try:
        width = int(config.d_model)
        active = int(config.context_length)
        vocab = int(config.vocab_size)
    except (AttributeError, TypeError, ValueError):
        return None
    integration = getattr(
        getattr(config, "memory_context", None), "integration_mode", None
    )
    dual_resolution = getattr(config, "dual_resolution", None)
    if (
        width == 1024
        and vocab == 32768
        and bool(getattr(dual_resolution, "enabled", False))
    ):
        # Matched B2/T8192 full-model RTX 5080 measurements with gate/up
        # recomputation improved 19.54K -> 20.45K tok/s when increasing the
        # tile from 1024 to 8192, while remaining within the 16 GiB budget.
        return "8192"
    if (
        width == 1024
        and active == 4096
        and vocab == 32768
        and integration == "historical_read"
    ):
        return "8192"
    return None


def format_runtime_fast_paths(config=None) -> str:
    """Report effective settings, not just the count applied by a profile."""
    names = (
        ("ffn_packed_gate_up", "MINI_LLM_FUSED_EXPERT_GEMM", "0"),
        ("packed_qkv", "MINI_LLM_PACKED_QKV", "0"),
        ("fused_qkv_rope_forward", "MINI_LLM_FUSED_QKV_ROPE_FORWARD", "0"),
        ("fused_sparse_decode", "MINI_LLM_FUSED_SPARSE_DECODE", "0"),
        ("grouped_local_gemm", "MINI_LLM_CUBLAS_GROUPED_LOCAL_GEMM", "0"),
        ("bf16_local_pipeline", "MINI_LLM_FUSED_BF16_LOCAL_PIPELINE", "0"),
        ("bf16_indexed_pipeline", "MINI_LLM_FUSED_BF16_INDEXED_PIPELINE", "0"),
        ("fused_swiglu", "MINI_LLM_FUSED_SWIGLU", "0"),
        ("swiglu_vec2", "MINI_LLM_SWIGLU_VEC2", "0"),
        ("bf16_ce", "MINI_LLM_FUSED_BF16_CE", "0"),
        (
            "train_residual_rmsnorm",
            "MINI_LLM_FUSED_TRAIN_RESIDUAL_RMSNORM",
            "0",
        ),
        ("local_chunk", "MINI_LLM_LOCAL_ATTN_QUERY_CHUNK", "512"),
        ("local_prob_recompute", "MINI_LLM_LOCAL_ATTN_RECOMPUTE_PROBS", "0"),
        ("lm_head_chunk", "MINI_LLM_LM_HEAD_CHUNK_TOKENS", "0"),
        ("lm_head_cache_logits", "MINI_LLM_LM_HEAD_CACHE_LOGITS", "0"),
        ("optimizer_offload", "MINI_LLM_OPTIMIZER_OFFLOAD", "none"),
        ("rope_prepared", "MINI_LLM_ROPE_PREPARED_POSITIONS", "0"),
        ("historical_query_chunk", "MINI_LLM_HISTORY_QUERY_CHUNK", "128"),
        ("historical_recompute", "MINI_LLM_HISTORY_RECOMPUTE", "0"),
        ("historical_triton_block", "MINI_LLM_TRITON_HISTORICAL_BLOCK_FORWARD", "0"),
    )
    return (
        "GPU effective fast paths (" + str(getattr(config, "ffn_mode", "unknown"))
        + " FFN): " + ", ".join(
            f"{label}={os.environ.get(env, default)}"
            for label, env, default in names
        )
    )


def _setdefaults(values: Mapping[str, str], applied: list[tuple[str, str]]) -> None:
    for name, value in values.items():
        if name not in os.environ:
            os.environ[name] = str(value)
            applied.append((name, str(value)))


def apply_runtime_defaults(
    requested: str | None,
    *,
    backend_name: str,
    config=None,
    training: bool,
    precision: str | None = None,
    resuming: bool = False,
) -> RuntimeProfileResult:
    """Apply user-overridable runtime defaults and return what changed.

    The backend itself is intentionally *not* selected here because
    ``mini_llm.backend`` is imported before argument parsing.  Users select the
    array backend with ``MINI_LLM_BACKEND=cupy`` or ``numpy``.
    """

    requested_profile = _normalize_profile(requested)
    resolved = requested_profile

    if requested_profile == "auto":
        if str(backend_name).lower() != "cupy":
            resolved = "reference"
        elif training and _is_large_local_model(config):
            resolved = "consumer-gpu"
        else:
            resolved = "gpu-fast"

    applied: list[tuple[str, str]] = []
    if resolved == "reference" or str(backend_name).lower() != "cupy":
        return RuntimeProfileResult(requested_profile, resolved, tuple(applied))

    # Keep packed gate/up GEMM opt-in: the 32x512 dense A/B benchmark
    # measured a regression with this path enabled.
    _setdefaults(_GPU_FAST_DEFAULTS, applied)
    if (
        training
        and resolved == "consumer-gpu"
        and _is_model_b_training_family(config, precision=precision)
    ):
        from .backend import xp as backend_xp
        runtime = getattr(getattr(backend_xp, 'cuda', None), 'runtime', None)
        values = _MODEL_B_CONSUMER_TRAINING_DEFAULTS
        if config.is_model_c:
            values = values | _MODEL_C_CONSUMER_TRAINING_DEFAULTS
            if runtime is not None and not runtime.is_hip:
                values |= {"MINI_LLM_MODEL_C_CONV_KERNEL": "triton",
                           "MINI_LLM_MODEL_C_MOE_DISPATCH": "sorted"}
        _setdefaults(values, applied)
        if bool(getattr(runtime, 'is_hip', False)):
            # Materialize HIP policy so checkpoint resume contracts record it.
            _setdefaults({
                'MINI_LLM_HIP_SPLIT_KV_BACKWARD': '2',
                                'MINI_LLM_HIP_LOCAL_KV_KEY_TILE': '64',
                'MINI_LLM_HIP_DQ_LOOP_STAGES': '1',
                'MINI_LLM_HIP_DENSE_BACKWARD_TILES': '1',
                'MINI_LLM_HIP_DENSE_KV_BACKWARD': '1',
                'MINI_LLM_HIP_FP32_PROJECTION_WGRAD': '1',
            }, applied)
    if (training and getattr(config, "is_model_d", False)
            and str(precision or config.dtype).lower() in {"bf16-mixed", "bfloat16", "bf16"}):
        from .backend import xp as backend_xp
        runtime = getattr(getattr(backend_xp, "cuda", None), "runtime", None)
        if not getattr(runtime, "is_hip", False):
            # Older checkpoints may omit switches that were opt-in. Do not change
            # their gradient rounding or peer transport by filling in those keys.
            if resolved == 'consumer-gpu' and not resuming:
                _setdefaults({
                    'MINI_LLM_DUAL_RESOLUTION_SHAPE_BUCKET': 'fine',
                    'MINI_LLM_MODEL_D_DIRECT_FFN_WGRAD': '1',
                    'MINI_LLM_MODEL_D_PACKED_SWIGLU_BWD': '1',
                    'MINI_LLM_MODEL_D_BF16_CONTEXT_GRAD': '1',
                    'MINI_LLM_MODEL_D_TUNED_SPARSE_KV': '1',
                    'MINI_LLM_MODEL_D_REUSE_SPARSE_DELTA': '1',
                    'MINI_LLM_MODEL_D_FUSED_PACKED_SWIGLU': '1',
                    'MINI_LLM_MODEL_D_DIRECT_FFN_TILE_OUTPUT': '1',
                    'MINI_LLM_MODEL_D_FUSE_RESIDUAL_NORM': '1',
                    'MINI_LLM_MODEL_D_FUSED_QKV_GRAD': '1',
                    'MINI_LLM_MODEL_D_FUSED_GATE_UP_NO_TAPE': '1',
                    'MINI_LLM_MODEL_D_FUSE_NORM_BACKWARD': '1',
                    'MINI_LLM_MODEL_D_CONSUME_FFN_CACHE': '1',
                    'MINI_LLM_MODEL_D_GROUP_SPARSE_HEADS': '1',
                    'MINI_LLM_MODEL_D_GROUP_LOCAL_HEADS': '1',
                    'MINI_LLM_MODEL_D_PIPELINE_ADAMW': '1',
                    'MINI_LLM_MODEL_D_FUSED_PEER_REDUCE': '1',
                    'MINI_LLM_MODEL_D_COMPACT_PEER_WEIGHTS': '1',
                    'MINI_LLM_MODEL_D_DIRECT_PEER_GRAD_EXPORT': '1',
                }, applied)
            _setdefaults({
                "MINI_LLM_MODEL_D_SHORT_NORM_TILES": "1",
                "MINI_LLM_MODEL_D_TILED_CONV_BIAS": "1",
                "MINI_LLM_MODEL_D_TUNED_FFN_BACKWARD": "1",
                "MINI_LLM_MODEL_D_CONTIGUOUS_HEAD_WGRAD": "1",
                "MINI_LLM_MODEL_D_FUSED_GATE_UP": "1",
                "MINI_LLM_MODEL_D_FUSED_DOWN_SWIGLU": "1",
                "MINI_LLM_MODEL_D_FUSED_TEMPORAL_GRAD": "1",
                "MINI_LLM_MODEL_D_WIDE_DOWN_BACKWARD": "1",
                "MINI_LLM_MODEL_D_SHALLOW_LOCAL_DQ": "1",
                "MINI_LLM_MODEL_D_COMPACT_QKV_DX": "1",
                "MINI_LLM_MODEL_D_DIRECT_CONV_DX": "1",
            }, applied)
    if training and resolved == "consumer-gpu" and getattr(config, "is_model_d", False):
        _setdefaults({"MINI_LLM_ACTIVATION_CHECKPOINT": "block",
                      "MINI_LLM_LM_HEAD_CACHE_LOGITS": "0",
                      "MINI_LLM_STREAMED_LM_HEAD_TRAINING": "1",
                      "MINI_LLM_COMPACT_GROUPED_FFN_PADDING": "1"}, applied)
    if not training and _is_model_b_training_family(config, precision=precision):
        _setdefaults(_MODEL_B_INFERENCE_DEFAULTS, applied)
    if training:
        _setdefaults(_GPU_FAST_TRAINING_DEFAULTS, applied)
    if _use_fused_historical_decode(config, training=training):
        _setdefaults({"MINI_LLM_FUSED_SPARSE_DECODE": "1"}, applied)
    if training and _is_validated_historical_training_family(config, precision=precision):
        # Verified production geometry: 1024 rows with recompute was used on
        # the 16 GiB BF16 setup. Users may lower query chunks after an OOM.
        _setdefaults({
            "MINI_LLM_HISTORY_QUERY_CHUNK": "1024",
            "MINI_LLM_HISTORY_RECOMPUTE": "1",
            "MINI_LLM_LOCAL_ATTN_RECOMPUTE_PROBS": "1",
        }, applied)
        if requested_profile != "auto":
            # 0089T observed improved throughput, but whole-stack BF16 parity
            # is not bitwise. Never change an existing auto-profile resume
            # silently. Selecting gpu-fast explicitly is the opt-in.
            _setdefaults({
                "MINI_LLM_TRITON_HISTORICAL_BLOCK_FORWARD": "1",
                "MINI_LLM_TRITON_HISTORICAL_BLOCK_PREWARM": "1",
            }, applied)

    chunk = _local_query_chunk_default(config)
    if chunk is not None:
        _setdefaults({"MINI_LLM_LOCAL_ATTN_QUERY_CHUNK": chunk}, applied)

    if _is_memory_model(config):
        _setdefaults(_MEMORY_MODEL_DEFAULTS, applied)

    lm_head_chunk = _lm_head_chunk_default(
        config, training=training, precision=precision,
    )
    if lm_head_chunk is not None:
        _setdefaults({"MINI_LLM_LM_HEAD_CHUNK_TOKENS": lm_head_chunk}, applied)

    if resolved == "consumer-gpu" and training:
        _setdefaults(_CONSUMER_TRAINING_DEFAULTS, applied)

    return RuntimeProfileResult(requested_profile, resolved, tuple(applied))


def apply_jepa_defaults(requested, *, backend_name, config, precision, pairs, device, free_mib, accumulation):
    """Resolve a new paired phase only. Resume restores its frozen environment instead."""
    profile = _normalize_profile(requested)
    measured = (backend_name == 'cupy' and precision == 'bf16-mixed' and config.is_model_d
                and config.d_model == 1024 and config.n_layers == 16
                and config.dual_resolution.sparse_retrieval_stride == 16
                and device == 'NVIDIA GeForce RTX 5070 Ti' and pairs == 32)
    if profile == 'auto':
        profile = 'consumer-gpu' if measured else 'reference'
    width = resident_rows = 0
    if measured and profile == 'consumer-gpu':
        width = 256
        env = os.environ
        env.setdefault('MINI_LLM_ORDERED_PARAMETER_REDUCTIONS', '1')
        env.setdefault('MINI_LLM_LM_HEAD_CHUNK_TOKENS', '1024')
        # Avoid combining the 8 GiB optimizer with an unrestricted resident tape.
        # At 32 microbatches avoiding activation replay outweighs the extra
        # host optimizer traffic. Never change accumulation to reach this point.
        if (free_mib >= 15360 and accumulation < 32
                and env.get('MINI_LLM_ACTIVATION_CHECKPOINT', 'block') == 'block'):
            env.setdefault('MINI_LLM_OPTIMIZER_OFFLOAD', 'none')
        if env.get('MINI_LLM_OPTIMIZER_OFFLOAD', 'full') == 'full':
            if free_mib >= 12288 and 'MINI_LLM_ACTIVATION_CHECKPOINT' not in env:
                # The backing bucket is selected at construction. The graph still
                # checkpoints batches above the physical row budget.
                env['MINI_LLM_ACTIVATION_CHECKPOINT'] = 'none'
                env.setdefault('MINI_LLM_SHORT_BATCH_TOKENS', '4096')
                resident_rows = 4096
        elif env.get('MINI_LLM_OPTIMIZER_OFFLOAD') == 'none':
            env.setdefault('MINI_LLM_MODEL_D_SPLIT_REPLAY_MIB', '256')
    result = apply_runtime_defaults(profile, backend_name=backend_name, config=config,
                                    training=True, precision=precision)
    return result.resolved, width, resident_rows


SHORT_TRAINING_CONTEXT = 8192
SHORT_BATCH_OVERRIDES = {
    "lm_head_chunk": "MINI_LLM_SHORT_BATCH_LM_HEAD_CHUNK_TOKENS",
    "lm_head_cache_logits": "MINI_LLM_LM_HEAD_CACHE_LOGITS_MAX_ROWS",
    "moe_recompute_gate_up": "MINI_LLM_DENSE_GATE_UP_RECOMPUTE_THRESHOLD",
}


def context_training_defaults(config, context, backend_name, profile, precision):
    """Select existing execution controls using the resolved training length.

    Set both sides of the switch so a short run doesn't inherit the memory
    tradeoffs selected by an earlier automatic long-context run.
    """
    short_context_limit = SHORT_TRAINING_CONTEXT
    long_context = context > short_context_limit
    dual_resolution = getattr(config, "dual_resolution", None)
    # Document-first sampling can produce short physical batches in a 64K run.
    checkpoint_threshold = (
        short_context_limit if long_context and getattr(dual_resolution, "enabled", False) else 0
    )
    values = {
        "MINI_LLM_ACTIVATION_CHECKPOINT": "block" if long_context else "none",
        "MINI_LLM_DUAL_RESOLUTION_CHECKPOINT_THRESHOLD": str(checkpoint_threshold),
    }
    long_head_chunk = _CONSUMER_TRAINING_DEFAULTS["MINI_LLM_LM_HEAD_CHUNK_TOKENS"]
    if backend_name != "cupy":
        values["MINI_LLM_LM_HEAD_CHUNK_TOKENS"] = long_head_chunk if long_context else "0"
        return values
    model_b = (profile == "consumer-gpu"
               and _is_model_b_training_family(config, precision=precision))
    values.update({
        "MINI_LLM_LM_HEAD_CHUNK_TOKENS": (
            long_head_chunk if long_context else _lm_head_chunk_default(config, training=True, precision=precision)
            or ("1024" if profile == "consumer-gpu" else "0")
        ),
        "MINI_LLM_LOCAL_ATTN_QUERY_CHUNK": _local_query_chunk_default(config) or "512",
        "MINI_LLM_LM_HEAD_CACHE_LOGITS": "1" if model_b and not long_context else "0",
        "MINI_LLM_MOE_RECOMPUTE_GATE_UP": "1" if long_context else "0",
        "MINI_LLM_LOCAL_ATTN_RECOMPUTE_PROBS": (
            "1" if long_context or model_b or
            _is_validated_historical_training_family(config, precision=precision) else "0"
        ),
    })
    # Model B's measured 8K path also fits short batches within a 64K run.
    # Bound these choices by total batch rows, not just the sequence length.
    short_profile = str(short_context_limit if model_b and long_context else 0)
    values.update(dict.fromkeys(SHORT_BATCH_OVERRIDES.values(), short_profile))
    if model_b:
        # Mixed short/64K shapes can fill the pool with unusable split blocks
        # despite flat live memory. Reclaim idle blocks at update boundaries.
        values["MINI_LLM_GPU_MEMORY_TRIM_TRAIN_INTERVAL"] = "1" if long_context else "0"
        values["MINI_LLM_GPU_MEMORY_TRIM_BEFORE_LONG_BATCH"] = "1" if long_context else "0"
        if config.is_model_c:
            values["MINI_LLM_ACTIVATION_CHECKPOINT"] = "block"
            values["MINI_LLM_DUAL_RESOLUTION_CHECKPOINT_THRESHOLD"] = "0"
            values["MINI_LLM_LM_HEAD_CACHE_LOGITS"] = "0"
    if profile == "consumer-gpu" and getattr(config, "is_model_d", False):
        values["MINI_LLM_ACTIVATION_CHECKPOINT"] = "block"
        values["MINI_LLM_DUAL_RESOLUTION_CHECKPOINT_THRESHOLD"] = "0"
        values["MINI_LLM_LM_HEAD_CACHE_LOGITS"] = "0"
        values["MINI_LLM_GPU_MEMORY_TRIM_BEFORE_LONG_BATCH"] = "1" if long_context else "0"
    return values


def format_runtime_profile(result: RuntimeProfileResult) -> str:
    if result.applied:
        return (
            f"Runtime profile: {result.resolved} "
            f"({len(result.applied)} defaults applied; explicit environment overrides win)"
        )
    return f"Runtime profile: {result.resolved} (no implicit overrides applied)"
