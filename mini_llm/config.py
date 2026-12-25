from dataclasses import dataclass, field, replace
import math
import os

# Model B local/global attention branch topologies.  "legacy" is the historical
# sequential graph (global branch consumes residual + local_delta); "parallel"
# lets both branches consume the shared pre-attention normalized block input.
# This is execution semantics: the parameter geometry, tensor names and model
# identity are identical for both modes.
ATTENTION_BRANCH_MODES = ("legacy", "parallel")
# Backward-compatible architectural override only; the resolved value is always
# written back into the in-memory configuration and never into os.environ.
ATTENTION_BRANCH_MODE_ENV = "MINI_LLM_MATRIX_POOL_PARALLEL_BRANCHES"

@dataclass(frozen=True)
class MemoryContextConfig:
    """Hierarchical long-memory configuration.

    ``memory_length`` is the total causal horizon ending at the current
    working window.  In the 0060A ``routed_prefix`` path the final
    ``target_length`` rows are the continuous dense training window and the
    preceding rows form a same-document searchable store.  The router pools
    the current window once, selects old blocks, sorts them chronologically,
    and reopens the exact historical tokens as a bounded prefix processed by
    every Transformer layer.  LM loss is applied only to the continuous current
    window.

    ``terminal_landmark`` retains the 0058C K/V-only terminal-query ablation and
    ``pretransformer_read`` retains the 0058A/B external-reader comparison path.
    """

    enabled: bool = False
    memory_length: int = 65_536
    recent_length: int = 4_096
    target_length: int = 4_096
    block_size: int = 128
    top_k_blocks: int = 16
    router_query_length: int = 4_096
    router_dim: int = 64
    query_pooling: str = "mean"
    history_pooling: str = "mean"
    router_weight_scale: float = 1.0

    # 0060A routed-prefix router training.  The hard selected block IDs are
    # used in the forward pass; a full candidate softmax provides the
    # straight-through surrogate used only by the handwritten backward.
    router_temperature: float = 1.0
    router_temperature_min: float = 0.25
    router_temperature_anneal_steps: int = 10_000
    router_surrogate_scale: float = 1.0
    router_gumbel_noise: bool = True
    retrieval_batch_probability: float = 0.5
    # 0060B inference keeps the selected historical prefix fixed between
    # refreshes so one-token KV-cache decode remains useful.  At a refresh the
    # deterministic router is rerun from the current 4k window and the bounded
    # [retrieved prefix | current window] deep cache is rebuilt.  A value of 1
    # gives strict per-token rerouting; block_size is a practical default.
    inference_route_refresh_tokens: int = 128
    # Reproduce old checkpoints exactly unless the causal pre-window policy
    # is explicitly selected. historical_read never uses legacy routing.
    routed_prefix_causal_policy: str = "legacy_full_window"

    # 0058C/0060A memory integration.  ``pretransformer_read`` preserves the 0058A/B
    # comparison path. ``terminal_landmark`` keeps the 4k working sequence
    # untouched and exposes exact routed historical K/V only to the terminal
    # query in one configurable Transformer attention layer. ``routed_prefix``
    # is the 0060A production path: K exact old blocks are sorted by source
    # position, prepended to the continuous 4k working window, and the complete
    # bounded active sequence is processed by every Transformer layer.
    integration_mode: str = "pretransformer_read"
    memory_attention_layer: int = -1
    memory_training: str = "joint"
    min_router_history_blocks: int = 1

    # Exact-token memory adapter.  In terminal-landmark mode these are the
    # historical K/V heads used by the retrieval heads in the memory-aware
    # layer.  The old pre-Transformer reader also reuses these sizing fields.
    # these heads; GQA keeps the memory K/V projection deliberately small.
    read_heads: int = 4
    read_kv_heads: int = 1
    read_query_chunk: int = 64
    reader_weight_eps: float = 1e-8
    reader_residual_scale: float = 1.0

    def __post_init__(self):
        if not isinstance(self.enabled, bool):
            raise TypeError("memory context enabled must be a bool")
        positive = {
            "memory_length": self.memory_length,
            "recent_length": self.recent_length,
            "target_length": self.target_length,
            "block_size": self.block_size,
            "top_k_blocks": self.top_k_blocks,
            "router_query_length": self.router_query_length,
            "router_dim": self.router_dim,
            "read_heads": self.read_heads,
            "read_kv_heads": self.read_kv_heads,
            "read_query_chunk": self.read_query_chunk,
            "min_router_history_blocks": self.min_router_history_blocks,
            "router_temperature_anneal_steps": self.router_temperature_anneal_steps,
            "inference_route_refresh_tokens": self.inference_route_refresh_tokens,
        }
        for name, value in positive.items():
            if int(value) != value or int(value) <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if self.recent_length > self.memory_length:
            raise ValueError("recent_length must not exceed memory_length")
        if self.integration_mode in {"terminal_landmark", "routed_prefix", "historical_read", "direct_full_history"} and self.target_length >= self.memory_length:
            raise ValueError(
                f"{self.integration_mode} requires target_length < memory_length"
            )
        if self.target_length > self.recent_length:
            raise ValueError(
                "target_length must not exceed recent_length for hierarchical memory"
            )
        if self.router_query_length > self.recent_length:
            raise ValueError("router_query_length must not exceed recent_length")
        if self.read_heads % self.read_kv_heads != 0:
            raise ValueError("read_heads must be divisible by read_kv_heads")
        if self.integration_mode not in {
            "pretransformer_read", "terminal_landmark", "routed_prefix",
            "historical_read", "direct_full_history",
        }:
            raise ValueError(
                "integration_mode must be 'pretransformer_read', "
                "'terminal_landmark', 'routed_prefix', 'historical_read', "
                "or 'direct_full_history'"
            )
        if self.routed_prefix_causal_policy not in {"legacy_full_window", "prewindow"}:
            raise ValueError("routed_prefix_causal_policy must be legacy_full_window or prewindow")
        if self.memory_training not in {"joint", "router_only", "disabled"}:
            raise ValueError("memory_training must be 'joint', 'router_only', or 'disabled'")
        if self.integration_mode == "routed_prefix" and self.memory_training == "router_only":
            raise ValueError(
                "routed_prefix trains from the dense current-window LM objective; "
                "memory_training='router_only' is terminal-landmark-only"
            )
        if int(self.min_router_history_blocks) > int(self.searchable_blocks):
            raise ValueError("min_router_history_blocks exceeds searchable memory blocks")
        if self.query_pooling not in {"mean", "last", "learned"}:
            raise ValueError("query_pooling must be 'mean', 'last', or 'learned'")
        if self.history_pooling not in {"mean", "first", "last", "learned"}:
            raise ValueError("history_pooling must be 'mean', 'first', 'last', or 'learned'")
        for name, value in {
            "router_weight_scale": self.router_weight_scale,
            "router_temperature": self.router_temperature,
            "router_temperature_min": self.router_temperature_min,
            "router_surrogate_scale": self.router_surrogate_scale,
            "retrieval_batch_probability": self.retrieval_batch_probability,
            "reader_weight_eps": self.reader_weight_eps,
            "reader_residual_scale": self.reader_residual_scale,
        }.items():
            if not math.isfinite(float(value)):
                raise ValueError(f"{name} must be finite")
        if float(self.reader_weight_eps) <= 0.0:
            raise ValueError("reader_weight_eps must be positive")
        if float(self.router_temperature) <= 0.0 or float(self.router_temperature_min) <= 0.0:
            raise ValueError("router temperatures must be positive")
        if float(self.router_temperature_min) > float(self.router_temperature):
            raise ValueError("router_temperature_min must not exceed router_temperature")
        if float(self.router_surrogate_scale) < 0.0:
            raise ValueError("router_surrogate_scale must be non-negative")
        if not 0.0 <= float(self.retrieval_batch_probability) <= 1.0:
            raise ValueError("retrieval_batch_probability must lie in [0, 1]")
        if not isinstance(self.router_gumbel_noise, bool):
            raise TypeError("router_gumbel_noise must be a bool")
        if self.enabled:
            if self.memory_length < self.block_size:
                raise ValueError("enabled memory context requires at least one memory block")
            if self.distant_memory_length % self.block_size != 0:
                raise ValueError("external searchable memory must be divisible by block_size")
            if self.searchable_blocks < self.top_k_blocks:
                raise ValueError("top_k_blocks exceeds the number of complete memory blocks")

    @property
    def distant_memory_length(self) -> int:
        """Number of tokens physically stored outside the 4k working window."""
        if self.integration_mode in {
            "terminal_landmark", "routed_prefix", "historical_read",
            "direct_full_history",
        }:
            return int(self.memory_length) - int(self.target_length)
        return int(self.memory_length)

    @property
    def searchable_blocks(self) -> int:
        return int(self.distant_memory_length) // int(self.block_size)

    @property
    def retrieved_length(self) -> int:
        return int(self.block_size) * int(self.top_k_blocks)

    @property
    def active_length(self) -> int:
        if self.integration_mode == "routed_prefix":
            return int(self.retrieved_length) + int(self.target_length)
        # 0058A external memory is read into each current token; 0058C keeps
        # history K/V-only, so neither appends history to the deep sequence.
        return int(self.target_length)

    @property
    def source_input_length(self) -> int:
        """Input rows consumed by one hierarchical-memory sample.

        In 0058C terminal-landmark mode ``memory_length`` is the *total causal
        horizon*, including the current working window.  The sampler still reads
        one additional corpus token to provide the terminal next-token label.
        """
        if self.integration_mode in {
            "terminal_landmark", "routed_prefix", "historical_read",
            "direct_full_history",
        }:
            return int(self.memory_length)
        return int(self.memory_length) + int(self.target_length)


def _coerce_memory_context(value):
    if value is None:
        return MemoryContextConfig(enabled=False)
    if isinstance(value, MemoryContextConfig):
        return value
    if isinstance(value, dict):
        return MemoryContextConfig(**value)
    raise TypeError("memory_context must be MemoryContextConfig-compatible")


@dataclass(frozen=True)
class DualResolutionConfig:
    """Configuration for block-compressed dual-resolution self-attention."""

    enabled: bool = False
    block_size: int = 128
    local_window: int = 512
    compression_dim: int = 512
    compression_heads: int = 8
    compression_depth: int = 1
    compression_block_chunk: int = 64
    max_blocks: int = 512
    global_query_chunk: int = 64
    # Rebuild attention probabilities during backward instead of retaining
    # potentially multi-GiB per-layer score arrays at long contexts.
    recompute_attention_probs: bool = True
    compression_mode: str = "transformer"
    long_local_window: int = 512
    long_local_heads: int = 0
    summaries_per_block: int = 1
    global_heads: int = 16
    global_head_dim: int = 64
    global_enabled: bool = True
    pool_position_bias: bool = True
    # 0102Z: fixed-phase, stride-16 exact-token retrieval; no new weights.
    sparse_retrieval_stride: int = 0  # 0 = legacy Model B
    sparse_retrieval_head: int = 1
    sparse_retrieval_phase: int = -1  # per-layer; -1 disables retrieval in that layer
    sparse_retrieval_layers: tuple = ()  # model-level layer schedule (0-based)
    # Model B local/global branch topology (execution semantics, not geometry).
    # "legacy": the historical sequential graph where the global branch consumes
    #   residual + local_delta, so pool/global gradients flow back through the
    #   local output and the identity residual.
    # "parallel": both branches consume the same pre-attention normalized block
    #   input, so the global branch has no local-output dependency.
    # The default is the pre-fork semantics so a checkpoint written before this
    # field existed keeps the architecture its weights were trained under.  The
    # canonical Model B presets select "parallel" explicitly.
    attention_branch_mode: str = "legacy"

    def __post_init__(self):
        # JSON restores sequences as lists. Canonicalize this architecture
        # identity field before validation and checkpoint comparisons.
        layers = self.sparse_retrieval_layers
        if not isinstance(layers, (tuple, list)):
            raise TypeError("sparse_retrieval_layers must be a list or tuple")
        object.__setattr__(self, "sparse_retrieval_layers", tuple(layers))
        if not isinstance(self.enabled, bool):
            raise TypeError("dual-resolution enabled must be a bool")
        if not isinstance(self.recompute_attention_probs, bool):
            raise TypeError("recompute_attention_probs must be a bool")
        if not isinstance(self.compression_mode, str):
            raise TypeError("compression_mode must be a string")
        if self.compression_mode not in {"transformer", "matrix_pool", "local_sparse"}:
            raise ValueError("invalid dual-resolution compression mode")
        if self.compression_mode == "local_sparse" and (self.global_enabled or self.global_heads):
            raise ValueError("local_sparse has no global attention")
        if not isinstance(self.global_enabled, bool):
            raise TypeError("global_enabled must be a bool")
        if not isinstance(self.attention_branch_mode, str):
            raise TypeError(
                "attention_branch_mode must be a string, one of: "
                + ", ".join(ATTENTION_BRANCH_MODES)
            )
        if self.attention_branch_mode not in ATTENTION_BRANCH_MODES:
            raise ValueError(
                "attention_branch_mode must be one of: "
                + ", ".join(ATTENTION_BRANCH_MODES)
                + f" (got {self.attention_branch_mode!r})"
            )
        if not isinstance(self.pool_position_bias, bool):
            raise TypeError("pool_position_bias must be a bool")
        for name, value in {
            "block_size": self.block_size,
            "local_window": self.local_window,
            "compression_dim": self.compression_dim,
            "compression_heads": self.compression_heads,
            "compression_depth": self.compression_depth,
            "compression_block_chunk": self.compression_block_chunk,
            "max_blocks": self.max_blocks,
            "global_query_chunk": self.global_query_chunk,
        }.items():
            if int(value) != value or int(value) <= 0:
                raise ValueError(f"{name} must be a positive integer")
        for name, value in {
            "long_local_window": self.long_local_window,
            "summaries_per_block": self.summaries_per_block,
            "global_head_dim": self.global_head_dim,
        }.items():
            if not isinstance(value, int) or isinstance(value, bool):
                raise TypeError(f"{name} must be an integer")
            if value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        for name, value in {
            "long_local_heads": self.long_local_heads,
            "global_heads": self.global_heads,
        }.items():
            if not isinstance(value, int) or isinstance(value, bool):
                raise TypeError(f"{name} must be an integer")
            if value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        if not isinstance(self.sparse_retrieval_stride, int) or self.sparse_retrieval_stride < 0:
            raise ValueError("sparse_retrieval_stride must be a nonnegative integer")
        if self.sparse_retrieval_stride and self.sparse_retrieval_stride != 16:
            raise ValueError("initial sparse Model B implementation requires stride=16")
        if not isinstance(self.sparse_retrieval_head, int) or not 0 <= self.sparse_retrieval_head < 16:
            raise ValueError("sparse_retrieval_head must be in [0,16)")
        if self.sparse_retrieval_stride and self.sparse_retrieval_head < self.long_local_heads:
            raise ValueError("sparse retrieval cannot replace the 4096-token head")
        if self.sparse_retrieval_phase != -1 and not (0 <= self.sparse_retrieval_phase < self.sparse_retrieval_stride):
            raise ValueError("sparse phase must be -1 or in [0,stride)")
        if len(set(self.sparse_retrieval_layers)) != len(self.sparse_retrieval_layers):
            raise ValueError("duplicate sparse retrieval layers")
        if len(self.sparse_retrieval_layers) > 16:
            raise ValueError("at most sixteen distinct sparse retrieval phases")
        if any(not isinstance(layer, int) or layer < 0 for layer in self.sparse_retrieval_layers):
            raise ValueError("sparse layer indices must be nonnegative integers")
        if self.sparse_retrieval_stride and self.compression_mode not in {"matrix_pool", "local_sparse"}:
            raise ValueError("sparse retrieval requires matrix_pool or local_sparse")
        if self.local_window < self.block_size:
            raise ValueError("local_window must be at least block_size")
        if self.local_window % self.block_size != 0:
            raise ValueError("local_window must be divisible by block_size")
        if self.long_local_window < self.local_window:
            raise ValueError("long_local_window must be at least local_window")
        if self.global_enabled and self.global_heads <= 0:
            raise ValueError("global_heads must be positive when global attention is enabled")
        if self.compression_dim % self.compression_heads != 0:
            raise ValueError("compression_dim must be divisible by compression_heads")


def attention_branch_mode_override(environ=None):
    """Explicit Model B architectural override, or None when nothing is selected.

    ``MINI_LLM_MATRIX_POOL_PARALLEL_BRANCHES`` is retained only as a
    backward-compatible way to *select* an architecture (for example to continue
    a pre-fork Model B checkpoint on the parallel graph).  It is read-only input:
    this repository never writes it, so an override cannot leak into models
    instantiated later in the same process.
    """
    env = os.environ if environ is None else environ
    raw = env.get(ATTENTION_BRANCH_MODE_ENV)
    if raw is None or not str(raw).strip():
        return None
    value = str(raw).strip().lower()
    if value in {"1", "true", "yes", "on", "parallel"}:
        return "parallel"
    if value in {"0", "false", "no", "off", "legacy"}:
        return "legacy"
    raise ValueError(
        f"{ATTENTION_BRANCH_MODE_ENV} must select 'legacy' or 'parallel' "
        "(accepted spellings: 0, 1, true, false, yes, no, on, off)"
    )


def resolve_attention_branch_mode(config, *, environ=None):
    """Return `config` with Model B's attention branch mode explicitly resolved.

    Precedence: an explicit environment override, then the mode recorded by the
    configuration (which defaults to the pre-fork ``"legacy"`` for checkpoints
    written before the field existed, and ``"parallel"`` for the canonical Model
    B presets).  The returned configuration reports the graph the constructed
    model will actually execute, so the environment can never select an
    architecture the configuration denies.  ``os.environ`` is never modified and
    already-resolved configurations are returned unchanged.
    """
    dual = getattr(config, "dual_resolution", config)
    recorded = getattr(dual, "attention_branch_mode", "legacy")
    selected = attention_branch_mode_override(environ) or recorded
    if selected == recorded:
        return config
    resolved = replace(dual, attention_branch_mode=selected)
    if dual is config:
        return resolved
    return replace(config, dual_resolution=resolved)


def _attention_branch_notice(original, selected, *, pre_fork):
    """One informative notice per deserialized Model B configuration."""
    if pre_fork and selected == original:
        print(
            "WARNING: Model B checkpoint predates the attention-branch fork.\n"
            f"  Original attention architecture: {original}\n"
            f"  Selected attention architecture: {selected} (preserved)\n"
            f"  Set {ATTENTION_BRANCH_MODE_ENV}=1 to continue this model on the "
            "parallel architecture."
        )
    else:
        print(
            "WARNING: "
            + ("Legacy Model B checkpoint detected." if pre_fork
               else "Model B attention architecture override.")
            + "\n"
            f"  Original attention architecture: {original}\n"
            f"  Selected attention architecture: {selected}\n"
            "  This is an intentional architectural fork.\n"
            f"  Subsequent checkpoints will record attention_branch_mode={selected}."
        )


def _dual_resolution_from_mapping(value):
    """Rebuild a serialized DualResolutionConfig and resolve its branch mode.

    A mapping without ``attention_branch_mode`` predates the parallel-branch
    fork, so the architecture it actually executed is the pre-fork ``legacy``
    graph; interpreting it as ``parallel`` silently would change the model.
    """
    recorded = value.get("attention_branch_mode")
    resolved = resolve_attention_branch_mode(DualResolutionConfig(**value))
    if resolved.enabled and resolved.compression_mode == "matrix_pool":
        original = "legacy" if recorded is None else recorded
        if original != resolved.attention_branch_mode or recorded is None:
            _attention_branch_notice(original, resolved.attention_branch_mode,
                                     pre_fork=recorded is None)
    return resolved


def native_full_sequence_capacity(config):
    """Architectural limit for native no-cache scoring, independent of the training window.

    Return None for models without a supported dual-resolution full-sequence path.
    """
    dual = getattr(config, 'dual_resolution', None)
    if not getattr(dual, 'enabled', False):
        return None
    mode = getattr(dual, 'compression_mode', None)
    if mode == 'matrix_pool' or (mode == 'local_sparse' and getattr(config, 'is_model_d', False)):
        return int(dual.block_size) * int(dual.max_blocks)
    return None


def _coerce_dual_resolution(value):
    if value is None:
        return DualResolutionConfig(enabled=False)
    if isinstance(value, DualResolutionConfig):
        return value
    if isinstance(value, dict):
        return _dual_resolution_from_mapping(value)
    raise TypeError("dual_resolution must be DualResolutionConfig-compatible")


@dataclass(frozen=True)
class ModelConfig:
    # Tokenizer vocabulary size (separate from model vocab for flexibility)
    tokenizer_vocab_size: int = 16_384

    # Model configuration
    context_length: int = 1_024

    # Backward compatibility: vocab_size is an alias for tokenizer_vocab_size
    @property
    def vocab_size(self) -> int:
        """Backward compatible alias for tokenizer_vocab_size."""
        return self.tokenizer_vocab_size

    n_layers: int = 8
    d_model: int = 384
    n_q_heads: int = 6
    n_kv_heads: int = 2
    d_head: int = 64

    n_experts: int = 6
    top_k: int = 2
    d_ff: int = 1_024
    # Dense SwiGLU has no expert router or dispatch; default preserves MoE.
    ffn_mode: str = "moe"
    block_order: str = "attention_ffn"
    convolution_window: int = 16
    convolution_projection_dim: int = 64  # Per group for Model D.
    convolution_groups: int = 1
    sparse_attention_phases: tuple[int, ...] = ()
    sparse_attention_phase_schedule: tuple[tuple[int, ...], ...] = ()
    dense_ffn_chunk_tokens: int = 4096
    convolution_experts: int = 8
    convolution_top_k: int = 2
    moe_chunk_size: int = 4096
    initialization_mode: str = "scratch"
    grouped_migration_routing: bool = False
    model_c_source_checkpoint: str | None = None
    model_c_inherited_supervised_tokens: int | None = None
    # Output projection reuses embedding.W.T; saved/optimized only once.
    tie_embeddings: bool = False

    rope_base: float = 10_000.0
    rms_eps: float = 1e-6

    init_std: float = 0.02
    init_cutoff: float = 3.0
    router_logit_std: float = 0.01

    dtype: str = "float32"

    # ``None`` preserves the original full-causal GQA implementation on every
    # layer. Otherwise provide one AttentionLayerConfig per Transformer layer.
    attention_layers: tuple | None = None

    # 0100: optional independent full-causal-history heads, zero-based layer indices.
    # Existing ensemble presets/checkpoints keep these disabled until migrated.
    full_history_layers: tuple = ()

    # 0064B progressive-depth training.  ``n_layers`` remains the maximum/final
    # architecture depth.  When enabled, only the first
    # ``progressive_initial_layers`` blocks execute initially; later blocks are
    # independently initialized but remain outside forward/backward/optimizer
    # work until explicitly activated.
    progressive_depth: bool = False
    progressive_initial_layers: int = 1

    # Optional top-level memory selector.  This is deliberately separate from
    # per-layer sparse/retrieval attention: long addressable history is reduced
    # to a bounded active sequence *before* the expensive Transformer trunk.
    memory_context: MemoryContextConfig = field(default_factory=MemoryContextConfig)

    # Optional block-compressed long-context attention. Disabled configurations
    # preserve the historical attention implementation and parameter layout.
    dual_resolution: DualResolutionConfig = field(default_factory=DualResolutionConfig)


    def __post_init__(self):
        object.__setattr__(
            self, "memory_context", _coerce_memory_context(self.memory_context)
        )
        object.__setattr__(
            self, "dual_resolution", _coerce_dual_resolution(self.dual_resolution)
        )
        selected = tuple(int(i) for i in self.full_history_layers)
        if len(set(selected)) != len(selected) or any(
            i < 0 or i >= self.n_layers for i in selected
        ):
            raise ValueError("full_history_layers must contain unique valid zero-based indices")
        if selected and (
            not self.memory_context.enabled
            or self.memory_context.integration_mode not in {
                "historical_read", "direct_full_history"
            }
        ):
            raise ValueError(
                "full-history heads require historical_read or direct_full_history memory context"
            )
        if (self.memory_context.integration_mode == "direct_full_history" and
                selected != tuple(range(self.n_layers))):
            raise ValueError(
                "direct_full_history replaces head zero in every Transformer layer"
            )
        object.__setattr__(self, "full_history_layers", selected)
        if self.dual_resolution.enabled:
            if self.memory_context.enabled:
                raise ValueError(
                    "dual-resolution attention cannot be combined with hierarchical memory"
                )
            if self.attention_layers is not None:
                raise ValueError(
                    "dual-resolution attention cannot be combined with attention_layers"
                )
            if self.context_length % self.dual_resolution.block_size != 0:
                raise ValueError(
                    "dual-resolution context_length must be divisible by block_size"
                )
            if self.context_length > (
                self.dual_resolution.block_size * self.dual_resolution.max_blocks
            ):
                raise ValueError(
                    "dual-resolution context_length exceeds block_size * max_blocks"
                )
            if self.dual_resolution.local_window > self.context_length:
                raise ValueError(
                    "dual-resolution local_window must not exceed context_length"
                )
        if self.n_q_heads * self.d_head != self.d_model:
            raise ValueError("n_q_heads * d_head must equal d_model.")
        if self.n_q_heads % self.n_kv_heads != 0:
            raise ValueError("n_q_heads must be divisible by n_kv_heads.")
        if not (1 <= self.top_k <= self.n_experts):
            raise ValueError("top_k must satisfy 1 <= top_k <= n_experts.")
        if not isinstance(self.tie_embeddings, bool):
            raise TypeError("tie_embeddings must be a bool")
        if self.ffn_mode not in {"moe", "dense", "granular"}:
            raise ValueError("invalid FFN mode")
        if self.block_order not in {"attention_ffn", "convolution_first_alternating", "convolution_first_dense"}:
            raise ValueError("invalid block order")
        phases = tuple(self.sparse_attention_phases)
        phase_schedule = tuple(tuple(row) for row in self.sparse_attention_phase_schedule)
        object.__setattr__(self, "sparse_attention_phases", phases)
        object.__setattr__(self, "sparse_attention_phase_schedule", phase_schedule)
        dual = self.dual_resolution
        if self.is_model_d and dual.sparse_retrieval_stride > 0:
            model_b_phase_order = (0, 8, 4, 12, 2, 10, 6, 14,
                                   1, 9, 5, 13, 3, 11, 7, 15)
            if dual.sparse_retrieval_stride != len(model_b_phase_order):
                raise ValueError("Model D sparse phase schedule requires stride 16")
            phase_schedule = tuple(
                tuple(model_b_phase_order[(layer + head_offset) % len(model_b_phase_order)]
                      for head_offset in range(len(phases)))
                for layer in range(self.n_layers)
            )
            object.__setattr__(self, "sparse_attention_phase_schedule", phase_schedule)
        if self.is_model_d != (dual.compression_mode == "local_sparse"):
            raise ValueError("local_sparse attention requires the Model D block order")
        if self.is_model_d:
            if (self.ffn_mode != "dense" or self.n_q_heads != self.n_kv_heads
                    or not self.tie_embeddings or not dual.enabled or not dual.sparse_retrieval_stride
                    or dual.sparse_retrieval_layers or dual.sparse_retrieval_phase != -1
                    or self.initialization_mode != "scratch"):
                raise ValueError("Model D requires dense FFNs, independent KV, tied embeddings and scratch initialization")
            if (not phases or len(set(phases)) != len(phases)
                    or any(type(p) is not int or not 0 <= p < dual.sparse_retrieval_stride for p in phases)
                    or len(phases) + dual.long_local_heads >= self.n_q_heads):
                raise ValueError("invalid Model D sparse phases or head allocation")
            if phase_schedule and (
                    len(phase_schedule) != self.n_layers
                    or any(len(row) != len(phases) or len(set(row)) != len(row)
                           or any(type(p) is not int or not 0 <= p < dual.sparse_retrieval_stride for p in row)
                           for row in phase_schedule)):
                raise ValueError("invalid Model D per-layer sparse phase schedule")
            if (self.convolution_groups < 1 or self.d_model % self.convolution_groups
                    or self.convolution_window < 2 or self.convolution_projection_dim < 1
                    or self.d_ff < 1 or self.dense_ffn_chunk_tokens < 1):
                raise ValueError("invalid Model D convolution or FFN dimensions")

        if self.is_model_c != (self.ffn_mode == "granular"):
            raise ValueError("granular FFNs require the Model C block order")
        if self.is_model_c:
            dual = self.dual_resolution
            if (not dual.enabled or dual.compression_mode != "matrix_pool"
                    or dual.attention_branch_mode != "parallel" or not dual.global_enabled
                    or self.n_q_heads != self.n_kv_heads or not self.tie_embeddings
                    or self.progressive_depth):
                raise ValueError("Model C requires parallel matrix-pool attention, independent KV and tied embeddings")
            if (self.convolution_window < 2 or self.convolution_projection_dim < 1
                    or self.d_ff < 1 or self.moe_chunk_size < 1
                    or not 1 <= self.convolution_top_k <= self.convolution_experts):
                raise ValueError("invalid Model C convolution or expert dimensions")
            if self.grouped_migration_routing and self.n_experts % self.top_k:
                raise ValueError("grouped migration routing requires equal expert groups")
        if self.ffn_mode == "dense":
            if (self.n_experts, self.top_k) != (1, 1):
                raise ValueError("dense FFN requires n_experts=1 and top_k=1")
            if self.progressive_depth:
                raise ValueError("dense FFN does not support progressive residual gating")
        if not isinstance(self.progressive_depth, bool):
            raise TypeError("progressive_depth must be a bool")
        if (
            int(self.progressive_initial_layers) != self.progressive_initial_layers
            or not 1 <= int(self.progressive_initial_layers) <= int(self.n_layers)
        ):
            raise ValueError(
                "progressive_initial_layers must be an integer in [1, n_layers]"
            )
        if (
            self.progressive_depth
            and self.memory_context.enabled
            and self.memory_context.integration_mode == "terminal_landmark"
        ):
            raise ValueError(
                "progressive depth is not yet supported with terminal_landmark "
                "memory; use routed_prefix/pretransformer_read or disable "
                "progressive depth"
            )

        if self.attention_layers is not None:
            layers = tuple(
                _coerce_attention_layer(layer) for layer in self.attention_layers
            )
            if len(layers) != self.n_layers:
                raise ValueError(
                    "attention_layers must contain exactly one entry per model layer"
                )
            for layer_index, layer in enumerate(layers):
                if len(layer.heads) != self.n_q_heads:
                    raise ValueError(
                        f"attention layer {layer_index} must define exactly "
                        f"{self.n_q_heads} query heads"
                    )
                retrieval_groups = {}
                for head in layer.heads:
                    if not isinstance(head, RetrievalAttentionConfig):
                        continue
                    previous = retrieval_groups.setdefault(
                        head.group, head.context_router
                    )
                    if previous != head.context_router:
                        raise ValueError(
                            f"retrieval group {head.group!r} in layer {layer_index} "
                            "must use one shared ContextRouterConfig"
                        )
                for group_name, router_config in retrieval_groups.items():
                    group_size = sum(
                        isinstance(head, RetrievalAttentionConfig)
                        and head.group == group_name
                        for head in layer.heads
                    )
                    if router_config.num_queries not in {1, group_size}:
                        raise ValueError(
                            f"retrieval group {group_name!r} in layer {layer_index} "
                            "requires num_queries=1 or num_queries equal to the "
                            f"group head count ({group_size})"
                        )
            object.__setattr__(self, "attention_layers", layers)

    @property
    def is_model_c(self):
        return self.block_order == "convolution_first_alternating"

    @property
    def is_model_d(self):
        return self.block_order == "convolution_first_dense"

    def estimated_parameter_count(self, active_layers: int | None = None) -> int:
        """Return the exact trainable-array element count for this config.

        ``active_layers`` is a 0064B convenience for estimating the optimizer
        subset of a progressive-depth run.  It never changes the stored model
        size: inactive blocks still exist in the checkpoint/model parameter
        arrays, but do not receive optimizer state until activated.

        The calculation mirrors the explicit modules without allocating model
        tensors.  This is useful for preflighting large MoE presets before
        committing several GiB of GPU/host memory.
        """
        d = int(self.d_model)
        kv_width = int(self.n_kv_heads) * int(self.d_head)
        if active_layers is None:
            layer_count = int(self.n_layers)
        else:
            layer_count = int(active_layers)
            if not 1 <= layer_count <= int(self.n_layers):
                raise ValueError("active_layers must lie in [1, n_layers]")

        # Tied models register only embedding.W; output reads its transpose.
        total = (1 if self.tie_embeddings else 2) * int(self.vocab_size) * d + d

        for layer_index in range(layer_count):
            if layer_index in self.full_history_layers:
                total += 4 * d * int(self.d_head)

            # Two RMSNorm scales per Transformer block.
            total += 2 * d

            # Q, K, V and output attention projections.  Q width equals d_model.
            total += 2 * d * d + 2 * d * kv_width

            if self.dual_resolution.enabled:
                dual = self.dual_resolution
                if dual.compression_mode == "transformer":
                    dc = int(dual.compression_dim)
                    depth = int(dual.compression_depth)
                    # Wdown/Wup; compression-depth Q/K/V/O + norm; pooling query
                    # and pooling K/V/O. At depth=1 (before summary K/V/gate)
                    # this is 2*d*dc + 7*dc^2 + 3*dc.
                    total += 2 * d * dc
                    total += depth * (4 * dc * dc + dc)
                    # Pool: K/V/O matrices, norm gamma AND pooling query.
                    total += 3 * dc * dc + 2 * dc
                    # Dedicated summary K/V projections plus bias-free head gates.
                    # The trainable operator registers no gate bias.
                    total += 2 * d * kv_width
                    total += d * int(self.n_q_heads)
                elif dual.compression_mode == "matrix_pool":
                    summaries = int(dual.summaries_per_block)
                    total += d * summaries
                    if dual.pool_position_bias:
                        total += int(dual.block_size) * summaries
                    if dual.global_enabled:
                        total += (
                            4 * d * int(dual.global_heads) * int(dual.global_head_dim)
                        )

            # Dense FFN has one SwiGLU and NO router; MoE retains old count.
            if self.is_model_c:
                experts = self.n_experts + self.convolution_experts
                total += experts * (d + 3 * d * self.d_ff)
                total += 2 * d * self.convolution_projection_dim + self.convolution_window - 1
                total += 2 * d  # Convolution and convolution-MoE norms.
            elif self.ffn_mode == "dense":
                total += 3 * d * int(self.d_ff)
                if self.is_model_d:
                    total += 3 * d * self.d_ff + 2 * d
                    total += self.convolution_groups * (
                        2 * d * self.convolution_projection_dim + self.convolution_window - 1
                    )
                    total += d * (self.convolution_window - 1)
            else:
                total += d * int(self.n_experts) + int(self.n_experts)
                total += int(self.n_experts) * 3 * d * int(self.d_ff)

            if self.progressive_depth:
                # Learned attention/MLP residual gates (0064A/0064B).
                total += 2

            if self.attention_layers is not None:
                # Retrieval heads with the same group share one ContextRouter.
                groups = {}
                for head in self.attention_layers[layer_index].heads:
                    if isinstance(head, RetrievalAttentionConfig):
                        groups.setdefault(head.group, head.context_router)
                for router in groups.values():
                    total += d * int(router.num_queries) * int(router.router_dim)
                    total += d * int(router.router_dim)
                    if router.query_pooling == "learned":
                        total += d
                    if router.history_pooling == "learned":
                        total += d

        memory = self.memory_context
        if memory.enabled:
            parameter_free_memory = memory.integration_mode in {
                "historical_read", "direct_full_history"
            }
            if not parameter_free_memory:
                total += 2 * d * int(memory.router_dim)
            if not parameter_free_memory and memory.query_pooling == "learned":
                total += d
            if not parameter_free_memory and memory.history_pooling == "learned":
                total += d
            read_q = int(memory.read_heads) * int(self.d_head)
            read_kv = int(memory.read_kv_heads) * int(self.d_head)
            if memory.integration_mode == "terminal_landmark":
                # RMSNorm scale + compact historical K/V adapter. The terminal
                # query reuses the selected Transformer's existing Q projection.
                total += d + 2 * d * read_kv
            elif memory.integration_mode == "pretransformer_read":
                total += d * read_q + 2 * d * read_kv + read_q * d
            elif memory.integration_mode == "historical_read":
                # Shared 128-wide block transformer, FFN, three 64-wide
                # historical projections, and scalar gates per scheduled head.
                from mini_llm.ops.historical_schedule import historical_slots
                total += d * 128 + 2 * 128 + 128 * 384 + 128 * 128
                total += 3 * 128 * 512 + 7 * 128 * int(self.d_head)
                total += sum(len(layer) for layer in historical_slots(self.n_layers, self.n_q_heads))
            # routed_prefix needs no reader/adapter parameters: exact selected
            # token embeddings enter the ordinary Transformer residual stream.

        return int(total)

    @property
    def residual_init_std(self) -> float:
        return self.init_std / ((4.0 if self.is_model_d else 2.0) * self.n_layers) ** 0.5

    @property
    def router_init_std(self) -> float:
        return self.router_logit_std / (self.d_model ** 0.5)

    @classmethod
    def tiny_inspection(cls):
        return cls(
            tokenizer_vocab_size=256,
            context_length=16,
            n_layers=1,
            d_model=16,
            n_q_heads=2,
            n_kv_heads=1,
            d_head=8,
            n_experts=3,
            top_k=2,
            d_ff=32,
        )

    @classmethod
    def micro_debug(cls):
        """Micro model: ~500K params, for quick debugging."""
        return cls(
            tokenizer_vocab_size=8192*2,
            context_length=32,
            n_layers=2,
            d_model=32,
            n_q_heads=2,
            n_kv_heads=1,
            d_head=16,
            n_experts=2,
            top_k=1,
            d_ff=64,
        )

    @classmethod
    def mini(cls):
        """Mini model: ~12M params, good for initial experiments."""
        return cls(
            tokenizer_vocab_size=8192*2,
            context_length=512,
            n_layers=8,
            d_model=256,
            n_q_heads=4,
            n_kv_heads=2,
            d_head=64,
            n_experts=6,
            top_k=2,
            d_ff=768,
        )

    @classmethod
    def small(cls):
        """Small model: ~53M params (current default)."""
        return cls(
            tokenizer_vocab_size=8192*2,
            context_length=512,
            n_layers=8,
            d_model=384,
            n_q_heads=6,
            n_kv_heads=2,
            d_head=64,
            n_experts=6,
            top_k=2,
            d_ff=1_024,
        )

    @classmethod
    def medium(cls):
        """Medium model: ~120M params."""
        return cls(
            tokenizer_vocab_size=8192*2,
            context_length=512,
            n_layers=8,
            d_model=512,
            n_q_heads=8,
            n_kv_heads=2,
            d_head=64,
            n_experts=6,
            top_k=2,
            d_ff=1_536,
        )
    @classmethod
    def medium_context_4k(cls):
        """Medium long-context experiment with all sparse head types.

        This is the first end-to-end context-expansion training preset.  It
        keeps the existing medium trunk/MoE dimensions while using a 65,280
        token vocabulary and a 4k training context.  Every layer uses:

        - 4 exact local heads (1k window)
        - 1 dilated head (4k span, dilation 4)
        - 1 deterministic global sparse head (stride 128)
        - 2 learned retrieval heads sharing one two-query context router

        The shorter windows are intentional for the initial 4k validation
        stage.  They keep retrieval active over a substantial fraction of the
        sequence while exercising the same mechanisms that will later be
        scaled to 8k/16k/32k contexts.
        """
        router = ContextRouterConfig(
            history_block_size=128,
            routing_stride=128,
            query_window=512,
            router_dim=32,
            top_k_blocks=4,
            exclude_recent_tokens=1_024,
            query_pooling="learned",
            history_pooling="mean",
            num_queries=2,
            router_weight_mode="logit_bias",
            router_weight_scale=1.0,
        )
        layer_attention = AttentionLayerConfig(
            heads=(
                LocalAttentionConfig(window=1_024),
                LocalAttentionConfig(window=1_024),
                LocalAttentionConfig(window=1_024),
                LocalAttentionConfig(window=1_024),
                DilatedAttentionConfig(window=4_096, dilation=4, offset=0),
                GlobalSparseAttentionConfig(
                    stride=128, offset=0, include_current=True
                ),
                RetrievalAttentionConfig(router, group="far"),
                RetrievalAttentionConfig(router, group="far"),
            )
        )
        return cls(
            tokenizer_vocab_size=65_280,
            context_length=4_096,
            n_layers=8,
            d_model=512,
            n_q_heads=8,
            n_kv_heads=2,
            d_head=64,
            n_experts=6,
            top_k=2,
            d_ff=1_536,
            attention_layers=tuple(layer_attention for _ in range(8)),
        )

    @classmethod
    def moe_525m_context_4k(cls):
        """~525.6M-parameter 4k MoE scaling preset.

        The active trunk is deliberately identical to ``medium_context_4k``:
        8 layers, d_model=512, d_ff=1536 and top-2 routing.  Capacity is scaled
        by increasing the expert pool from 6 to 24, so activation geometry and
        per-token expert FLOPs remain close to the validated 185M model while
        total parameter/state memory grows by ~2.8x.
        """
        base = cls.medium_context_4k()
        return cls(
            tokenizer_vocab_size=base.tokenizer_vocab_size,
            context_length=base.context_length,
            n_layers=base.n_layers,
            d_model=base.d_model,
            n_q_heads=base.n_q_heads,
            n_kv_heads=base.n_kv_heads,
            d_head=base.d_head,
            n_experts=24,
            top_k=base.top_k,
            d_ff=base.d_ff,
            rope_base=base.rope_base,
            rms_eps=base.rms_eps,
            init_std=base.init_std,
            init_cutoff=base.init_cutoff,
            router_logit_std=base.router_logit_std,
            dtype=base.dtype,
            attention_layers=base.attention_layers,
        )

    @classmethod
    def moe_1b_context_4k(cls):
        """~978.7M-parameter near-1B 4k MoE stress-test preset.

        As with the 525M preset, the active top-2 path stays 512-wide and
        8 layers deep.  Forty-eight experts raise total capacity to just under
        one billion parameters without multiplying the routed activation size.
        This preset is intended first as a memory/throughput scaling test; long
        training should also monitor expert utilization because the current MoE
        does not yet add an explicit load-balancing auxiliary loss.
        """
        base = cls.medium_context_4k()
        return cls(
            tokenizer_vocab_size=base.tokenizer_vocab_size,
            context_length=base.context_length,
            n_layers=base.n_layers,
            d_model=base.d_model,
            n_q_heads=base.n_q_heads,
            n_kv_heads=base.n_kv_heads,
            d_head=base.d_head,
            n_experts=48,
            top_k=base.top_k,
            d_ff=base.d_ff,
            rope_base=base.rope_base,
            rms_eps=base.rms_eps,
            init_std=base.init_std,
            init_cutoff=base.init_cutoff,
            router_logit_std=base.router_logit_std,
            dtype=base.dtype,
            attention_layers=base.attention_layers,
        )

    @classmethod
    def _wide_500m_sparse_context(cls, context_length: int):
        """~500M wide/deep sparse-context model with only six experts.

        Unlike :meth:`moe_525m_context_4k`, this family spends its parameter
        budget on a wider/deeper shared trunk instead of a larger expert pool:

        - 12 Transformer layers (vs. 8)
        - d_model=768 / 12 query heads / 3 KV heads
        - d_ff=2304
        - 6 experts, top-2 routing

        The five context presets share *identical parameter shapes* and use the
        same RoPE base so model weights are architecture-compatible across the
        4k -> 8k -> 16k -> 32k -> 64k ladder.  Sparse attention work per token
        is kept bounded as context grows: local and retrieval spans stay fixed,
        while dilation and global-anchor stride grow with the requested context.
        """
        context_length = int(context_length)
        if context_length not in {4_096, 8_192, 16_384, 32_768, 65_536}:
            raise ValueError(
                "wide 500M sparse-context presets support 4k/8k/16k/32k/64k"
            )

        # Bound *implementation* complexity as well as mathematical sparsity.
        #
        # The current dilated kernel decomposes work into one residue phase per
        # dilation value.  Letting dilation grow to 256 at 64k therefore turns
        # the 4-phase 4k fast path into hundreds of small launches even though
        # the number of useful key slots stays small.  Keep the medium-range
        # dilated span at <=8k and cap dilation at 32; the deterministic global
        # and learned retrieval heads provide the truly long-range 16k-64k
        # connectivity.
        local_window = 1_024 if context_length <= 8_192 else (
            512 if context_length <= 32_768 else 256
        )
        if context_length <= 4_096:
            dilated_window, dilation = 4_096, 4
        elif context_length <= 8_192:
            dilated_window, dilation = 8_192, 8
        elif context_length <= 16_384:
            dilated_window, dilation = 8_192, 16
        else:
            dilated_window, dilation = 8_192, 32

        # Keep ~64 global anchors across the full sequence.  Retrieval routing
        # is refreshed progressively less often as context grows so the number
        # of route decisions stays O(10^2), not proportional to every token.
        global_stride = max(128, context_length // 64)
        if context_length <= 8_192:
            routing_stride = 128
        elif context_length <= 16_384:
            routing_stride = 256
        elif context_length <= 32_768:
            routing_stride = 512
        else:
            routing_stride = 1_024

        # The learned query pool previously grew to 2048 tokens at 64k and
        # materialized a large [B,R,W,D] gather in every layer (and again during
        # checkpoint replay).  A bounded recent summary is sufficient for the
        # route-selection role and avoids that superlinear orchestration cost.
        query_window = 512 if context_length <= 16_384 else 1_024
        exclude_recent = max(1_024, context_length // 16)

        router = ContextRouterConfig(
            history_block_size=128,
            routing_stride=routing_stride,
            query_window=query_window,
            router_dim=32,
            top_k_blocks=4,
            exclude_recent_tokens=exclude_recent,
            query_pooling="learned",
            history_pooling="mean",
            num_queries=2,
            router_weight_mode="logit_bias",
            router_weight_scale=1.0,
        )

        # 12 heads: 6 local, 2 dilated, 2 deterministic global, 2 learned
        # retrieval.  The two global heads use complementary anchor phases.
        # Dilated heads intentionally share one phase so the current grouped
        # fast path can process both heads together efficiently.
        layer_attention = AttentionLayerConfig(
            heads=(
                LocalAttentionConfig(window=local_window),
                LocalAttentionConfig(window=local_window),
                LocalAttentionConfig(window=local_window),
                LocalAttentionConfig(window=local_window),
                LocalAttentionConfig(window=local_window),
                LocalAttentionConfig(window=local_window),
                DilatedAttentionConfig(
                    window=dilated_window, dilation=dilation, offset=0
                ),
                DilatedAttentionConfig(
                    window=dilated_window, dilation=dilation, offset=0
                ),
                GlobalSparseAttentionConfig(
                    stride=global_stride, offset=0, include_current=True
                ),
                GlobalSparseAttentionConfig(
                    stride=global_stride,
                    offset=global_stride // 2,
                    include_current=True,
                ),
                RetrievalAttentionConfig(router, group="far"),
                RetrievalAttentionConfig(router, group="far"),
            )
        )

        return cls(
            tokenizer_vocab_size=65_280,
            context_length=context_length,
            n_layers=12,
            d_model=768,
            n_q_heads=12,
            n_kv_heads=3,
            d_head=64,
            n_experts=6,
            top_k=2,
            d_ff=2_304,
            # Use one long-context-friendly base throughout the ladder.  This
            # project trains these models from scratch; no post-hoc RoPE scaling
            # is being applied.
            rope_base=1_000_000.0,
            attention_layers=tuple(layer_attention for _ in range(12)),
        )

    @classmethod
    def wide_500m_context_4k(cls):
        return cls._wide_500m_sparse_context(4_096)

    @classmethod
    def wide_500m_context_8k(cls):
        return cls._wide_500m_sparse_context(8_192)

    @classmethod
    def wide_500m_context_16k(cls):
        return cls._wide_500m_sparse_context(16_384)

    @classmethod
    def wide_500m_context_32k(cls):
        return cls._wide_500m_sparse_context(32_768)

    @classmethod
    def wide_500m_context_64k(cls):
        return cls._wide_500m_sparse_context(65_536)

    @classmethod
    def _wide_500m_memory_context(cls, memory_length: int):
        """Wide ~500M trunk with 0060A learned routed-prefix memory.

        ``memory_length`` is the total causal horizon.  The final 4k tokens are
        the continuous dense training window; preceding same-document tokens
        form the searchable store.  Exactly 16 x 128 historical tokens are
        reopened as a chronological 2k prefix, giving a fixed 6,144-row deep
        Transformer sequence for 16k/32k/64k addressable horizons.
        """
        memory_length = int(memory_length)
        if memory_length not in {16_384, 32_768, 65_536}:
            raise ValueError("hierarchical memory presets support 16k/32k/64k")

        memory = MemoryContextConfig(
            enabled=True,
            memory_length=memory_length,
            recent_length=4_096,
            target_length=4_096,
            block_size=128,
            top_k_blocks=16,
            router_query_length=4_096,
            router_dim=64,
            query_pooling="mean",
            history_pooling="mean",
            router_weight_scale=1.0,
            integration_mode="routed_prefix",
            memory_attention_layer=-1,
            memory_training="joint",
            router_temperature=1.0,
            router_temperature_min=0.25,
            router_temperature_anneal_steps=50_000,
            router_surrogate_scale=1.0,
            router_gumbel_noise=True,
            retrieval_batch_probability=0.5,
            inference_route_refresh_tokens=128,
            read_heads=2,
            read_kv_heads=1,
            read_query_chunk=64,
            reader_weight_eps=1e-8,
            reader_residual_scale=1.0,
        )

        # Keep the exact 4k sparse-head geometry used by the pretrained/base
        # trunk (same local/dilated/global/retrieval policies), while allowing
        # those unchanged layers to process the bounded 2k+4k active sequence.
        # This avoids silently changing attention semantics when initializing
        # 0060A from an existing 4k-compatible checkpoint.
        base = cls._wide_500m_sparse_context(4_096)
        return cls(
            tokenizer_vocab_size=base.tokenizer_vocab_size,
            context_length=memory.active_length,
            n_layers=base.n_layers,
            d_model=base.d_model,
            n_q_heads=base.n_q_heads,
            n_kv_heads=base.n_kv_heads,
            d_head=base.d_head,
            n_experts=base.n_experts,
            top_k=base.top_k,
            d_ff=base.d_ff,
            rope_base=base.rope_base,
            rms_eps=base.rms_eps,
            init_std=base.init_std,
            init_cutoff=base.init_cutoff,
            router_logit_std=base.router_logit_std,
            dtype=base.dtype,
            attention_layers=base.attention_layers,
            memory_context=memory,
        )

    @classmethod
    def wide_500m_memory_16k(cls):
        return cls._wide_500m_memory_context(16_384)

    @classmethod
    def wide_500m_memory_32k(cls):
        return cls._wide_500m_memory_context(32_768)

    @classmethod
    def wide_500m_memory_64k(cls):
        return cls._wide_500m_memory_context(65_536)

    @classmethod
    def deep_500m_memory_64k(cls):
        """0080AO: 32-layer, two-expert/top-1 alternative to the 12-layer MoE.

        Keep exactly the existing 64K routed-prefix data policy, 768-wide
        representation, 12q/3kv heads and 6-local/2-dilated/2-global/2-retrieval
        attention geometry.  Change ONLY the depth/expert allocation: 32 blocks,
        2 experts per block, 1 selected per token, d_ff=2368.  Estimated trunk
        size is 499,213,120 parameters (versus 501,237,576 for the original).

        All MoE presets use full-expert softmax followed by sparse top-k
        selection, without renormalizing the selected weights.
        """
        base = cls.wide_500m_memory_64k()
        return replace(
            base,
            n_layers=32,
            n_experts=2,
            top_k=1,
            d_ff=2_368,
            attention_layers=(base.attention_layers[0],) * 32,
        )

    @classmethod
    def wide24_500m_memory_64k(cls):
        """0080BE: 24 x 1024 (~501.2M) 64K-history top-1 MoE trunk.

        Preserve the 0080BD 64K routed-prefix policy, the 1024-token local
        window and all existing sparse/retrieval routing parameters.  Rebalance
        the 12-head attention pattern to 16 query heads: 8 local, 4 dilated,
        2 global, 2 learned retrieval.  Every added local/dilated head uses
        its family's existing window/dilation/phase; this is a configuration
        change, not a new attention kernel or a new memory policy.

        V5 direct proposal latents and the small decoder are configured
        independently in the block-proposal CLI (both should be width 1024).
        """
        base = cls.deep_500m_memory_64k()
        heads = base.attention_layers[0].heads
        # Existing 12-head ordering: 6 local / 2 dilated / 2 global /
        # 2 retrieval.  Reuse the same immutable attention policies and the
        # shared 2-query learned router for the retrieval pair.
        wide_heads = (
            heads[:6] + heads[:2] +  # 8 local
            heads[6:8] + heads[6:8] +  # 4 dilated, same phase/group
            heads[8:]  # 2 global + 2 retrieval
        )
        attention = AttentionLayerConfig(heads=wide_heads)
        return replace(
            base,
            n_layers=24,
            d_model=1_024,
            n_q_heads=16,
            n_kv_heads=4,
            d_ff=2_048,
            attention_layers=(attention,) * 24,
        )

    @classmethod
    def wide24_500m_dense_memory_64k(cls):
        """0080BG: router-free ~501M dense AR comparator to wide24 MoE.

        4096-wide SwiGLU matches the stored expert-matrix budget of the
        two 2048-wide experts, but evaluates ALL 4096 channels per token.
        Attention, source history and dimensions are unchanged. This is a
        parameter-matched comparator, NOT an active-FLOP-matched comparator.
        """
        return replace(
            cls.wide24_500m_memory_64k(),
            ffn_mode="dense", n_experts=1, top_k=1, d_ff=4096,
        )

    @classmethod
    def _ensemble_dense_memory_64k(cls, *, n_layers: int, d_model: int):
        """0080BL: 32k-vocabulary, tied, dense AR long-context ensemble.

        Preserve the production 4k working window, 16*128 routed prefix,
        64k historical horizon and local/dilated/global/learned-retrieval
        policies from the existing 12-head 500M model. No MoE/proposal path.
        """
        base = cls.wide_500m_memory_64k()
        heads = base.attention_layers[0].heads
        if d_model == 512:
            # 3 local, 1 dilated, 2 sparse/global, 2 learned retrieval.
            selected = heads[:3] + heads[6:7] + heads[8:]
            kv_heads = 2
            d_ff = 1_376
        elif d_model == 768:
            # Original 6 local, 2 dilated, 2 global, 2 retrieval.
            selected = heads
            kv_heads = 3
            d_ff = 2_048
        else:
            raise ValueError("unsupported ensemble width")
        attention = AttentionLayerConfig(heads=selected)
        return replace(
            base,
            tokenizer_vocab_size=32_768,
            n_layers=n_layers,
            d_model=d_model,
            n_q_heads=d_model // 64,
            n_kv_heads=kv_heads,
            n_experts=1,
            top_k=1,
            d_ff=d_ff,
            ffn_mode="dense",
            tie_embeddings=True,
            attention_layers=(attention,) * n_layers,
        )

    @classmethod
    def ensemble_deep_512_dense_memory_64k(cls):
        return cls._ensemble_dense_memory_64k(n_layers=32, d_model=512)

    @classmethod
    def ensemble_wide_768_dense_memory_64k(cls):
        return cls._ensemble_dense_memory_64k(n_layers=13, d_model=768)

    @classmethod
    def ensemble_deep_512_dense_historical_64k(cls):
        old = cls.ensemble_deep_512_dense_memory_64k()
        return replace(old, memory_context=replace(
            old.memory_context, integration_mode="historical_read",
            block_size=32, top_k_blocks=8, read_heads=2, read_kv_heads=1,
        ))

    @classmethod
    def ensemble_wide_768_dense_historical_64k(cls):
        old = cls.ensemble_wide_768_dense_memory_64k()
        return replace(old, memory_context=replace(
            old.memory_context, integration_mode="historical_read",
            block_size=32, top_k_blocks=8, read_heads=2, read_kv_heads=1,
        ))

    @classmethod
    def _ensemble_dense_historical_hybrid_64k(cls, *, deep: bool):
        """0083C: one full-current causal head plus local-512 fallback heads.

        Preserve the 0083B exact historical read schedule and 4,096 supervised
        positions. The first query head is reserved for causal full-current
        attention in *every* layer; all other non-historical slots use sliding
        local-512 attention. Historical slots replace their current local
        fallback only when valid preceding history exists. This mode creates
        no legacy current-window D/G/R router parameters.
        """
        previous = (cls.ensemble_deep_512_dense_historical_64k() if deep
                    else cls.ensemble_wide_768_dense_historical_64k())
        # Historical schedules currently occupy only heads 3..7 (Deep) or
        # 6..11 (Wide), so head zero is guaranteed to remain current-only.
        from mini_llm.ops.historical_schedule import historical_slots
        slots = historical_slots(previous.n_layers, previous.n_q_heads)
        if any(slot.head == 0 for layer in slots for slot in layer):
            raise AssertionError("historical schedule must reserve full causal head 0")
        hybrid_layer = AttentionLayerConfig(heads=(
            LocalAttentionConfig(window=4_096),
            *(LocalAttentionConfig(window=512)
              for _ in range(previous.n_q_heads - 1)),
        ))
        return replace(previous, attention_layers=(hybrid_layer,) * previous.n_layers)

    @classmethod
    def ensemble_deep_512_dense_historical_hybrid_64k(cls):
        return cls._ensemble_dense_historical_hybrid_64k(deep=True)

    @classmethod
    def ensemble_wide_768_dense_historical_hybrid_64k(cls):
        return cls._ensemble_dense_historical_hybrid_64k(deep=False)

    @classmethod
    def ensemble_intermediate_768_20l_dense_historical_hybrid_64k(cls):
        """0083E: 20-layer ~161M dense ensemble, optimized for batch-2 training.

        Retain the shared 32,768-token vocabulary, 4,096 causal supervised
        rows, and read-only 61,440-token historical memory from 0083C.  Keep
        head 0 as full-current causal attention in every layer; all other
        nonhistorical heads use causal sliding-local-512 attention.  The
        20x12 historical schedule is defined in historical_schedule.py.

        This preset does not force any recomputation, device placement, or
        optimizer mode; those are run-time controls, not architecture changes.
        """
        from mini_llm.ops.historical_schedule import historical_slots
        base = cls.ensemble_wide_768_dense_historical_hybrid_64k()
        n_layers = 20
        slots = historical_slots(n_layers, base.n_q_heads)
        if any(slot.head == 0 for group in slots for slot in group):
            raise AssertionError("0083E historical schedule must preserve full-current head 0")
        return replace(
            base,
            n_layers=n_layers,
            d_ff=2_304,
            attention_layers=(base.attention_layers[0],) * n_layers,
        )

    @classmethod
    def _ensemble_1024_historical_hybrid_64k(cls, *, n_layers: int, n_ffn: int):
        """0083F: depth-scaled 1024-wide dense AR ensemble family.

        Keep the same 32,768 vocabulary, 4K causal current window, 61,440
        exact-token historical memory, and head geometry across all depths:
        one full-current head and 15 causal local-512 head slots before
        historical assignments. Historical reads replace designated local
        heads without changing any projection widths or tokenizer semantics.

        Memory/runtime policies deliberately remain opt-in CLI/env settings.
        """
        if n_layers not in (16, 20, 22, 24):
            raise ValueError("1024-wide historical ensemble supports 16/20/22/24 layers")
        return cls._ensemble_large_historical_hybrid_64k(
            n_layers=n_layers, d_model=1_024, d_ff=n_ffn, n_kv_heads=4,
        )

    @classmethod
    def ensemble_1024_16l_dense_historical_hybrid_64k(cls):
        return cls._ensemble_1024_historical_hybrid_64k(n_layers=16,n_ffn=4096)

    @classmethod
    def ensemble_1024_20l_dense_historical_hybrid_64k(cls):
        return cls._ensemble_1024_historical_hybrid_64k(n_layers=20,n_ffn=4096)

    @classmethod
    def dual_resolution_1024_20l(cls):
        """65,536-token dense 1024-wide dual-resolution decoder."""
        base = cls.ensemble_1024_20l_dense_historical_hybrid_64k()
        return replace(
            base,
            context_length=65_536,
            attention_layers=None,
            full_history_layers=(),
            memory_context=MemoryContextConfig(enabled=False),
            dual_resolution=DualResolutionConfig(enabled=True),
        )

    @classmethod
    def dual_resolution_matrix_pool_1024_20l(cls):
        """65,536-token dual-resolution decoder with matrix-pooled summaries."""
        base = cls.dual_resolution_1024_20l()
        return replace(
            base,
            dual_resolution=replace(
                base.dual_resolution,
                compression_mode="matrix_pool",
                local_window=512,
                long_local_window=4_096,
                long_local_heads=1,
                summaries_per_block=4,
                global_heads=2,
                global_head_dim=64,
                global_enabled=True,
                # Canonical Model B now trains and serves with independent
                # local/global branches.  Pre-fork checkpoints keep "legacy"
                # because their saved config.json records it explicitly, and
                # checkpoints without the field deserialize to "legacy".
                attention_branch_mode="parallel",
            ),
        )

    @classmethod
    def dual_resolution_matrix_pool_sparse_1024_20l(cls):
        """65K Model B + one strided original-token head in layers 3–18.

        Existing projection tensors, 4096 sliding head, 512 heads and the
        four compressed summaries/block are retained. Exactly 16 distinct
        phase classes cover all absolute token positions across those layers.
        """
        base = cls.dual_resolution_matrix_pool_1024_20l()
        return replace(base, dual_resolution=replace(
            base.dual_resolution,
            sparse_retrieval_stride=16,
            sparse_retrieval_head=1,
            sparse_retrieval_layers=tuple(range(2, 18)),
        ))

    @classmethod
    def model_b(cls):
        """Model B with independent token-level keys and values."""
        base = cls.dual_resolution_matrix_pool_sparse_1024_20l()
        return replace(base, n_kv_heads=base.n_q_heads)

    @classmethod
    def model_c(cls):
        base = cls.model_b()
        return replace(
            base, block_order="convolution_first_alternating", ffn_mode="granular",
            d_ff=1024, n_experts=16, top_k=4,
            dual_resolution=replace(base.dual_resolution, global_heads=4, summaries_per_block=8),
        )

    @classmethod
    def model_d(cls):
        """Independent dense hybrid; no Model B or C parameters or pooling."""
        return cls(
            tokenizer_vocab_size=32768, context_length=65536, n_layers=16, d_model=1024,
            n_q_heads=16, n_kv_heads=16, d_head=64, d_ff=6144, n_experts=1, top_k=1,
            tie_embeddings=True, rope_base=1_000_000.0,
            ffn_mode="dense", block_order="convolution_first_dense",
            convolution_groups=16, convolution_projection_dim=16,

            sparse_attention_phases=(4, 9, 15),
            sparse_attention_phase_schedule=tuple(
                tuple((0, 8, 4, 12, 2, 10, 6, 14,
                       1, 9, 5, 13, 3, 11, 7, 15)[(layer + head_offset) % 16]
                      for head_offset in range(3))
                for layer in range(16)
            ),
            dual_resolution=DualResolutionConfig(
                enabled=True, compression_mode="local_sparse", global_enabled=False,
                global_heads=0, pool_position_bias=False, long_local_window=4096,
                long_local_heads=1, sparse_retrieval_stride=16,
            ),
        )

    @classmethod
    def ensemble_1024_20l_dense_direct_full_history_64k(cls):
        """One 64K rectangular head plus 15 local-512 heads in every layer."""
        base = cls.ensemble_1024_20l_dense_historical_hybrid_64k()
        return replace(
            base,
            memory_context=replace(
                base.memory_context,
                integration_mode="direct_full_history",
                memory_training="joint",
            ),
            full_history_layers=tuple(range(base.n_layers)),
        )

    @classmethod
    def ensemble_1024_22l_dense_historical_hybrid_64k(cls):
        return cls._ensemble_1024_historical_hybrid_64k(n_layers=22,n_ffn=3072)

    @classmethod
    def ensemble_1024_24l_dense_historical_hybrid_64k(cls):
        return cls._ensemble_1024_historical_hybrid_64k(n_layers=24,n_ffn=3072)

    @classmethod
    def _ensemble_large_historical_hybrid_64k(
        cls, *, n_layers: int, d_model: int, d_ff: int, n_kv_heads: int
    ):
        """0083D: dense high-capacity AR models for single-example training.

        Share the existing 32,768-token vocabulary and 4K current / 61K
        read-only historical split with 0083C. One full causal head per layer;
        every other *current* head uses an exact sliding 512-token window.
        Unlike the ~100M variants, intended runtime is batch=1, block
        checkpointing, historical/probability recomputation and full optimizer
        offload. Runtime memory policies are intentionally NOT hard-coded in
        the checkpointed architecture; see the 0083D run commands.
        """
        from mini_llm.ops.historical_schedule import historical_slots
        n_heads = d_model // 64
        slots = historical_slots(n_layers, n_heads)
        if any(slot.head == 0 for group in slots for slot in group):
            raise AssertionError("0083D historical schedule must preserve head zero")
        base = cls.ensemble_wide_768_dense_historical_hybrid_64k()
        layer = AttentionLayerConfig(heads=(
            LocalAttentionConfig(window=4_096),
            *(LocalAttentionConfig(window=512) for _ in range(n_heads - 1)),
        ))
        return replace(
            base, n_layers=n_layers, d_model=d_model, d_ff=d_ff,
            n_q_heads=n_heads, n_kv_heads=n_kv_heads,
            attention_layers=(layer,) * n_layers,
        )

    @classmethod
    def ensemble_large_1536_36l_dense_historical_hybrid_64k(cls):
        """~1.2B parameter capacity candidate with extra VRAM headroom."""
        return cls._ensemble_large_historical_hybrid_64k(
            n_layers=36, d_model=1_536, d_ff=5_632, n_kv_heads=6,
        )

    @classmethod
    def ensemble_max_1792_32l_dense_historical_hybrid_64k(cls):
        """Aggressive ~1.37B candidate; requires GPU peak-memory validation."""
        return cls._ensemble_large_historical_hybrid_64k(
            n_layers=32, d_model=1_792, d_ff=6_144, n_kv_heads=7,
        )

    @classmethod
    def ensemble_medium_wide_768_dense_memory_64k(cls):
        return cls._ensemble_dense_memory_64k(n_layers=24, d_model=768)

    @classmethod
    def large(cls):
        """Large model: ~120M params."""
        return cls(
            tokenizer_vocab_size=8192*2,
            context_length=1024,
            n_layers=16,
            d_model=1024,
            n_q_heads=16,
            n_kv_heads=2,
            d_head=64,
            n_experts=6,
            top_k=2,
            d_ff=1_536,
        )


@dataclass(frozen=True)
class ContextRouterConfig:
    """Configuration for learned long-context block retrieval.

    ``history_block_size`` controls how distant history is summarized and
    stored. ``routing_stride`` independently controls how often a new retrieval
    decision is made, so retrieval frequency can be changed without changing
    the historical memory granularity.
    """

    history_block_size: int = 256
    routing_stride: int = 256
    query_window: int = 2_048
    router_dim: int = 32
    top_k_blocks: int = 8
    exclude_recent_tokens: int = 4_096

    query_pooling: str = "learned"
    history_pooling: str = "mean"
    score_function: str = "dot"
    selection_strategy: str = "topk"
    num_queries: int = 1

    # How selected routing probabilities influence exact retrieved-token
    # attention.  ``logit_bias`` adds beta*log(p+eps) to every token from the
    # corresponding selected block.  ``none`` keeps selection discrete and is
    # useful as an ablation/auxiliary-loss-only mode.
    router_weight_mode: str = "logit_bias"
    router_weight_scale: float = 1.0
    router_weight_eps: float = 1e-8

    def __post_init__(self):
        positive_ints = {
            "history_block_size": self.history_block_size,
            "routing_stride": self.routing_stride,
            "query_window": self.query_window,
            "router_dim": self.router_dim,
            "top_k_blocks": self.top_k_blocks,
            "num_queries": self.num_queries,
        }
        for name, value in positive_ints.items():
            if int(value) != value or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if self.exclude_recent_tokens < 0:
            raise ValueError("exclude_recent_tokens must be non-negative")
        if self.query_pooling not in {"mean", "last", "learned"}:
            raise ValueError("query_pooling must be 'mean', 'last', or 'learned'")
        if self.history_pooling not in {"mean", "first", "last", "learned"}:
            raise ValueError(
                "history_pooling must be 'mean', 'first', 'last', or 'learned'"
            )
        if self.score_function != "dot":
            raise ValueError("only score_function='dot' is currently implemented")
        if self.selection_strategy != "topk":
            raise ValueError(
                "only selection_strategy='topk' is currently implemented"
            )
        if self.router_weight_mode not in {"none", "logit_bias"}:
            raise ValueError(
                "router_weight_mode must be 'none' or 'logit_bias'"
            )
        if not math.isfinite(float(self.router_weight_scale)):
            raise ValueError("router_weight_scale must be finite")
        if (
            not math.isfinite(float(self.router_weight_eps))
            or self.router_weight_eps <= 0
        ):
            raise ValueError("router_weight_eps must be positive and finite")

@dataclass(frozen=True)
class DenseAttentionConfig:
    """Full causal attention for one query head."""

    kind: str = field(default="dense", init=False)


@dataclass(frozen=True)
class LocalAttentionConfig:
    """Exact causal attention restricted to the most recent ``window`` keys."""

    window: int = 4_096
    kind: str = field(default="local", init=False)

    def __post_init__(self):
        if int(self.window) != self.window or self.window <= 0:
            raise ValueError("local attention window must be a positive integer")


@dataclass(frozen=True)
class DilatedAttentionConfig:
    """Exact causal attention sampled at a fixed dilation phase.

    For query position ``t``, visible keys are
    ``t-offset-n*dilation`` while they remain inside the trailing ``window``
    token span. ``offset=0`` includes the current token; non-zero offsets let
    different heads/layers cover complementary phases.
    """

    window: int = 32_768
    dilation: int = 8
    offset: int = 0
    kind: str = field(default="dilated", init=False)

    def __post_init__(self):
        if int(self.window) != self.window or self.window <= 0:
            raise ValueError("dilated attention window must be a positive integer")
        if int(self.dilation) != self.dilation or self.dilation <= 0:
            raise ValueError("dilation must be a positive integer")
        if int(self.offset) != self.offset or self.offset < 0:
            raise ValueError("offset must be a non-negative integer")
        if self.offset >= self.dilation:
            raise ValueError("offset must satisfy 0 <= offset < dilation")
        if self.offset >= self.window:
            raise ValueError("offset must be smaller than window")


@dataclass(frozen=True)
class GlobalSparseAttentionConfig:
    """Deterministic causal anchors spanning the complete available prefix.

    Visible global anchor tokens satisfy ``key % stride == offset``. When
    ``include_current`` is true, the query token itself is also visible even
    when it is not on the anchor phase. Different heads can use complementary
    offsets while retaining the same inexpensive whole-history connectivity.
    """

    stride: int = 256
    offset: int = 0
    include_current: bool = True
    kind: str = field(default="global_sparse", init=False)

    def __post_init__(self):
        if int(self.stride) != self.stride or self.stride <= 0:
            raise ValueError("global sparse stride must be a positive integer")
        if int(self.offset) != self.offset or self.offset < 0:
            raise ValueError("global sparse offset must be a non-negative integer")
        if self.offset >= self.stride:
            raise ValueError("global sparse offset must satisfy 0 <= offset < stride")
        if not isinstance(self.include_current, bool):
            raise TypeError("include_current must be a bool")


@dataclass(frozen=True)
class RetrievalAttentionConfig:
    """Learned distant-block retrieval for one query head.

    Heads carrying the same ``group`` string share one
    :class:`ContextRetrievalAttention` router. ``context_router.num_queries``
    must therefore be either 1 (one shared retrieval query) or the number of
    heads in that group (one learned retrieval query per head).
    """

    context_router: ContextRouterConfig
    group: str = "retrieval"
    kind: str = field(default="retrieval", init=False)

    def __post_init__(self):
        if isinstance(self.context_router, dict):
            object.__setattr__(
                self, "context_router", ContextRouterConfig(**self.context_router)
            )
        if not isinstance(self.context_router, ContextRouterConfig):
            raise TypeError("context_router must be a ContextRouterConfig")
        if not isinstance(self.group, str) or not self.group:
            raise ValueError("retrieval group must be a non-empty string")


def _coerce_attention_head(value):
    if isinstance(
        value,
        (
            DenseAttentionConfig,
            LocalAttentionConfig,
            DilatedAttentionConfig,
            GlobalSparseAttentionConfig,
            RetrievalAttentionConfig,
        ),
    ):
        return value
    if not isinstance(value, dict):
        raise TypeError("attention heads must be attention configs or dictionaries")

    data = dict(value)
    kind = data.pop("kind", None)
    if kind == "dense":
        return DenseAttentionConfig(**data)
    if kind == "local":
        return LocalAttentionConfig(**data)
    if kind == "dilated":
        return DilatedAttentionConfig(**data)
    if kind == "global_sparse":
        return GlobalSparseAttentionConfig(**data)
    if kind == "retrieval":
        return RetrievalAttentionConfig(**data)
    raise ValueError(f"unsupported attention head kind: {kind!r}")


@dataclass(frozen=True)
class AttentionLayerConfig:
    """Ordered per-query-head attention topology for one Transformer layer."""

    heads: tuple

    def __post_init__(self):
        heads = tuple(_coerce_attention_head(head) for head in self.heads)
        if not heads:
            raise ValueError("attention layer must contain at least one head")
        object.__setattr__(self, "heads", heads)


def _coerce_attention_layer(value):
    if isinstance(value, AttentionLayerConfig):
        return value
    if isinstance(value, dict):
        return AttentionLayerConfig(**value)
    if isinstance(value, (list, tuple)):
        return AttentionLayerConfig(heads=tuple(value))
    raise TypeError("attention layer entries must be AttentionLayerConfig-compatible")
