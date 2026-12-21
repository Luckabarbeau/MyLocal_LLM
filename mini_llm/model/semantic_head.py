"""Independent, single-query semantic readout of post-norm decoder states."""

from dataclasses import dataclass

from ..backend import BACKEND_NAME, RandomStream, xp
from ..ops.attention import softmax_backward, softmax_forward
from ..ops.linear import Linear
from ..ops.rmsnorm import RMSNorm
from ..parameter import Parameter


@dataclass(frozen=True)
class SemanticHeadConfig:
    state_dim: int = 1024
    query_key_dim: int = 128
    value_dim: int = 1024
    embedding_dim: int = 512
    iterations: int = 3
    update: str = "replacement"
    pooling: str = "mean"
    exclude_bos: bool = True
    exclude_eos: bool = True
    heads: int = 1

    def __post_init__(self):
        for name in ("state_dim", "query_key_dim", "value_dim", "embedding_dim"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if self.heads != 1:
            raise ValueError("SemanticHead supports only heads=1")
        if not isinstance(self.iterations, int) or self.iterations < 0:
            raise ValueError("iterations must be a nonnegative integer")
        if self.update not in ("replacement", "residual"):
            raise ValueError("update must be 'replacement' or 'residual'")
        if self.pooling not in ("mean", "last", "last_valid"):
            raise ValueError("pooling must be 'mean' or 'last' ('last_valid')")


def _project(layer, x):
    # Linear uses 2-D GEMMs even for [views, time, d]. Keep matching operands
    # for BF16 GEMMs, but never pass BF16 to batched attention or the state loop.
    y, cache = layer.forward(x.astype(layer.W.data.dtype, copy=False))
    return y.astype(xp.float32, copy=False), cache


def _project_backward(layer, dy, cache):
    dx = layer.backward(dy.astype(layer.W.data.dtype, copy=False), cache)
    return dx.astype(xp.float32, copy=False)


def _iteration_metrics(index, p, previous, state):
    """Per-view Shannon entropy (nats), L2 changes, cosines and L2 norms, averaged."""
    prefix = f"iteration_{index}."
    norm = xp.linalg.norm(state, axis=-1)
    denominator = norm * xp.linalg.norm(previous, axis=-1)
    cosine = xp.sum(previous * state, axis=-1) / xp.maximum(denominator, 1e-30)
    log_p = xp.log(xp.where(p > 0, p, 1.0))
    return {
        prefix + "attention_entropy": -xp.sum(p * log_p, axis=-1).mean(),
        prefix + "state_change": xp.linalg.norm(state - previous, axis=-1).mean(),
        prefix + "state_cosine": cosine.mean(),
        prefix + "state_norm": norm.mean(),
    }


class SemanticHead:
    """Read a caller-masked sequence without changing the backbone or its parameters."""

    def __init__(self, config: SemanticHeadConfig, *, rng_seed=0, dtype="float32"):
        self.config = config
        rng = RandomStream(rng_seed)
        d, dk, dv = config.state_dim, config.query_key_dim, config.value_dim

        def projection(name, width, out):
            return Linear(width, out, width ** -0.5, rng, f"semantic.{name}", dtype=dtype)

        self.final_norm = RMSNorm(d, name="semantic.final_norm")
        self.proj = projection("proj", d, config.embedding_dim)
        self.alpha = None
        if config.iterations:
            self.query_norm = RMSNorm(d, name="semantic.query_norm")
            self.query = projection("query", d, dk)
            self.key = projection("key", d, dk)
            self.value = projection("value", d, dv)
            self.out = projection("out", dv, d)
            self.scale = dk ** -0.5
            if config.update == "residual":
                self.alpha = Parameter(
                    xp.asarray(1.0 / config.iterations, dtype=xp.float32),
                    name="semantic.alpha", decay=False,
                )

    def parameters(self):
        params = self.final_norm.parameters() + self.proj.parameters()
        if self.config.iterations:
            for layer in (self.query_norm, self.query, self.key, self.value, self.out):
                params.extend(layer.parameters())
            if self.alpha is not None:
                params.append(self.alpha)
        return params

    def forward(self, hidden, mask, *, diagnostics=False):
        """Return raw FP32 [views, embedding_dim], backward tape and flat metrics.

        mask is boolean [views, time], with at least one True per view. The
        caller applies exclude_bos/exclude_eos and any other structural rules.
        """
        if hidden.ndim != 3 or hidden.shape[-1] != self.config.state_dim:
            raise ValueError("hidden must have shape [views, time, state_dim]")
        if mask.shape != hidden.shape[:2] or mask.dtype != xp.bool_:
            raise ValueError("mask must be boolean with shape [views, time]")
        # Nonempty rows are a caller precondition; don't synchronize the GPU.
        if not mask.shape[1] or (BACKEND_NAME == "numpy" and not mask.any(axis=1).all()):
            raise ValueError("mask must include a valid token in every view")

        x = xp.where(mask[..., None], hidden.astype(xp.float32, copy=False), 0.0)
        if self.config.pooling == "mean":
            counts = mask.sum(axis=1, keepdims=True, dtype=xp.float32)
            state = x.sum(axis=1) / counts
            pool_weights = mask / counts
        else:
            positions = xp.arange(mask.shape[1])
            last = xp.where(mask, positions, -1).max(axis=1)
            state = x[xp.arange(mask.shape[0]), last]
            pool_weights = positions == last[:, None]

        metrics = {}
        steps = []
        tape = {"pool_weights": pool_weights, "steps": steps}
        if self.config.iterations:
            tokens = x.astype(self.key.W.data.dtype, copy=False)
            keys, tape["key"] = _project(self.key, tokens)
            values, tape["value"] = _project(self.value, tokens)
            tape["keys"], tape["values"] = keys, values
            for index in range(1, self.config.iterations + 1):
                previous = state
                normalized, norm_cache = self.query_norm.forward(previous)
                q, query_cache = _project(self.query, normalized)
                scores = (keys @ q[..., None])[..., 0] * self.scale
                p = softmax_forward(xp.where(mask, scores, -xp.inf))
                context = (p[:, None, :] @ values)[:, 0, :]
                branch, out_cache = _project(self.out, context)
                state = branch if self.alpha is None else previous + self.alpha.data * branch
                steps.append((norm_cache, query_cache, q, p, out_cache, branch))
                if diagnostics:
                    metrics.update(_iteration_metrics(index, p, previous, state))

        normalized, tape["final_norm"] = self.final_norm.forward(state)
        z, tape["proj"] = _project(self.proj, normalized)
        return z, tape, metrics

    def backward(self, dz, tape):
        """Accumulate parameter gradients and return FP32 [views, time, state_dim]."""
        if dz.shape != (tape["pool_weights"].shape[0], self.config.embedding_dim):
            raise ValueError("dz must have shape [views, embedding_dim]")
        dn = _project_backward(self.proj, dz, tape["proj"])
        ds = self.final_norm.backward(dn, tape["final_norm"])
        if tape["steps"]:
            keys, values = tape["keys"], tape["values"]
            dk, dv = xp.zeros_like(keys), xp.zeros_like(values)
            for norm_cache, query_cache, q, p, out_cache, branch in reversed(tape["steps"]):
                dbranch = ds
                if self.alpha is not None:
                    self.alpha.grad += xp.sum(ds * branch)
                    dbranch = ds * self.alpha.data
                dc = _project_backward(self.out, dbranch, out_cache)
                dv += p[..., None] * dc[:, None, :]
                dp = (values @ dc[..., None])[..., 0]
                dscore = softmax_backward(dp, p) * self.scale
                dk += dscore[..., None] * q[:, None, :]
                dq = (dscore[:, None, :] @ keys)[:, 0, :]
                dn = _project_backward(self.query, dq, query_cache)
                dprevious = self.query_norm.backward(dn, norm_cache)
                ds = dprevious if self.alpha is None else ds + dprevious

        # K/V are shared by all reads; backpropagate their summed adjoints once.
        dhidden = tape["pool_weights"][..., None] * ds[:, None, :]
        if tape["steps"]:
            dhidden += _project_backward(self.key, dk, tape["key"])
            dhidden += _project_backward(self.value, dv, tape["value"])
        return dhidden
