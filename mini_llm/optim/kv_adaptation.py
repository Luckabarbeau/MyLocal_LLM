"""Runtime-only selective Model B training and checkpointed adaptation schedule."""

from dataclasses import asdict, dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import tempfile

import numpy as np

from mini_llm.checkpoint.model_b_kv import token_kv_names


KV_MILESTONES = (25, 100, 200, 300, 400, 525)
KV_ARCHIVE_MARKER = "kv_adaptation_milestone.json"


def archive_kv_milestone(checkpoint, phase):
    """Keep a published payload after the rolling checkpoint rotates."""
    checkpoint = Path(checkpoint)
    dest = checkpoint.with_name(f"{checkpoint.name}.kv-update-{phase.updates:04d}")
    identity = {"source_state_sha256": phase.source_state_sha256, "updates": phase.updates,
                "supervised_tokens": phase.supervised_tokens, "status": phase.status}
    if dest.exists():
        marker = dest / KV_ARCHIVE_MARKER
        if marker.is_file() and json.loads(marker.read_text()) == identity:
            return
        raise FileExistsError(f"Refusing to replace KV milestone {dest}")
    with tempfile.TemporaryDirectory(prefix=f".{dest.name}-", dir=dest.parent) as tmp:
        stage = Path(tmp) / "checkpoint"
        stage.mkdir()
        for entry in checkpoint.iterdir():
            target = stage / entry.name
            if entry.name in {"model_params", "optimizer_state"}:
                shutil.copytree(entry, target, copy_function=os.link)
            elif entry.is_dir():
                shutil.copytree(entry, target, symlinks=True)
            else:
                shutil.copy2(entry, target)
        (stage / KV_ARCHIVE_MARKER).write_text(json.dumps(identity, indent=2) + "\n")
        stage.rename(dest)


def select_token_kv(model):
    c = model.config
    d = c.dual_resolution
    if ((c.n_q_heads, c.n_kv_heads) != (16, 16) or not d.enabled
            or d.compression_mode != "matrix_pool" or not d.sparse_retrieval_stride
            or c.ffn_mode != "dense" or c.progressive_depth or c.memory_context.enabled
            or c.full_history_layers):
        raise ValueError("token-kv-only requires dense, independent-KV Model B")
    params = {p.name: p for p in model.parameters()}
    selected = [params[name] for name in token_kv_names(c.n_layers)]
    if any(p.shape != (c.d_model, c.n_kv_heads*c.d_head) for p in selected):
        raise ValueError("Unexpected Model B token K/V tensor shape")
    return selected


@dataclass
class KVAdaptation:
    start_step: int
    production_accumulation: int
    start_lr: float
    peak_lr: float
    end_lr: float
    warmup: int
    intensive: int
    stabilization: int
    token_budget: int
    initial_momentum: str
    source_state_sha256: str
    updates: int = 0
    supervised_tokens: float = 0.0
    executed_tokens: int = 0
    return_momentum: str | None = None
    adamw_start_update: int | None = None
    adamw_peak_lr: float | None = None

    def __post_init__(self):
        if self.warmup < 1 or self.intensive < 0 or self.stabilization < 1:
            raise ValueError("Adaptation needs positive warmup/stabilization and nonnegative intensive duration")
        if not 0 <= self.updates <= self.total_updates or self.token_budget < 0:
            raise ValueError("Invalid adaptation counters or token budget")
        if (not all(math.isfinite(x) and x > 0 for x in (self.start_lr, self.peak_lr, self.end_lr))
                or self.peak_lr < max(self.start_lr, self.end_lr)):
            raise ValueError("Adaptation LR must be positive and finite, with peak >= start and end")
        if self.initial_momentum not in {"preserve", "reset"} or self.return_momentum not in {None, "retain", "reset", "restore"}:
            raise ValueError("Invalid adaptation momentum strategy")
        if (self.adamw_start_update is None) != (self.adamw_peak_lr is None):
            raise ValueError("KV AdamW requires a switch point and a learning rate")
        if self.adamw_start_update is not None and (
            not 0 <= self.adamw_start_update <= self.updates
            or self.adamw_start_update >= self.total_updates - self.stabilization
            or not math.isfinite(self.adamw_peak_lr) or self.adamw_peak_lr < self.end_lr
        ):
            raise ValueError("Switch to KV AdamW before stabilization, with a finite peak LR >= the ending LR")

    @property
    def total_updates(self):
        return self.warmup + self.intensive + self.stabilization

    @property
    def status(self):
        if self.return_momentum is not None:
            return "returned"
        if self.updates == self.total_updates:
            return "complete"
        if self.token_budget and self.supervised_tokens >= self.token_budget:
            return "intermediate_token_budget"
        return "intermediate"

    def learning_rate(self):
        if self.status != "intermediate":
            raise ValueError(f"Cannot update closed or budget-limited adaptation ({self.status})")
        i = self.updates
        if self.adamw_start_update is not None:
            stabilization_start = self.total_updates - self.stabilization
            ramp = min(self.warmup, stabilization_start - self.adamw_start_update)
            offset = i - self.adamw_start_update
            if offset < ramp - 1:
                return self.end_lr + (self.adamw_peak_lr - self.end_lr) * offset / (ramp - 1)
            if i < stabilization_start:
                return self.adamw_peak_lr
            t = (i - stabilization_start + 1) / self.stabilization
            return self.end_lr if t == 1 else self.adamw_peak_lr + (self.end_lr - self.adamw_peak_lr) * t
        if i < self.warmup:
            t = i / max(1, self.warmup-1)
            return self.start_lr + (self.peak_lr-self.start_lr)*t
        i -= self.warmup + self.intensive
        if i < 0:
            return self.peak_lr
        t = (i+1) / self.stabilization
        return self.end_lr if t == 1 else self.peak_lr + (self.end_lr-self.peak_lr)*t

    def advance(self, supervised, executed):
        self.updates += 1
        self.supervised_tokens += supervised
        self.executed_tokens += executed

    def state_dict(self):
        state = asdict(self)
        if self.adamw_start_update is None:
            state.pop("adamw_start_update")
            state.pop("adamw_peak_lr")
        return {**state, "version": 1, "status": self.status}

    @classmethod
    def restore(cls, state):
        record = dict(state)
        if record.pop("version") != 1:
            raise ValueError("Unknown KV adaptation checkpoint version")
        status = record.pop("status")
        instance = cls(**record)
        if instance.status != status:
            raise ValueError("Inconsistent saved KV adaptation status")
        return instance


def set_kv_momentum(optimizer, parameters, strategy, *, reference=None, state_sha256=None):
    if strategy in {"preserve", "retain"}:
        return
    names = {p.name for p in parameters}
    if not names <= optimizer.muon_names:
        raise ValueError("The KV subset must belong entirely to Muon")
    if strategy == "restore":
        root = Path(reference)
        marker = root / "training_state.json"
        if hashlib.sha256(marker.read_bytes()).hexdigest() != state_sha256:
            raise ValueError("Pre-adaptation checkpoint does not match the recorded source")
        # Read all requested slots before changing any optimizer state.
        original = {p.name: np.load(root / "optimizer_state/muon_m" / f"{p.name}.npy", allow_pickle=False)
                    for p in parameters}
    elif strategy != "reset":
        raise ValueError("Unknown KV momentum transition")
    for i, p in enumerate(optimizer.muon.parameters):
        if p.name in names:
            if strategy == "reset":
                optimizer.muon.m[i].fill(0)
            elif not optimizer.muon.restore_momentum(i, original[p.name]):
                raise ValueError(f"Invalid original Muon momentum for {p.name}")
