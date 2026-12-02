"""Post-update source sampling diagnostics for the corrected phase."""

from __future__ import annotations

import csv
import json
from collections import deque
from copy import deepcopy
from operator import index
from pathlib import Path
from typing import NamedTuple


CSV_COLUMNS = (
    "step", "since_step", "scope", "source", "mode", "identity", "context_length",
    "desired_weight", "desired_token_share", "probability", "microbatches", "samples",
    "supervised_tokens", "observed_microbatch_share", "observed_token_share",
    "abs_token_share_diff", "estimated_mean_per_sequence", "observed_mean_per_sequence",
    "abs_mean_per_sequence_diff", "observed_mean_per_microbatch",
)


class _Counts(NamedTuple):
    microbatches: int
    supervised_tokens: int
    samples: int | None

    def plus(self, other):
        samples = (None if self.samples is None or other.samples is None
                   else self.samples + other.samples)
        return _Counts(self.microbatches + other.microbatches,
                       self.supervised_tokens + other.supervised_tokens, samples)


_ZERO = _Counts(0, 0, 0)


def _record_counts(record):
    microbatches = index(record["microbatches"])
    tokens = index(record["supervised_tokens"])
    samples = record.get("samples")
    if samples is not None:
        samples = index(samples)
    if min(microbatches, tokens, samples or 0) < 0:
        raise ValueError("source sampling counts must be nonnegative")
    if not samples:
        samples = None if microbatches or tokens else 0
    return _Counts(microbatches, tokens, samples)


def _ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def _abs_diff(observed, expected):
    return abs(observed - expected) if observed is not None and expected is not None else None


class SourceSamplingMetrics:
    """Track merged source counts without affecting sampling or training.

    Observed shares use all recorded sources, including an uncalibrated peer;
    desired token shares normalize the weights of the calibrated sources only.
    Calibration means are per sequence, not per device or microbatch.
    """

    def __init__(self, stats, window_steps=100):
        self._window_steps = index(window_steps)
        if self._window_steps < 1:
            raise ValueError("window_steps must be positive")
        self._identity = deepcopy(stats["identity"])
        self._mode = stats["mode"]
        self._context_length = stats["context_length"]
        self._sources = {
            name: (source["weight"], source["probability"], source["mean"])
            for name, source in stats["sources"].items()
        }
        self._weight_sum = sum(weight for weight, _, _ in self._sources.values())
        self._first_step = None
        self._last_step = 0
        self._totals = {}
        self._window = deque()

    def observe(self, step, records):
        """Record one completed (one-based) optimizer step, in increasing order."""
        step = index(step)
        if step <= self._last_step:
            raise ValueError("source sampling observations require increasing completed steps")
        counts = {name: _record_counts(record) for name, record in records.items()}
        for name, count in counts.items():
            self._totals[name] = self._totals.get(name, _ZERO).plus(count)
        if self._first_step is None:
            self._first_step = step
        self._last_step = step
        self._window.append((step, counts))
        while self._window[0][0] <= step - self._window_steps:
            self._window.popleft()

    def write(self, path, step):
        """Append cumulative and trailing rows to the supplied CSV sidecar."""
        step = index(step)
        if step < self._last_step:
            raise ValueError("cannot report before the latest source sampling observation")
        start = max(1, step - self._window_steps + 1, self._first_step or 1)
        trailing = {}
        for observed_step, counts in self._window:
            if observed_step >= start:
                for name, count in counts.items():
                    trailing[name] = trailing.get(name, _ZERO).plus(count)

        names = sorted(self._sources.keys() | self._totals.keys())
        identity = (json.dumps(self._identity, sort_keys=True)
                    if isinstance(self._identity, (dict, list)) else self._identity)
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            if handle.tell() == 0:
                writer.writerow(CSV_COLUMNS)
            for scope, since, counts in (
                ("cumulative", self._first_step, self._totals),
                ("trailing", start if self._first_step is not None else None, trailing),
            ):
                total_microbatches = sum(count.microbatches for count in counts.values())
                total_tokens = sum(count.supervised_tokens for count in counts.values())
                for name in names:
                    weight, probability, estimate = self._sources.get(name, (None, None, None))
                    desired_share = _ratio(weight, self._weight_sum) if weight is not None else None
                    microbatches, tokens, samples = counts.get(name, _ZERO)
                    observed_share = _ratio(tokens, total_tokens)
                    observed_mean = _ratio(tokens, samples)
                    writer.writerow((
                        step, since, scope, name, self._mode, identity, self._context_length,
                        weight, desired_share, probability, microbatches, samples, tokens,
                        _ratio(microbatches, total_microbatches), observed_share,
                        _abs_diff(observed_share, desired_share), estimate, observed_mean,
                        _abs_diff(observed_mean, estimate), _ratio(tokens, microbatches),
                    ))

    def state_dict(self):
        """Return a JSON-compatible snapshot with no shared mutable counters."""
        return {
            "version": 1, "identity": deepcopy(self._identity), "mode": self._mode,
            "context_length": self._context_length, "window_steps": self._window_steps,
            "first_step": self._first_step, "last_step": self._last_step,
            "totals": dict(self._totals),
            "window": [(step, dict(counts)) for step, counts in self._window],
        }

    def load_state_dict(self, state):
        """Restore counts only for the same calibration and window length."""
        if state.get("version") != 1:
            raise ValueError("unsupported source sampling state version")
        if (state["identity"], state["mode"], state["context_length"]) != (
            self._identity, self._mode, self._context_length,
        ):
            raise ValueError("source sampling calibration mismatch")
        if state["window_steps"] != self._window_steps:
            raise ValueError("source sampling window length mismatch")
        totals = {name: _Counts(*count) for name, count in state["totals"].items()}
        window = deque((step, {name: _Counts(*count) for name, count in counts.items()})
                       for step, counts in state["window"])
        self._first_step, self._last_step = state["first_step"], state["last_step"]
        self._totals, self._window = totals, window
