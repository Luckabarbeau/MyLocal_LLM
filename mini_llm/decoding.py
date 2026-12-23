"""Explicit likelihood lookahead search over a frozen next-logits function.

Search callbacks receive a token prefix and return the model's unmodified
logits for its next token. This reference implementation intentionally does
not own or clone inference caches; callers must provide branch-safe evaluation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Iterable, TypedDict

import numpy as np


@dataclass(frozen=True)
class RankedCandidates:
    """Descending full-vocabulary log probabilities minus optional nonnegative costs."""
    ids: np.ndarray
    logp: np.ndarray


@dataclass(frozen=True)
class SearchResult:
    """Winning continuation and observable search accounting."""

    tokens: tuple[int, ...]
    score: float
    explored: int
    exact: bool


def _log_probs(logits) -> np.ndarray:
    values = np.asarray(logits, dtype=np.float64).reshape(-1)
    if values.size == 0 or not np.all(np.isfinite(values)):
        raise ValueError("next_logits must return a non-empty finite logit vector")
    maximum = float(np.max(values))
    shifted = values - maximum
    return shifted - np.log(np.exp(shifted).sum())


def _validate(horizon: int, future_weight: float) -> None:
    if horizon < 1:
        raise ValueError("horizon must be positive")
    if not np.isfinite(future_weight) or future_weight < 0:
        raise ValueError("future_weight must be nonnegative")


def exhaustive_search(next_logits: Callable[[tuple[int, ...]], object],
                      prefix: Iterable[int], *, horizon: int,
                      future_weight: float = 1.0,
                      eos_ids: Iterable[int] = ()) -> SearchResult:
    """Enumerate every continuation; intended as a small-tree oracle.

    EOS contributes its model log probability and terminates that path. The
    root-token probability always has weight one; later token log probabilities
    are multiplied by ``future_weight``.
    """
    _validate(horizon, future_weight)
    base = tuple(int(x) for x in prefix)
    eos = frozenset(int(x) for x in eos_ids)
    explored = 0
    best_tokens: tuple[int, ...] | None = None
    best_score = -float("inf")

    def visit(context: tuple[int, ...], path: tuple[int, ...], raw: float) -> None:
        nonlocal explored, best_tokens, best_score
        logp = _log_probs(next_logits(context))
        explored += 1
        for token, value in enumerate(logp):
            candidate = path + (token,)
            score = raw + (float(value) if not path else future_weight * float(value))
            if token in eos or len(candidate) == horizon:
                if score > best_score:
                    best_score, best_tokens = score, candidate
            else:
                visit(context + (token,), candidate, score)

    if future_weight == 0 or horizon == 1:
        logp = _log_probs(next_logits(base))
        token = int(np.argmax(logp))
        return SearchResult((token,), float(logp[token]), 1, True)
    visit(base, (), 0.0)
    assert best_tokens is not None
    return SearchResult(best_tokens, best_score, explored, True)


def greedy_rollout_search(next_logits: Callable[[tuple[int, ...]], object],
                          prefix: Iterable[int], *, horizon: int,
                          root_candidates: int = 8, future_weight: float = 1.0,
                          eos_ids: Iterable[int] = ()) -> SearchResult:
    """Try top root candidates, greedily extending each independent rollout."""
    _validate(horizon, future_weight)
    if root_candidates < 1:
        raise ValueError("root_candidates must be positive")
    base = tuple(int(x) for x in prefix)
    eos = frozenset(int(x) for x in eos_ids)
    root = _log_probs(next_logits(base))
    if horizon == 1 or future_weight == 0:
        token = int(np.argmax(root))
        return SearchResult((token,), float(root[token]), 1, True)
    roots = np.argsort(-root, kind='stable')[:root_candidates]
    best = None
    explored = 1
    for first in roots:
        path = (int(first),)
        score = float(root[first])
        context = base + path
        while len(path) < horizon and path[-1] not in eos:
            lp = _log_probs(next_logits(context))
            token = int(np.argmax(lp))
            score += future_weight * float(lp[token])
            path += (token,)
            context += (token,)
            explored += 1
        candidate = SearchResult(path, score, explored, False)
        if best is None or candidate.score > best.score:
            best = candidate
    assert best is not None
    return SearchResult(best.tokens, best.score, explored, False)


class _SearchLevel(TypedDict):
    winner: tuple[int, ...]
    score: float
    margin: float | None
    width: int


@dataclass(frozen=True)
class SearchOptions:
    scoring: str = 'cumulative'
    gamma: float = 1.
    progressive_margin: float | None = None
    commit_probability: float | None = None
    commit_margin: float = .5
    trace: bool = False

    def __post_init__(self):
        if self.scoring not in ('cumulative', 'normalized', 'discounted'):
            raise ValueError('unknown search scoring')
        if not 0 <= self.gamma <= 1:
            raise ValueError('gamma must be in [0,1]')
        if self.commit_probability is not None and not 0 <= self.commit_probability <= 1:
            raise ValueError('commit_probability must be in [0,1]')
        for margin in (self.progressive_margin, self.commit_margin):
            if margin is not None and (not np.isfinite(margin) or margin < 0):
                raise ValueError('margins must be finite and nonnegative')


def branching_search(next_logits: Callable[[tuple[int, ...]], object],
                     prefix: Iterable[int], *, horizon: int,
                     root_candidates: int = 8, beam_width: int = 16,
                     branch_width: int | None = None, root_ids=None,
                     prepare_batch=None, score_gap=None, stats: dict[str, Any] | None = None, root_costs=None,
                     root_logp=None, options: SearchOptions | None = None,
                     future_weight: float = 1.0,
                     eos_ids: Iterable[int] = ()) -> SearchResult:
    """Bounded beam search; approximate unless its frontier is exhaustive.

    Cumulative log likelihood is an upper bound because all future log
    probabilities are <= 0 and ``future_weight`` is nonnegative. Branches are
    ranked by their actual weighted score; no mutable model state is retained.
    """
    _validate(horizon, future_weight)
    if root_candidates < 1 or beam_width < 1:
        raise ValueError("root_candidates and beam_width must be positive")
    base = tuple(int(x) for x in prefix)
    eos = frozenset(int(x) for x in eos_ids)
    root = _log_probs(next_logits(base)) if root_logp is None else root_logp
    if root_costs is not None:
        if not np.isfinite(root_costs).all() or np.any(root_costs < 0):
            raise ValueError('root costs must be finite and nonnegative')
        root = root - root_costs
    if horizon == 1 or future_weight == 0:
        token = int(np.argmax(root))
        return SearchResult((token,), float(root[token]), 1, True)
    if branch_width is not None and branch_width < 1:
        raise ValueError('branch_width must be positive')
    roots = np.argsort(-root, kind='stable')[:root_candidates] if root_ids is None else root_ids
    frontier: list[tuple[tuple[int, ...], tuple[int, ...], float]] = [
        (base + (int(t),), (int(t),), float(root[t])) for t in roots[:beam_width]]
    finished = [item for item in frontier if item[1][-1] in eos or horizon == 1]
    frontier = [item for item in frontier if item not in finished]
    explored = 1
    pruned = 0
    greedy_path = (int(root.argmax()),)
    opts = options or SearchOptions()
    # Absorbing EOS contributes zero for the rest of the requested horizon.
    scale = future_weight / (horizon - 1) if opts.scoring == 'normalized' else future_weight
    track = opts.trace or opts.commit_probability is not None
    edges: dict[tuple[int, ...], float] = (
        {path: score for _, path, score in frontier + finished} if track else {}
    )
    levels: list[_SearchLevel] = []
    previous = greedy_path
    reason: str = 'bound'
    while frontier:
        bound = max((item[2] for item in finished), default=-np.inf)
        active = [item for item in frontier if item[2] > bound]
        pruned += len(frontier) - len(active)
        frontier = active
        if not frontier:
            break
        if prepare_batch is not None:
            prepare_batch([item[0] for item in frontier])
        expanded = []
        power = len(frontier[0][1]) - 1
        factor = scale * opts.gamma ** power if opts.scoring == 'discounted' else scale
        for context, path, score in frontier:
            row = next_logits(context)
            width = min(branch_width or beam_width, beam_width)
            if isinstance(row, RankedCandidates):
                ids, values = row.ids[:width], row.logp[:width]
            else:
                lp = _log_probs(row)
                ids = np.argsort(-lp, kind='stable')[:width]
                values = lp[ids]
            explored += 1
            if path == greedy_path:
                greedy_path += (int(ids[0]),)
            for index, value in zip(ids, values):
                token = int(index)
                new_path = path + (token,)
                new_score = score + factor * float(value)
                if track:
                    edges[new_path] = float(value)
                item = (context + (token,), new_path, new_score)
                if token in eos or len(new_path) >= horizon:
                    finished.append(item)
                else:
                    expanded.append(item)
        expanded.sort(key=lambda item: item[2], reverse=True)
        frontier = expanded[:beam_width]
        if track or opts.progressive_margin is not None or (score_gap is not None and frontier):
            ranked = sorted(finished + frontier, key=lambda item: -item[2])
            best = ranked[0][1]
            other = next((item for item in ranked if item[1][0] != best[0]), None)
            gap = None if other is None else ranked[0][2] - other[2]
            if track:
                levels.append(_SearchLevel(winner=best, score=float(ranked[0][2]),
                                           margin=None if gap is None else float(gap), width=len(active)))
            if not frontier:
                reason = 'horizon' if power + 2 == horizon else 'terminated'
            elif opts.progressive_margin is not None:
                if best[0] == previous[0] and (gap is None or gap >= opts.progressive_margin):
                    reason = 'stable'
            elif score_gap is not None and (gap is None or gap >= score_gap):
                reason = 'gap'
            previous = best
            if reason in ('stable', 'gap'):
                finished.extend(frontier)
                break
    winner = max(finished, key=lambda item: item[2])
    if stats is not None:
        if opts.trace:
            stats.update(levels=levels, stop_search=reason,
                         edges=[(path, value) for path, value in edges.items()],
                         finalists=[(path, score) for _, path, score in finished])
        if opts.commit_probability is not None:
            count = 1
            ranked = sorted(finished, key=lambda item: -item[2])
            if len(levels) >= 2 and len(ranked) >= 2:
                margin = levels[-1]['margin']
                for n in range(2, len(winner[1]) + 1):
                    prefix_n = winner[1][:n]
                    if ((margin is not None and margin < opts.commit_margin)
                            or ranked[1][1][:n] != prefix_n
                            or levels[-2]['winner'][:n] != prefix_n
                            or np.exp(edges[prefix_n]) < opts.commit_probability):
                        break
                    count = n
            stats['supported_commit'] = count
        stats['pruned'] = pruned
        stats['greedy_score'] = next((s for _, path, s in finished if path == greedy_path), None)
    return SearchResult(winner[1], winner[2], explored, False)
