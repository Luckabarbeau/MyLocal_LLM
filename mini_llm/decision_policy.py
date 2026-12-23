"""Request-owned decisions. Only GenerationSession advances the live state."""
from collections import Counter, deque

import numpy as np

from .backend import BACKEND_NAME, asnumpy, xp
from .decoding import RankedCandidates, _log_probs, _validate, branching_search
from .generation import _penalized_logits


def _top_ids(scores, count):
    """Stable descending top-k, including ties at the partition boundary."""
    if count >= scores.size:
        return np.argsort(-scores, kind='stable')
    boundary = np.partition(scores, -count)[-count]
    above = np.flatnonzero(scores > boundary)
    tied = np.flatnonzero(scores == boundary)[:count - above.size]
    return np.concatenate((above[np.argsort(-scores[above], kind='stable')], tied))


class DecisionPolicy:
    def __init__(self, adapter, strategy, depth, roots, width, beam, weight, commit,
                 adaptive, budget, entropy, gap, score_gap, checkpoint, window, penalties,
                 *, model_d_shared_prefix=False, ngram_size=4, ngram_penalty=0.,
                 root_probability_mass=None, search_options=None):
        self.options = search_options
        self.trace = search_options is not None and search_options.trace
        if BACKEND_NAME not in ('numpy', 'cupy'):
            raise NotImplementedError('Explicit decision telemetry requires NumPy or CuPy')
        self.host_logits = None
        self.raw_lp = None
        self.mass = root_probability_mass
        if self.mass is not None:
            if not 0 < self.mass <= 1 or min(roots, beam) < 2:
                raise ValueError('root_probability_mass requires (0, 1] and at least two roots and beams')
            if (adaptive or strategy == 'adaptive') and budget < 2:
                raise ValueError('probability coverage requires a search budget of at least two')
        if strategy not in ('greedy', 'sampling', 'beam', 'rollout', 'lookahead',
                            'adaptive', 'learned', 'hybrid'):
            raise ValueError('Unknown decoding strategy')
        _validate(depth, weight)
        if min(roots, width, beam, commit) < 1 or min(window, budget, entropy, score_gap) < 0:
            raise ValueError('Invalid search dimensions or thresholds')
        if not 0 <= gap <= 1 or penalties[0] <= 0:
            raise ValueError('Invalid probability gap or repetition penalty')
        self.selector = None
        if strategy in ('learned', 'hybrid'):
            if checkpoint is None:
                raise ValueError('selector_checkpoint required')
            from .token_selector import TokenSelector
            self.selector = TokenSelector.load(checkpoint)
        self.adapter, self.strategy = adapter, strategy
        self.depth, self.roots, self.width, self.beam = depth, roots, width, beam
        self.weight, self.commit = weight, commit
        self.adaptive = adaptive or strategy == 'adaptive'
        self.budget, self.entropy, self.gap, self.score_gap = budget, entropy, gap, score_gap
        self.window, self.penalties = window, penalties
        if not np.isfinite(ngram_penalty) or ngram_penalty < 0:
            raise ValueError('ngram_penalty must be finite and nonnegative')
        if ngram_penalty and (not isinstance(ngram_size, int) or not 2 <= ngram_size <= window):
            raise ValueError('ngram_size must be an integer between 2 and repetition_window')
        self.ngram_size, self.ngram_penalty = ngram_size, ngram_penalty
        self.model_d_shared_prefix = model_d_shared_prefix
        self.cache = {}
        self.pending = deque()
        self.stats: dict[str, float | int | None] = {}

    def adjusted(self, row, prefix):
        if not self.window or self.penalties == (1., 0., 0.):
            return row
        repetition, frequency, presence = self.penalties
        return _penalized_logits(row, repetition, frequency, presence, Counter(prefix[-self.window:]))

    def repeated(self, prefix):
        history = prefix[-self.window:]
        span = self.ngram_size - 1
        tail = history[-span:]
        return sorted({history[i + span] for i in range(len(history) - span)
                       if history[i:i + span] == tail} - set(self.adapter.stop_ids))

    def prepare(self, prefixes):
        missing = [p for p in prefixes if p not in self.cache]
        if not missing:
            return
        if not hasattr(self.adapter, 'branch_logits'):
            raise NotImplementedError('Search requires a branch-safe branch_logits adapter')
        if self.model_d_shared_prefix:
            suffixes = [p[self.prefix_length:] for p in missing]
            rows = self.adapter.model_d_suffix_logits(suffixes)
            self.evaluated_tokens += sum(map(len, suffixes))
        else:
            rows = self.adapter.branch_logits(missing)
            self.evaluated_tokens += sum(map(len, missing))
        self.explored += len(missing)
        if BACKEND_NAME == 'cupy':
            if self.window and self.penalties != (1., 0., 0.):
                rows = xp.stack([self.adjusted(row, p) for p, row in zip(missing, rows, strict=True)])
            values = rows.astype(xp.float32, copy=False)
            shifted = values - values.max(axis=1, keepdims=True)
            width = 1 if self.strategy == 'rollout' else (self.beam if self.strategy == 'beam' else self.width)
            normalizer = xp.log(xp.exp(shifted).sum(axis=1, keepdims=True))
            if self.ngram_penalty:
                hits = [(i, token) for i, p in enumerate(missing) for token in self.repeated(p)]
                if hits:
                    indices = xp.asarray(hits, dtype=xp.int32)
                    shifted[indices[:, 0], indices[:, 1]] -= self.ngram_penalty
            ids = xp.argsort(-shifted, axis=1)[:, :width]
            scores = xp.take_along_axis(shifted, ids, axis=1) - normalizer
            # Pack one transfer per frontier. Keep integer bits even for large token IDs.
            packed = asnumpy(xp.stack((ids.astype(xp.int32).view(xp.float32), scores), axis=1))
            if not np.isfinite(packed[:, 1]).all():
                raise ValueError('non-finite speculative log probabilities')
            for p, pair in zip(missing, packed, strict=True):
                self.cache[p] = RankedCandidates(pair[0].view(np.int32), pair[1])
            return
        for p, row in zip(missing, rows, strict=True):
            adjusted = self.adjusted(row.copy(), p)
            if self.ngram_penalty:
                scores = _log_probs(adjusted)
                scores[self.repeated(p)] -= self.ngram_penalty
                ids = np.argsort(-scores, kind='stable')[:self.beam if self.strategy == 'beam' else self.width]
                self.cache[p] = RankedCandidates(ids, scores[ids])
            else:
                self.cache[p] = adjusted

    def choose(self, logits, prefix, remaining):
        if self.pending:
            return self.pending.popleft()
        self.explored = self.evaluated_tokens = 0
        raw = logits.reshape(-1)
        row = self.adjusted(raw, prefix)
        if BACKEND_NAME == 'cupy':
            self.host_logits = asnumpy(raw.astype(xp.float32, copy=False))
            row = self.host_logits if row is raw else asnumpy(row)
            raw = self.host_logits
        lp = _log_probs(row)
        costs = None
        if self.ngram_penalty:
            costs = np.zeros_like(lp)
            costs[self.repeated(prefix)] = self.ngram_penalty
        scores = lp if costs is None else lp - costs
        self.raw_lp = lp if row is raw else _log_probs(raw)
        beam_search = self.strategy == 'beam'
        order = _top_ids(scores, self.beam if beam_search else self.roots)
        depth = remaining if beam_search else min(self.depth, remaining)
        weight = 1. if beam_search else self.weight
        if self.adaptive and depth > 1:
            p = np.exp(lp)
            strongest = np.partition(p, -2)[-2:] if len(p) > 1 else p
            if -p @ lp <= self.entropy or len(p) == 1 or strongest[1] - strongest[0] >= self.gap:
                depth = 2 if self.mass is not None else 1
        if depth == 1 or weight == 0:
            return int(order[0])
        roots = order
        if self.mass is not None:
            cap = min(len(order), self.beam, self.budget if self.adaptive else self.beam)
            # Rank by decision utility, but measure coverage in the original model.
            cumulative = np.cumsum(np.exp(self.raw_lp[order[:cap]]))
            count = min(cap, max(2, int(np.searchsorted(cumulative, self.mass - 1e-14)) + 1))
            roots = order[:count]
            covered = min(1., float(cumulative[count - 1]))
            self.stats.update(root_mass=covered, mass_target_met=covered + 1e-14 >= self.mass)
        if self.selector is not None:
            q = self.selector.predict(raw, roots, depth)
            q[np.isin(roots, list(self.adapter.stop_ids))] = 0.
            scores = scores[roots] + weight * q
            if self.strategy == 'learned':
                self.stats.update(score=float(scores.max()), greedy_score=float(scores[0]), depth=depth)
                return int(roots[scores.argmax()])
            roots = roots[np.argsort(-scores, kind='stable')[:self.width]]
        rollout = self.strategy == 'rollout'
        beam = len(roots) if rollout or self.mass is not None else self.beam
        if self.adaptive:
            if not self.budget:
                return int(order[0])
            beam = min(beam, self.budget)
            depth = min(depth, 1 + self.budget // beam)
        self.stats['root_width'] = min(len(roots), beam)
        self.prefix_length = len(prefix)
        result = branching_search(
            self.cache.__getitem__, prefix, horizon=depth, future_weight=weight,
            root_ids=roots, root_logp=lp, root_costs=costs, beam_width=beam, branch_width=1 if rollout else (beam if beam_search else self.width),
            eos_ids=set(self.adapter.stop_ids) - {None}, prepare_batch=self.prepare,
            score_gap=self.score_gap if self.adaptive else None, stats=self.stats,
            options=self.options)
        self.stats.update(score=result.score, depth=len(result.tokens), explored=self.explored,
                          evaluated_tokens=self.evaluated_tokens)
        limit = min(self.commit, self.stats.get('supported_commit', self.commit))
        chosen = result.tokens if beam_search else result.tokens[:limit]
        if self.trace:
            self.stats['planned'] = chosen
        self.pending.extend(chosen[1:])
        keep = prefix + chosen
        self.cache = {p: z for p, z in self.cache.items() if len(p) > len(keep) and p[:len(keep)] == keep}
        return chosen[0]

    def record(self, logits, token):
        if BACKEND_NAME == 'cupy':
            logits = self.host_logits if self.host_logits is not None else asnumpy(logits.astype(xp.float32))
            self.host_logits = None
        lp = self.raw_lp if self.raw_lp is not None else _log_probs(logits)
        self.raw_lp = None
        rank = 1 + int((lp > lp[token]).sum()) + int((lp[:token] == lp[token]).sum())
        out = dict(logp=float(lp[token]), rank=rank, explored=0, evaluated_tokens=0,
                   depth=1, pruned=0, score=None, greedy_score=None)
        if self.trace:
            greedy = int(lp.argmax())
            p = np.exp(lp)
            out.update(token=int(token), greedy=greedy, greedy_logp=float(lp[greedy]),
                       entropy=float(-p @ lp), probability_gap=float(p.max() - np.partition(p, -2)[-2]) if len(p)>1 else 1.)
        out.update(self.stats)
        self.stats = {}
        return out
