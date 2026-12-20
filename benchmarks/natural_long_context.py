"""Fixed-target natural-document evaluation with an independent-window scorer API."""
from __future__ import annotations

import dataclasses
import hashlib
import json
import os
from pathlib import Path
import resource
import time

import numpy as np


FAMILY = 'natural_long_context_utilization'
CONTEXTS = (512, 1024, 2048, 4096, 8192, 16384, 32768, 65536)
TIER_BLOCKS = {'smoke': 1, 'standard': 4, 'full': 16, 'standard_v2': 8, 'full_v2': 16}
STATUSES = {'verified_holdout', 'probable_holdout', 'unknown'}
PROTOCOL_VERSION = 1
_REPO_ROOT = Path(__file__).resolve().parents[1]
PUBLISHED_METADATA_ROOT = _REPO_ROOT / 'benchmarks/datasets/natural_long_context'
_PUBLISHED_PAYLOADS = {
    'v1': _REPO_ROOT / 'benchmarks/data/natural_long_context',
    'v2': _REPO_ROOT / 'benchmarks/data/natural_long_context_v2',
}
PARAMETERS = {'manifest', 'tier', 'contexts', 'domains', 'contamination_statuses', 'block_size',
              'exact_reference_tokens', 'counterfactual_contexts', 'counterfactual_docs_per_domain',
              'historical_chunk_size', 'bootstrap_samples', 'seed', 'unchanged_tolerance',
              'ranks', 'allow_native_context_extension'}


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                     ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def array_digest(array):
    return hashlib.sha256(array.tobytes()).hexdigest()


def resolve_manifest_path(path):
    """Keep frozen suites' former root-data paths valid without a filesystem alias."""
    path = Path(path).resolve()
    for version, payload in _PUBLISHED_PAYLOADS.items():
        if path in (payload / 'manifest.json', _REPO_ROOT / 'data' / payload.name / 'manifest.json'):
            return PUBLISHED_METADATA_ROOT / version / 'manifest.json'
    return path


def get_manifest(path):
    path = resolve_manifest_path(path)
    manifest = json.loads(path.read_text(encoding='utf-8'))
    if manifest.get('schema_version') != 1:
        raise ValueError(f'{path}: expected corpus schema 1')
    actual = digest({k: v for k, v in manifest.items() if k != 'corpus_hash'})
    if actual != manifest.get('corpus_hash'):
        raise ValueError(f'{path}: corpus manifest checksum mismatch')
    return manifest


def corpus_payload_root(manifest_path):
    """Resolve payloads for the two checked-in manifests; local builds are self-contained."""
    path = resolve_manifest_path(manifest_path)
    for version, root in _PUBLISHED_PAYLOADS.items():
        if path == PUBLISHED_METADATA_ROOT / version / 'manifest.json':
            return root.resolve()
    return path.parent


def _array(root, name, expected, size):
    path = (root / name).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f'Corpus array escapes {root}: {path}')
    array = np.load(path, allow_pickle=False)
    if array.dtype != np.dtype('<u2') or array.shape != (size,) or array_digest(array) != expected:
        raise ValueError(f'Corpus array failed dtype, length or hash validation: {path}')
    return array


def load_corpus(path, tokenizer, *, tier, domains=None, statuses=STATUSES):
    root = corpus_payload_root(path)
    corpus = get_manifest(path)
    if tier.endswith('_v2') and (corpus.get('corpus_version') != 'v2'
                                  or corpus.get('preparation', {}).get('state') != 'audited'):
        raise ValueError('V2 tiers require the final audited v2 corpus')
    tokenizer_hash = digest(json.loads(tokenizer._tokenizer.to_str()))
    if corpus['tokenizer_hash'] != tokenizer_hash:
        raise ValueError('Corpus and checkpoint tokenizer identifiers differ')
    block = int(corpus['canonical_block_size'])
    maximum = int(corpus['max_context'])
    minimum = max(65536, maximum + block * TIER_BLOCKS['full'])
    unknown_domains = set(domains or ()) - {d['domain'] for d in corpus['documents']}
    if unknown_domains:
        raise ValueError(f'Unknown corpus domains: {sorted(unknown_domains)}')
    docs, seen_ids, seen_hashes = [], set(), set()
    for row in corpus['documents']:
        ident, sha = row['document_id'], row['token_sequence_hash']
        if ident in seen_ids or sha in seen_hashes:
            raise ValueError(f'Duplicate corpus ID or token sequence: {ident}')
        seen_ids.add(ident)
        seen_hashes.add(sha)
        if row['contamination_status'] not in statuses:
            continue
        if tier not in row['benchmark_tiers'] or (domains and row['domain'] not in domains):
            continue
        size = row['token_count']
        starts = row['target_block_positions']
        ordered = sorted(starts)
        if (size < minimum or len(starts) != TIER_BLOCKS['full'] or ordered[0] < maximum
                or ordered[-1] + block > size or any(b - a < block for a, b in zip(ordered, ordered[1:]))):
            raise ValueError(f'{ident}: invalid length or target blocks')
        tokens = _array(root, row['token_path'], sha, size)
        if tokens.max() >= len(tokenizer):
            raise ValueError(f'{ident}: token outside checkpoint vocabulary')
        byte_lengths = (_array(root, row['byte_path'], row['byte_sequence_hash'], size)
                        if row.get('byte_path') else None)
        if byte_lengths is not None and int(byte_lengths.sum()) != row['text_utf8_bytes']:
            raise ValueError(f'{ident}: token byte counts do not sum to document byte count')
        docs.append((row, tokens, byte_lengths))
    if not docs:
        raise ValueError(f'No corpus documents match {tier=}, {domains=}, {statuses=}')
    return corpus, sorted(docs, key=lambda item: item[0]['document_id'])


def window(tokens, start, width, context):
    """Input [s+B-1-C, s+B-1), labels [s, s+B); first row sees C-B+1 tokens."""
    end = start + width - 1
    if not 0 < width <= context or end >= len(tokens) or end - context < 0:
        raise ValueError('Invalid scoring window')
    return tokens[end-context:end], tokens[start:end+1]


def loss_rows(logits, targets, array_module=np, *, ranks=False):
    """Stable per-row NLL in FP32. Optimistic ranks use strict greater-than."""
    xp = array_module
    if logits.ndim != 2 or logits.shape[0] != len(targets):
        raise ValueError('Scorer must supply one logits row per target')
    work = logits.astype(xp.float32, copy=True)
    work -= xp.max(work, axis=-1, keepdims=True)
    correct = work[xp.arange(len(targets)), targets]
    rank = (1 + xp.sum(work > correct[:, None], axis=1)).astype(xp.int32) if ranks else None
    xp.exp(work, out=work)
    return xp.log(xp.sum(work, axis=-1, dtype=xp.float32)) - correct, rank


class NativeScorer:
    """Independent teacher-forced model body, then a suffix-only vocabulary head.

    An external adapter can instead supply score(input_ids, target_ids, ranks=...),
    returning (float32 nll, optional integer ranks), with no state across calls.
    """

    def __init__(self, model, context, *, allow_extension=False):
        from mini_llm.backend import xp, asnumpy, synchronize
        from mini_llm.config import native_full_sequence_capacity

        cfg = model.config
        if getattr(model, 'hierarchical_memory_enabled', False):
            raise NotImplementedError('Native scorer requires a plain causal body without routed input packing')
        capacity = native_full_sequence_capacity(cfg)
        if capacity is not None and context > capacity:
            raise ValueError(f'Requested {context} input tokens, native capacity is {capacity}')
        if context > cfg.context_length and not (allow_extension and capacity is not None):
            raise ValueError(f'Requested {context} input tokens beyond working window '
                             f'{cfg.context_length}; native extension is disabled or unsupported')
        self.model, self.xp, self.asnumpy, self.sync = model, xp, asnumpy, synchronize

    def score(self, ids, targets, *, ranks=False):
        xp = self.xp
        input_ids = xp.asarray(ids[None, :], dtype=xp.int32)
        hidden = self.model.forward_body(input_ids, return_cache=False)
        if hidden.shape[:2] != input_ids.shape:
            raise ValueError('Native body changed sequence shape; requires a dedicated scorer')
        suffix = hidden[:, -len(targets):, :].copy()
        del hidden
        logits, _ = self.model.output_proj.forward(suffix)
        nll, rank = loss_rows(logits[0], xp.asarray(targets, dtype=xp.int32), xp, ranks=ranks)
        return self.asnumpy(nll), self.asnumpy(rank) if rank is not None else None


def perturb(ids, recent, chunk, rng, donor=None):
    """Replace/shuffle only the prefix; a non-full chunk is shuffled intact."""
    old = len(ids) - recent
    if old <= 0 or chunk <= 0:
        raise ValueError('Counterfactual requires a nonempty historical prefix and positive chunk')
    if donor is None:
        blocks = [ids[a:min(a+chunk, old)] for a in range(0, old, chunk)]
        if len(blocks) < 2:
            raise ValueError('Shuffle requires at least two historical chunks')
        order = rng.permutation(len(blocks))
        if np.all(order == np.arange(len(blocks))):
            order = np.roll(order, 1)
        prefix = np.concatenate([blocks[i] for i in order])
    else:
        if len(donor) < old:
            raise ValueError('Donor is shorter than the historical prefix')
        a = int(rng.integers(len(donor) - old + 1))
        prefix = donor[a:a+old]
    return np.concatenate((prefix, ids[old:]))


def _runtime_config(model):
    from mini_llm.backend import BACKEND_NAME, xp

    cfg = model.config
    device = None
    if BACKEND_NAME == 'cupy':
        props = xp.cuda.runtime.getDeviceProperties(xp.cuda.Device().id)
        device = {'name': props['name'].decode(), 'bytes': int(props['totalGlobalMem']),
                  'cuda_runtime': xp.cuda.runtime.runtimeGetVersion(), 'cupy': xp.__version__}
    env = {k: v for k, v in sorted(os.environ.items()) if k.startswith('MINI_LLM_')}
    return {'backend': BACKEND_NAME, 'device': device, 'model': dataclasses.asdict(cfg),
            'precision': str(model.dtype), 'environment': env}


def _score_valid(nll, rank, size, ranks):
    if (nll.dtype != np.float32 or nll.shape != (size,) or not np.all(np.isfinite(nll))
            or np.any(nll < 0) or (ranks and (rank is None or rank.shape != (size,)
                                             or rank.dtype.kind not in 'iu' or np.any(rank < 1)))):
        raise ValueError('Scorer returned invalid NLL or ranks')


def _score_job(dest, key, identity, ids_fn, targets, scorer, runtime, *, ranks):
    path = dest / 'partial' / f'{digest(key)}.npz' if identity is not None else None
    if path is not None and path.exists():
        with np.load(path, allow_pickle=False) as cache:
            loss, rank = cache['nll'], cache['rank']
            if (cache['identity'].item() != identity or not np.array_equal(cache['targets'], targets)
                    or cache['payload'].item() != digest([array_digest(loss), array_digest(rank)])):
                raise ValueError(f'Invalid resume payload: {path}')
            _score_valid(loss, rank, len(targets), ranks)
            runtime['resumed_jobs'] += 1
            return loss, rank if ranks else None
    start = time.perf_counter()
    loss, rank = scorer.score(ids_fn(), targets, ranks=ranks)
    elapsed = time.perf_counter() - start
    _score_valid(loss, rank, len(targets), ranks)
    runtime['forward_and_loss_seconds'] += elapsed
    runtime['processed_input_tokens'] += key[2]
    runtime['computed_target_predictions'] += len(targets)
    runtime['computed_jobs'] += 1
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix('.tmp')
        stored_rank = rank if ranks else np.empty(0, dtype=np.int32)
        with tmp.open('wb') as stream:
            np.savez_compressed(stream, identity=identity, targets=targets, nll=loss, rank=stored_rank,
                                payload=digest([array_digest(loss), array_digest(stored_rank)]))
        tmp.replace(path)
    return loss, rank


def _memory_observer(scorer, runtime):
    from contextlib import nullcontext

    xp = scorer.xp
    if xp is np:
        return nullcontext()

    class MemoryObserver(xp.cuda.MemoryHook):
        def alloc_postprocess(self, **kwargs):
            self.observe()

        def observe(self):
            free, total = xp.cuda.runtime.memGetInfo()
            runtime['peak_observed_device_used_bytes'] = max(runtime['peak_observed_device_used_bytes'],
                                                               int(total - free))

    observer = MemoryObserver()
    observer.observe()
    runtime['initial_device_used_bytes'] = runtime['peak_observed_device_used_bytes']
    return observer


def run_natural_long_context(model, tokenizer, *, dest, checkpoint_id=None, manifest, tier,
                             contexts=CONTEXTS, domains=None, contamination_statuses=tuple(sorted(STATUSES)),
                             block_size=128, exact_reference_tokens=0, counterfactual_contexts=(),
                             counterfactual_docs_per_domain=1, historical_chunk_size=1024,
                             bootstrap_samples=1000, seed=42, unchanged_tolerance=0.001, ranks=False,
                             allow_native_context_extension=False):
    from benchmarks.live_suite import _atomic_json
    from mini_llm_eval.reporting.natural_long_context_report import summarize, write_report

    start_time = time.perf_counter()
    dest = Path(dest)
    contexts, controls = tuple(sorted(contexts)), tuple(sorted(counterfactual_contexts))
    if (tier not in TIER_BLOCKS or not contexts or len(set(contexts)) != len(contexts)
            or any(type(c) is not int or c < 1 for c in contexts) or type(block_size) is not int
            or not 1 <= block_size <= contexts[0] or not 0 <= exact_reference_tokens <= 128
            or not set(controls) <= set(contexts) or len(set(controls)) != len(controls)
            or (controls and (8192 not in contexts or historical_chunk_size <= 0 or
                              controls[0] - 8192 <= historical_chunk_size))
            or counterfactual_docs_per_domain < 1 or not set(contamination_statuses) <= STATUSES):
        raise ValueError('Invalid natural long-context protocol settings')
    corpus, docs = load_corpus(manifest, tokenizer, tier=tier, domains=domains,
                               statuses=set(contamination_statuses))
    canonical = corpus['canonical_block_size']
    if max(contexts) > corpus['max_context'] or canonical % block_size:
        raise ValueError(f'Contexts must fit corpus horizon; block_size must divide {canonical}')
    scorer = NativeScorer(model, max(contexts), allow_extension=allow_native_context_extension)
    config = _runtime_config(model)
    runtime = {'corpus_loading_seconds': time.perf_counter() - start_time,
               'forward_and_loss_seconds': 0., 'processed_input_tokens': 0,
               'computed_target_predictions': 0, 'computed_jobs': 0, 'resumed_jobs': 0,
               'peak_observed_device_used_bytes': 0}
    protocol = {'version': PROTOCOL_VERSION, 'tier': tier, 'contexts': contexts, 'block_size': block_size,
                'position_policy': 'window-relative; no added BOS; normal native routing',
                'contexts_for_scored_tokens': {c: {'min': c-block_size+1, 'max': c,
                                                   'mean': c-(block_size-1)/2} for c in contexts},
                'document_ids': [d[0]['document_id'] for d in docs], 'reference_tokens': exact_reference_tokens,
                'counterfactual_contexts': controls, 'counterfactual_docs_per_domain': counterfactual_docs_per_domain,
                'historical_chunk_size': historical_chunk_size, 'ranks': ranks, 'seed': seed,
                'bootstrap_samples': bootstrap_samples, 'unchanged_tolerance': unchanged_tolerance}
    protocol_hash = digest(protocol)
    identity = digest([checkpoint_id, corpus['corpus_hash'], protocol_hash, config]) if checkpoint_id else None
    if identity is not None:
        marker = dest / 'resume.json'
        if marker.exists() and json.loads(marker.read_text(encoding='utf-8')) != identity:
            raise ValueError(f'Cannot resume with different checkpoint/corpus/protocol/runtime: {dest}')
        _atomic_json(marker, identity)
    reports, reference, control_pairs = [], [], []
    per_domain = {}
    with _memory_observer(scorer, runtime):
        for row, tokens, byte_lengths in docs:
            ident = row['document_id']
            starts = sorted(s + a for s in row['target_block_positions'][:TIER_BLOCKS[tier]]
                            for a in range(0, canonical, block_size))
            positions = np.concatenate([np.arange(s, s+block_size) for s in starts])
            doc = {k: row[k] for k in ('document_id', 'domain', 'subcategory', 'contamination_status',
                                       'independence_group', 'work_id', 'repository_url') if k in row}
            doc.update(positions=positions, target_ids=tokens[positions], nll={}, ranks={}, counterfactuals={},
                       target_bytes=int(byte_lengths[positions].sum()) if byte_lengths is not None else None)
            domain = (row['contamination_status'], row['domain'])
            order = per_domain.get(domain, 0)
            per_domain[domain] = order + 1
            donor = next((d for d in docs if d[0]['document_id'] != ident
                          and (d[0]['contamination_status'], d[0]['domain']) == domain), None)
            if donor is None:
                donor = next((d for d in docs if d[0]['document_id'] != ident
                              and d[0]['contamination_status'] == domain[0]), None)
            for c in contexts:
                conditions = ['natural']
                if c in controls and order < counterfactual_docs_per_domain:
                    conditions.extend(['shuffled'] + (['unrelated'] if donor is not None else []))
                    control_pairs.append({'document_id': ident, 'context': c,
                                          'donor_id': donor[0]['document_id'] if donor else None,
                                          'same_domain': donor[0]['domain'] == domain[1] if donor else None})
                print(f'[{FAMILY}] {ident} context={c} blocks={len(starts)} conditions={len(conditions)}', flush=True)
                for condition in conditions:
                    losses, rank_rows = [], []
                    for s in starts:
                        inputs, targets = window(tokens, s, block_size, c)
                        key = (ident, s, c, condition)
                        def transform():
                            if condition == 'natural':
                                return inputs
                            rng = np.random.default_rng(int(digest([seed, key])[:16], 16))
                            return perturb(inputs, 8192, historical_chunk_size, rng,
                                           donor[1] if condition == 'unrelated' else None)
                        nll, rank = _score_job(dest, key, identity, transform, targets, scorer, runtime,
                                               ranks=ranks and condition == 'natural')
                        losses.append(nll)
                        if rank is not None:
                            rank_rows.append(rank)
                    if condition == 'natural':
                        doc['nll'][c] = np.concatenate(losses)
                        if rank_rows:
                            doc['ranks'][c] = np.concatenate(rank_rows)
                    else:
                        doc['counterfactuals'].setdefault(c, {})[condition] = np.concatenate(losses)
                for offset in np.linspace(0, len(positions)-1, min(exact_reference_tokens, len(positions)), dtype=int):
                    t = int(positions[offset])
                    effective = c-block_size+1+int(offset)%block_size
                    pair = {}
                    for length in sorted({c, effective}):
                        x, y = window(tokens, t, 1, length)
                        nll, _ = _score_job(dest, (ident, t, length, 'exact'), identity, lambda: x,
                                            y, scorer, runtime, ranks=False)
                        pair[length] = float(nll[0])
                    reference.append({'document_id': ident, 'position': t, 'context': c, 'effective': effective,
                                      'block_nll': float(doc['nll'][c][offset]), 'exact_nll': pair[c],
                                      'same_prefix_nll': pair[effective]})
            reports.append(doc)
    summary = summarize(reports, contexts, bootstrap_samples=bootstrap_samples, seed=seed,
                        unchanged_tolerance=unchanged_tolerance)
    runtime['benchmark_seconds'] = time.perf_counter() - start_time
    runtime['peak_process_rss_bytes'] = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)
    runtime['scored_target_tokens_per_context'] = sum(len(d['positions']) for d in reports)
    for name, count in [('input_tokens_per_second', 'processed_input_tokens'),
                        ('target_predictions_per_second', 'computed_target_predictions')]:
        runtime[name] = (runtime[count] / runtime['forward_and_loss_seconds']
                         if runtime['forward_and_loss_seconds'] else None)
    result = dict(summary, family=FAMILY, corpus_hash=corpus['corpus_hash'], protocol_hash=protocol_hash,
                  protocol=protocol, tokenizer_hash=corpus['tokenizer_hash'], runtime_config=config,
                  runtime=runtime, exact_reference=reference, counterfactual_pairs=control_pairs)
    paths = write_report(dest, result, reports, token_csv=not tier.endswith('_v2'))
    _atomic_json(dest / 'corpus_manifest.json', corpus)
    _atomic_json(dest / 'runtime.json', runtime)
    result['report_paths'] = {k: Path(p).name for k, p in paths.items()}
    return result
