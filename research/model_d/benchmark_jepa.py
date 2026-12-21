"""Bounded synthetic CE / JEPA sweep or matched campaign updates on one idle CUDA GPU."""
import argparse
from dataclasses import asdict, replace
import gc
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time

import numpy as np

from mini_llm.backend import BACKEND_NAME, synchronize, validate_bfloat16_backend, xp
from mini_llm.config import ModelConfig
from mini_llm.data.jepa import Pair, PairStream
from mini_llm.jepa import JepaConfig, pair_batch, train_step
from mini_llm.model.decoder_lm import DecoderLanguageModel
from mini_llm.model.semantic_head import SemanticHead, SemanticHeadConfig
from mini_llm.optim.adamw import AdamW
from mini_llm.runtime_defaults import apply_runtime_defaults
from mini_llm.tokenizer import FastBPETokenizer
from research.model_c import compile_trace


def _peak_tracker(pool):
    # Include live model and optimizer allocations. Never hook timed updates.
    class Peak(xp.cuda.MemoryHook):
        current = peak = pool.used_bytes()

        def malloc_postprocess(self, **kw):
            self.current += kw['mem_size']
            self.peak = max(self.peak, self.current)

        def free_postprocess(self, **kw):
            self.current -= kw['mem_size']

    return Peak()


def measure(length, iterations, args):
    pool = xp.get_default_memory_pool()
    gc.collect()
    pool.free_all_blocks()
    model = DecoderLanguageModel(ModelConfig.model_d(), rng_seed=args.seed, dtype='bfloat16')
    optim = AdamW(model.optimization_parameters())
    cfg = JepaConfig(pairs_per_batch=args.pairs)
    head = head_optim = None
    if iterations is not None:
        cfg = replace(cfg, semantic_head=SemanticHeadConfig(iterations=iterations))
        head = SemanticHead(cfg.semantic_head, rng_seed=args.seed + 1, dtype='bfloat16')
        head_optim = AdamW(head.parameters())
    rng = np.random.default_rng(args.seed + 25)
    rows = rng.integers(3, model.config.vocab_size, size=(args.pairs, 2, length))
    batch = pair_batch([Pair(i, tuple(a), tuple(b)) for i, (a, b) in enumerate(rows)], 1, length)
    events = {key: xp.cuda.Event() for key in ('forward_start', 'forward_end', 'backward_start', 'backward_end')}

    def mark(name):
        events[name].record()

    def step():
        train_step(model, head, optim, head_optim, [batch], cfg, lr=1e-6, mark=mark)
        synchronize()

    tracker = _peak_tracker(pool)
    with tracker:
        step()
    times = []
    for _ in range(args.steps):
        start = time.perf_counter()
        step()
        seconds = time.perf_counter() - start
        ms = [xp.cuda.get_elapsed_time(events[k + '_start'], events[k + '_end']) if head else 0.
              for k in ('forward', 'backward')]
        times.append([seconds, *ms])
    wall, forward, backward = np.mean(times, axis=0)
    return dict(length=length, iterations=iterations, head_parameters=sum(p.size for p in head.parameters()) if head else 0,
                seconds=wall, tokens_s=batch.tokens / wall, pairs_s=args.pairs / wall,
                head_forward_ms=forward, head_backward_ms=backward,
                peak_live_mib=tracker.peak / 2**20, pool_reserved_mib=pool.total_bytes() / 2**20)


def _fingerprint(data):
    return hashlib.sha256(json.dumps(data, separators=(',', ':')).encode()).hexdigest()


def _campaign_batches(args, architecture, cfg):
    tokenizer = FastBPETokenizer.load(str(args.tokenizer))
    if (tokenizer._tokenizer.token_to_id(tokenizer.eos_token) != 1 or
            tokenizer._tokenizer.get_vocab_size() != architecture.tokenizer_vocab_size):
        raise ValueError('campaign requires the Model D tokenizer with EOS ID 1')
    stream = PairStream(args.dataset, split='train', seed=args.seed, tokenizer=args.tokenizer)
    # A single take rejects wraparound, including repeats across update boundaries.
    rows = stream.take(args.steps * args.accum * args.pairs)
    work = dict(campaign=stream.state_dict()['campaign'], split='train', seed=args.seed,
                model='model-d', precision='bf16-mixed', context=4096, eos=1, chunk=1024,
                optimizer='adamw', lr=1e-6, grad_clip=1., jepa=asdict(cfg),
                steps=args.steps, accum=args.accum, microbatches=[])
    batches = []
    for i in range(0, len(rows), args.pairs):
        pairs = rows[i:i + args.pairs]
        ids = [p.index for p in pairs]
        tokens = sum(len(p.a) + len(p.b) for p in pairs)
        # Preserve order, view boundaries and microbatch membership, never padding.
        work['microbatches'].append(dict(pair_ids=ids, pair_ids_sha256=_fingerprint(ids),
                                         tokens_sha256=_fingerprint([(p.a, p.b) for p in pairs]),
                                         supervised_tokens=tokens))
        batch = pair_batch(pairs, 1, 4096, pack_width=args.pack_width, compact_ffn=args.compact_ffn)
        if list(batch.indices) != ids or batch.tokens != tokens or batch.inputs.size < tokens:
            raise ValueError(f'microbatch {len(batches)} changed pair order or token accounting')
        batches.append(batch)
    if args.match_log is not None:
        reference = json.loads(args.match_log.read_text())
        if reference.get('work') != work:
            raise ValueError('comparison rejected: campaign, update contract or raw pair/token fingerprints differ')
    return work, [batches[i:i + args.accum] for i in range(0, len(batches), args.accum)]


class _StageTimes:
    """Reuse one event pair per call; only read events after the update fence."""

    def __init__(self, model, optim, head_optim, accum):
        counts = dict(body_forward=accum, ce=accum, body_backward=accum,
                      head_forward=accum, head_backward=accum, optimizer=2)
        self.events = {stage: [(xp.cuda.Event(), xp.cuda.Event()) for _ in range(n)]
                       for stage, n in counts.items()}
        self.used = dict.fromkeys(counts, 0)
        self._wrap(model, 'forward_body', 'body_forward')
        self._wrap(model, 'chunked_lm_head_loss_and_backward', 'ce')
        self._wrap(model, 'backward_body', 'body_backward')
        self._wrap(optim, 'step', 'optimizer')
        self._wrap(head_optim, 'step', 'optimizer')

    def _wrap(self, obj, name, stage):
        method = getattr(obj, name)

        def timed(*args, **kwargs):
            start, end = self.events[stage][self.used[stage]]
            start.record()
            result = method(*args, **kwargs)
            end.record()
            self.used[stage] += 1
            return result

        setattr(obj, name, timed)

    def mark(self, name):
        direction, edge = name.split('_')
        stage = 'head_' + direction
        start, end = self.events[stage][self.used[stage]]
        if edge == 'start':
            start.record()
        else:
            end.record()
            self.used[stage] += 1

    def elapsed_ms(self):
        result = {}
        for stage, events in self.events.items():
            if self.used[stage] != len(events):
                raise RuntimeError(f'incomplete update: missing {stage} events')
            result[stage] = sum(xp.cuda.get_elapsed_time(a, b) for a, b in events)
            self.used[stage] = 0
        return result


def _memory_sample(pool, optim, head_optim):
    free, total = xp.cuda.runtime.memGetInfo()
    return dict(pool_live_mib=pool.used_bytes() / 2**20, pool_reserved_mib=pool.total_bytes() / 2**20,
                driver_used_mib=(total - free) / 2**20, driver_free_mib=free / 2**20,
                optimizer_pinned_host_mib=(optim.offload_host_bytes + head_optim.offload_host_bytes) / 2**20)


def _campaign(args, trace):
    architecture = ModelConfig.model_d()
    cfg = JepaConfig(pairs_per_batch=args.pairs)
    if (not architecture.is_model_d or architecture.context_length < 4096 or
            cfg.semantic_head.state_dim != architecture.d_model or not cfg.semantic_head.exclude_eos):
        raise ValueError('incompatible Model D or semantic head configuration')
    work, updates = _campaign_batches(args, architecture, cfg)
    os.environ.update(MINI_LLM_MODEL_D_RESIDENT_FFN_MIB=str(args.resident_ffn_mib),
                      MINI_LLM_ACTIVATION_CHECKPOINT=args.checkpoint, MINI_LLM_LM_HEAD_CHUNK_TOKENS='1024',
                      MODEL_C_COMPILE_TRACE_DIR=trace, MODEL_C_COMPILE_TRACE_ROLE='owner')
    # Keep placement matched even though reference supplies no performance defaults.
    os.environ.setdefault('MINI_LLM_OPTIMIZER_OFFLOAD', 'full')
    runtime = apply_runtime_defaults(args.profile, backend_name='cupy', config=architecture,
                                     training=True, precision='bf16-mixed')
    compile_trace.install()
    validate_bfloat16_backend()
    model = DecoderLanguageModel(replace(architecture, dtype='bfloat16'), rng_seed=args.seed, dtype='bfloat16')
    head = SemanticHead(cfg.semantic_head, rng_seed=args.seed + 1, dtype='bfloat16')
    optim = AdamW(model.optimization_parameters())
    head_optim = AdamW(head.parameters())
    pipeline = optim.master_weights_offloaded and os.environ.get('MINI_LLM_MODEL_D_PIPELINE_ADAMW') == '1'
    slots = [len(o._pipeline_slots) for o in (optim, head_optim)]
    if runtime.resolved != args.profile or slots != ([2, 2] if pipeline else [0, 0]):
        raise RuntimeError(f'profile or AdamW pipeline mismatch: {runtime.resolved}, {pipeline=}, {slots=}')
    device = xp.cuda.runtime.getDeviceProperties(0)['name']
    config = dict(device=device.decode() if isinstance(device, bytes) else device,
                  profile=runtime.resolved, applied=dict(runtime.applied), pack_width=args.pack_width,
                  checkpoint=args.checkpoint, resident_ffn_mib=args.resident_ffn_mib,
                  optimizer_offload=optim.offload_mode, adamw_pipeline_slots=slots,
                  compact_ffn=args.compact_ffn, bucket_4k=model.blocks[0].conv_ffn.bucket_4k_tape,
                  ordered_reductions=model.final_norm.ordered_wgrad,
                  split_replay_mib=int(os.environ.get('MINI_LLM_MODEL_D_SPLIT_REPLAY_MIB', 0)),
                  optimizer_stage_mib=(optim.offload_stage_bytes + head_optim.offload_stage_bytes) / 2**20)
    print(json.dumps(dict(config=config)), flush=True)
    stages = _StageTimes(model, optim, head_optim, args.accum)
    pool = xp.get_default_memory_pool()

    def step(batches):
        metrics = train_step(model, head, optim, head_optim, batches, cfg, lr=work['lr'],
                             chunk=1024, checkpoint=args.checkpoint == 'block', mark=stages.mark)
        xp.cuda.runtime.deviceSynchronize()
        return metrics

    xp.cuda.runtime.deviceSynchronize()
    tracker = _peak_tracker(pool)
    # Observe actual decoder dispatch only during prewarm, outside timing.
    from unittest.mock import patch
    body = model.forward_body
    ffn = model.blocks[0].conv_ffn
    ffn_forward = ffn.forward
    split_counts, active_counts = [], []

    def observe_body(*args, **kwargs):
        # An unsplit backward replays this same FFN. Count only the initial
        # forward when validating the logical-to-physical row mapping.
        with patch.object(ffn, 'forward', observe_ffn):
            result = body(*args, **kwargs)
        split_counts.append(len(result[1].get('model_d_attention_inputs', {})))
        return result

    def observe_ffn(x, **kwargs):
        rows = kwargs.get('active_rows')
        active_counts.append(rows.size if rows is not None else x.size // x.shape[-1])
        return ffn_forward(x, **kwargs)

    with tracker, patch.object(model, 'forward_body', observe_body):
        for batches in updates:
            step(batches)
            stages.elapsed_ms()
    flat = [b for batches in updates for b in batches]
    expected = [len(b.packed.active_rows) if b.packed and b.packed.active_rows is not None
                else b.inputs.size for b in flat]
    if active_counts != expected:
        raise RuntimeError(f'FFN dispatch mismatch: {active_counts} != {expected}')
    if args.checkpoint == 'block' and config['split_replay_mib'] and not any(split_counts):
        raise RuntimeError('split replay requested but no attention inputs retained')
    config.update(observed_split_layers=split_counts, observed_ffn_rows=active_counts)
    # summarize() pads each window by 100 ms for subprocess log-reader lag.
    time.sleep(0.11)
    windows, records = [], []
    for index, batches in enumerate(updates, 1):
        start = time.monotonic()
        metrics = step(batches)
        end = time.monotonic()
        windows.append((end, end - start))
        if optim.step_index != args.steps + index or head_optim.step_index != optim.step_index:
            raise RuntimeError('both optimizers must advance once per complete update')
        records.append(dict(step=index, optimizer_step=optim.step_index, seconds=end - start,
                            supervised_tokens=sum(b.tokens for b in batches),
                            physical_tokens=sum(b.inputs.size for b in batches),
                            ffn_rows=sum(len(b.packed.active_rows) if b.packed is not None and
                                         b.packed.active_rows is not None else b.inputs.size for b in batches),
                            stage_ms=stages.elapsed_ms(), loss=metrics['loss'], grad_norm=metrics['grad_norm'],
                            post_update=_memory_sample(pool, optim, head_optim)))
    ready, phases = compile_trace.summarize(trace, windows, roles=('owner',))
    if 'owner' not in ready or any(p['owner']['builds'] for p in phases):
        raise RuntimeError(f'comparison rejected: missing compiler trace or timed builds: {ready}, {phases}')
    for record, phase in zip(records, phases):
        record['compiler'] = phase['owner']
        print(json.dumps(record, allow_nan=False), flush=True)
    seconds = sum(r['seconds'] for r in records)
    tokens = sum(r['supervised_tokens'] for r in records)
    summary = dict(seconds=seconds, supervised_tokens=tokens, tokens_s=tokens / seconds,
                   physical_tokens=sum(r['physical_tokens'] for r in records),
                   pairs_s=args.pairs * args.accum * args.steps / seconds,
                   warmup_updates=args.steps, warmup_peak_live_mib=tracker.peak / 2**20,
                   mean_stage_ms={k: sum(r['stage_ms'][k] for r in records) / args.steps
                                  for k in records[0]['stage_ms']})
    if args.keep_log is not None:
        with args.keep_log.open('x') as out:
            json.dump(dict(work=work, config=config, updates=records, summary=summary), out, allow_nan=False)
    print(json.dumps(dict(summary=summary), allow_nan=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--steps', type=int, default=3, help='timed updates (default: 3)')
    parser.add_argument('--pairs', type=int, help='pairs per microbatch (campaign: 32, synthetic: 8)')
    parser.add_argument('--seed', type=int, default=42, help='model and data seed (default: 42)')
    parser.add_argument('--lengths', type=int, nargs='+', help='synthetic sweep only (default: 32 64)')
    group = parser.add_argument_group('campaign: prewarm each complete update, then replay the same train rows')
    group.add_argument('--dataset', type=Path, metavar='PATH', help='verified campaign root; enables real updates')
    group.add_argument('--tokenizer', type=Path, metavar='PATH', help='original campaign tokenizer.json')
    group.add_argument('--accum', type=int, default=1, help='microbatches per update (default: 1)')
    group.add_argument('--profile', choices=('reference', 'consumer-gpu'), default='consumer-gpu')
    group.add_argument('--pack-width', type=int, default=0, help='physical packing width (default: 0, unpacked)')
    group.add_argument('--compact-ffn', action='store_true', help='compact packed views to aligned FFN tiles')
    group.add_argument('--checkpoint', choices=('block', 'none'), default='block', help='activation replay (default: block)')
    group.add_argument('--resident-ffn-mib', type=int, default=0, help='resident FFN budget (default: 0)')
    group.add_argument('--match-log', type=Path, metavar='FILE', help='require identical logical work to a kept run')
    group.add_argument('--keep-log', type=Path, metavar='FILE', help='new scratch JSON file; never overwritten')
    args = parser.parse_args()
    if args.pairs is None:
        args.pairs = 32 if args.dataset else 8
    if min(args.steps, args.accum) < 1 or args.pairs < 2 or args.seed < 0:
        parser.error('require positive steps and accum, at least two pairs and a nonnegative seed')
    if not 0 <= args.pack_width <= 4096 or args.resident_ffn_mib < 0:
        parser.error('require pack width in [0, 4096] and a nonnegative resident FFN budget')
    if args.dataset:
        if not args.tokenizer or args.lengths:
            parser.error('--dataset requires --tokenizer and cannot be combined with --lengths')
        if args.keep_log and (args.keep_log.exists() or args.keep_log.is_symlink() or
                              args.keep_log.resolve().is_relative_to(args.dataset.resolve())):
            parser.error('--keep-log must be a new scratch file outside the campaign')
    elif (args.tokenizer or args.keep_log or args.match_log or args.pack_width or args.compact_ffn or args.resident_ffn_mib or
          args.accum != 1 or args.profile != 'consumer-gpu' or args.checkpoint != 'block'):
        parser.error('campaign options require --dataset and --tokenizer')
    if (BACKEND_NAME != 'cupy' or not os.environ.get('CUDA_VISIBLE_DEVICES') or
            xp.cuda.runtime.getDeviceCount() != 1 or xp.cuda.runtime.is_hip):
        parser.error('select exactly one idle CUDA GPU with CUDA_VISIBLE_DEVICES and the cupy backend')
    if args.dataset:
        with TemporaryDirectory(prefix='jepa-compile-') as trace:
            _campaign(args, trace)
        return
    args.lengths = args.lengths or [32, 64]
    print(xp.cuda.runtime.getDeviceProperties(0)['name'], vars(args), flush=True)
    for length in args.lengths:
        for iterations in (None, 0, 1, 3, 5):
            print(json.dumps(measure(length, iterations, args)), flush=True)


if __name__ == '__main__':
    main()
