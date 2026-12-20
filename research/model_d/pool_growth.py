"""Isolated Model D allocator study. Default: validate captured groups on CPU only."""
import argparse
from dataclasses import replace
import json
import os
from pathlib import Path
import sys
import time

import numpy as np


MIB = 1024**2


def ordered_groups(manifest, batches, order, count):
    # The newest update failed; the beginning of the oldest one may have been evicted.
    step = manifest['trainer_step'] - 1
    groups = [b for b in batches if b['trainer_step'] == step and b['phase'] == 'training']
    if (manifest['role'] != 'owner-cuda' or not groups
            or [b['execution_batch'] for b in groups] != list(range(1, len(groups) + 1))
            or sum(b['metadata']['sampled_microbatches'] for b in groups) != 262):
        raise ValueError('need a complete preceding 262-draw owner update')
    for b in groups:
        x, y, meta = b['inputs'], b['targets'], b['metadata']
        lengths = meta['target_valid_lengths']
        if (b['activation_checkpoint'] or x.ndim != 2 or not 0 < x.size <= 4096
                or x.shape != y.shape or x.dtype != np.uint16 or y.dtype != np.uint16
                or max(x.max(), y.max()) >= 32768 or lengths.shape != (len(x),)
                or np.any((lengths < 1) | (lengths > x.shape[1]))
                or meta['target_loss_mask'].shape != x.shape
                or not np.array_equal(meta['target_loss_mask'], b['loss_mask'])
                or not 0 < b['valid_tokens'] == b['loss_mask'].sum()):
            raise ValueError(f"incompatible captured group {b['execution_batch']}")
    if order != 'captured':
        # Both arms use the same multiset, including when only the first N groups run.
        first = [next(i for i, b in enumerate(groups) if b['inputs'].shape == (1, width))
                 for width in (4096, 3200)]
        if order == 'short-first':
            first.reverse()
        groups = [groups[i] for i in first] + [b for i, b in enumerate(groups) if i not in first]
    if count is not None and not 2 <= count <= len(groups):
        raise ValueError('group count must be between two and one complete update')
    return groups[:count]


def prepare(trainer, batch):
    # Never reuse captured device descriptors or retain a prepared batch between passes.
    meta = batch['metadata'].copy()
    original = meta.pop('dual_resolution_metadata')
    group = trainer._prepare_token_budget_batch((batch['source'], batch['inputs'], batch['targets'], meta))
    rebuilt = group[3]
    if not np.array_equal(rebuilt['target_loss_mask'], batch['loss_mask']):
        raise ValueError('reconstructed loss mask differs from capture')
    for name in ('document_ids', 'position_ids', 'block_indices', 'block_valid'):
        if not np.array_equal(original[name], rebuilt['dual_resolution_metadata'][name]):
            raise ValueError(f'reconstructed {name} differs from capture')
    return group


def allocation_sites():
    # Do not materialize frame locals: snapshots of them can keep training tensors alive.
    sites = []
    frame = sys._getframe(1)
    while frame is not None:
        code = frame.f_code
        if '/mini_llm/' in code.co_filename:
            sites.append(f"{code.co_filename.rsplit('/', 1)[-1]}:{frame.f_lineno}:{code.co_name}")
        frame = frame.f_back
    return sites


def make_hook(cp, emit):
    pool = cp.get_default_memory_pool()

    class GrowthHook(cp.cuda.MemoryHook):
        name = 'model_d_pool_growth'

        def alloc_postprocess(self, device_id, mem_size, mem_ptr):
            # CuPy 14.2 _try_malloc charges the rounded size BEFORE _alloc, and
            # increments used_bytes only after _alloc returns. Never call memGetInfo here.
            charged = pool.total_bytes()
            live = pool.used_bytes()
            emit('backing_alloc', device=device_id, stream=int(cp.cuda.get_current_stream().ptr),
                 size=mem_size, success=bool(mem_ptr), charged=charged, live_before=live,
                 idle_before=charged - mem_size - live, free_blocks=pool.n_free_blocks(),
                 sites=allocation_sites())

    return GrowthHook()


def configure_cuda(config):
    from mini_llm.runtime_defaults import apply_runtime_defaults, context_training_defaults

    apply_runtime_defaults('consumer-gpu', backend_name='cupy', config=config,
                           training=True, precision='bf16-mixed')
    os.environ.update(context_training_defaults(config, 4096, 'cupy', 'consumer-gpu', 'bf16-mixed'))
    # Explicit owner overrides only. Never import environment variables or paths from a bundle.
    os.environ.update(MINI_LLM_ACTIVATION_CHECKPOINT='none', MINI_LLM_LM_HEAD_CACHE_LOGITS='0',
                      MINI_LLM_LM_HEAD_CHUNK_TOKENS='4096', MINI_LLM_SHORT_BATCH_TOKENS='4096',
                      MINI_LLM_SHORT_BATCH_WINDOW='512', MINI_LLM_DUAL_RESOLUTION_SHAPE_BUCKET='fine',
                      MINI_LLM_DUAL_RESOLUTION_CHECKPOINT_THRESHOLD='10240',
                      MINI_LLM_OPTIMIZER_OFFLOAD='full', MINI_LLM_OPTIMIZER_OFFLOAD_CHUNK_MB='16',
                      MINI_LLM_MODEL_D_RESIDENT_FFN_MIB='3072', MINI_LLM_MODEL_D_RETAIN_CONV_ROWS='4096')
    for flag in ('DIRECT_FFN_WGRAD', 'PACKED_SWIGLU_BWD', 'BF16_CONTEXT_GRAD', 'TUNED_SPARSE_KV',
                 'REUSE_SPARSE_DELTA', 'FUSED_PACKED_SWIGLU', 'DIRECT_FFN_TILE_OUTPUT',
                 'FUSE_RESIDUAL_NORM', 'FUSED_QKV_GRAD', 'FUSE_NORM_BACKWARD', 'CONSUME_FFN_CACHE',
                 'GROUP_SPARSE_HEADS', 'GROUP_LOCAL_HEADS', 'PIPELINE_ADAMW'):
        os.environ['MINI_LLM_MODEL_D_' + flag] = '1'


def run_cuda(config, groups, args, output):
    from mini_llm.backend import BACKEND_NAME, xp as cp
    from mini_llm.model.decoder_lm import DecoderLanguageModel
    from mini_llm.train_extended import ExtendedTrainer

    if (BACKEND_NAME != 'cupy' or cp.cuda.runtime.is_hip or cp.cuda.runtime.getDeviceCount() != 1
            or not cp.__version__.startswith('14.2.')):
        raise RuntimeError('requires one explicitly isolated NVIDIA device and CuPy 14.2.x')
    if cp.cuda.runtime.memGetInfo()[0] < 14 * 1024**3:
        raise RuntimeError('need an idle GPU with at least 14 GiB free before model initialization')
    configure_cuda(config)
    pool = cp.get_default_memory_pool()
    context = {}

    def emit(event, **fields):
        output.write(json.dumps(dict(time_ns=time.time_ns(), event=event, **context, **fields)) + '\n')

    def boundary(event, **fields):
        cp.cuda.Device().synchronize()
        free, total = cp.cuda.runtime.memGetInfo()
        emit(event, live=pool.used_bytes(), reserved=pool.total_bytes(), free=free,
             outside=total - free - pool.total_bytes(), free_blocks=pool.n_free_blocks(), **fields)
        output.flush()

    def replay(_microsteps):
        for index, batch in enumerate(groups, 1):
            context.update(group=index, captured_group=batch['execution_batch'],
                           source=batch['source'], shape=batch['inputs'].shape)
            yield prepare(trainer, batch)
            emit('group_end', live=pool.used_bytes(), reserved=pool.total_bytes())
        context.clear()
        context.update(update=trainer.step + 1, stage='finish_update')

    boundary('start', device=os.environ['CUDA_VISIBLE_DEVICES'], cupy=cp.__version__,
             order=args.order, groups=len(groups), cleanup=args.cleanup, run_id=args.run_id)
    model = DecoderLanguageModel(config, rng_seed=42, dtype='bfloat16')
    trainer = ExtendedTrainer(model, [], [], batch_size=1, seq_length=4096, eos_token_id=1,
                              grad_accum_steps=sum(b['metadata']['sampled_microbatches'] for b in groups),
                              gradient_accumulation_weighting='supervised_tokens', optimizer_kind='adamw',
                              warmup_steps=2000, total_steps=100000, peak_lr=1e-3, min_lr_ratio=0.03,
                              adam_beta1=0.9, adam_beta2=0.95, adam_eps=1e-8)
    trainer._token_budget_batches = replay
    boundary('initialized')
    pool.free_all_blocks()
    boundary('cold_pool')
    with make_hook(cp, emit):
        for update in range(1, args.repeat + 1):
            context.clear()
            context.update(update=update)
            loss, norm = trainer.train_step()
            boundary('update_end', loss=float(loss), grad_norm=float(norm))
            if args.cleanup and update < args.repeat:
                from benchmarks.live_suite import _release_benchmark_device_memory
                _release_benchmark_device_memory()
                boundary('after_cleanup')
    pool.free_all_blocks()
    boundary('final_trim')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bundle', type=Path)
    parser.add_argument('--order', choices=('captured', 'short-first', 'full-first'), default='captured')
    parser.add_argument('--groups', type=int, help='limit groups per update (default: full update)')
    parser.add_argument('--repeat', type=int, choices=range(1, 5), default=2)
    parser.add_argument('--cleanup', action='store_true', help='run live-suite cleanup between updates')
    parser.add_argument('--cuda', action='store_true', help='explicitly run isolated CUDA study')
    parser.add_argument('--output', type=Path, help='new JSONL file, required with --cuda')
    args = parser.parse_args()
    if args.cuda:
        device = os.environ.get('CUDA_VISIBLE_DEVICES', '')
        if not args.output or not device.startswith('GPU-') or ',' in device:
            parser.error('select one idle GPU by UUID and supply a new --output')
        if any(k.startswith('MINI_LLM_') and k != 'MINI_LLM_BACKEND' for k in os.environ):
            parser.error('launch in a clean environment without inherited MINI_LLM_* training settings')
    os.environ['MINI_LLM_BACKEND'] = 'cupy' if args.cuda else 'numpy'
    from mini_llm.config import ModelConfig
    from mini_llm.diagnostics.failure_capture import load_failure_capture

    manifest, batches = load_failure_capture(args.bundle)
    args.run_id = manifest['run_id']
    groups = ordered_groups(manifest, batches, args.order, args.groups)
    config = replace(ModelConfig.model_d(), context_length=4096, dtype='bfloat16')
    if args.cuda:
        with args.output.open('x', encoding='utf8') as output:
            run_cuda(config, groups, args, output)
    else:
        from mini_llm.train_extended import ExtendedTrainer
        # Only the metadata builder is needed; no weights, optimizer, or dataset.
        trainer = ExtendedTrainer.__new__(ExtendedTrainer)
        trainer.dual_resolution_config = config.dual_resolution
        trainer.eos_token_id = 1
        trainer.compact_grouped_ffn_padding = True
        from types import SimpleNamespace
        trainer.model = SimpleNamespace(config=config)
        for batch in groups:
            prepare(trainer, batch)
        print(json.dumps(dict(run_id=args.run_id, update=groups[0]['trainer_step'] + 1,
                              groups=len(groups), first_shapes=[b['inputs'].shape for b in groups[:2]],
                              valid_tokens=sum(float(b['valid_tokens']) for b in groups), cuda=False)))


if __name__ == '__main__':
    main()
