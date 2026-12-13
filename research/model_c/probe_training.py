"""Bounded Model C GPU memory/training validation; no datasets or checkpoints."""

import argparse
from dataclasses import replace
import json
import math
import os
import resource
from time import perf_counter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tokens', type=int, default=8192)
    parser.add_argument('--steps', type=int, default=2)
    args = parser.parse_args()
    if not 1 <= args.tokens <= 65536 or not 1 <= args.steps <= 5:
        parser.error('use 1–65,536 tokens and 1–5 steps')
    os.environ.setdefault('MINI_LLM_BACKEND', 'cupy')
    os.environ.setdefault('MINI_LLM_OPTIMIZER_OFFLOAD', 'full')
    os.environ.setdefault('MINI_LLM_DUAL_RESOLUTION_PACKED_BACKWARD_CHUNK_TOKENS', '8192')
    os.environ.setdefault('MINI_LLM_LM_HEAD_CACHE_LOGITS', '0')
    os.environ.setdefault('MINI_LLM_MATRIX_POOL_BF16_LOCAL_UPSTREAM', '1')

    from mini_llm.backend import BACKEND_NAME, xp
    from mini_llm.config import ModelConfig
    from mini_llm.model.decoder_lm import DecoderLanguageModel
    from mini_llm.optim.hybrid_muon import HybridMuonAdamW
    from mini_llm.runtime_defaults import apply_runtime_defaults

    if BACKEND_NAME != 'cupy' or xp.cuda.runtime.is_hip:
        parser.error('requires the CUDA CuPy backend')
    if xp.cuda.runtime.getDeviceCount() != 1:
        parser.error('select one GPU with CUDA_VISIBLE_DEVICES')
    config = replace(ModelConfig.model_c(), dtype='bfloat16')
    apply_runtime_defaults('consumer-gpu', backend_name='cupy', config=config, training=True)
    start = perf_counter()
    pool = xp.get_default_memory_pool()

    def record(stage, **details):
        xp.cuda.get_current_stream().synchronize()
        free, total = xp.cuda.runtime.memGetInfo()
        print(json.dumps(dict(stage=stage, seconds=round(perf_counter()-start, 3),
                             live_bytes=pool.used_bytes(), reserved_bytes=pool.total_bytes(),
                             device_used_bytes=total-free,
                             process_peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
                             **details)), flush=True)

    model = DecoderLanguageModel(config)
    parameters = list(model.parameters())
    opt = HybridMuonAdamW(parameters, lr=1e-4, beta1=.9, beta2=.95, eps=1e-8, weight_decay=.1)
    record('initialized', gpu=xp.cuda.runtime.getDeviceProperties(0)['name'].decode(),
           parameters=sum(p.size for p in parameters), optimizer_host_bytes=opt.offload_host_bytes)
    tokens = (xp.arange(args.tokens, dtype=xp.int32) % (config.vocab_size - 2))[None, :]
    for step in range(args.steps):
        model.zero_grad()
        head, tape = model.forward_body(tokens, activation_checkpoint=True)
        replay = tape.get('block_replay_offload')
        record('forward', step=step, checkpoint_host_bytes=0 if replay is None else replay.used_bytes)
        del replay
        loss, loss_tape = model.chunked_lm_head_loss_forward(head, tokens + 1, chunk_tokens=1024)
        dx = model.chunked_lm_head_backward(loss_tape)
        del head, loss_tape
        record('loss_backward', step=step, loss=loss)
        if not math.isfinite(loss):
            raise FloatingPointError('nonfinite loss')
        model.backward_body(dx, tape)
        del dx, tape
        record('backward', step=step)
        opt.step()
        model.refresh_compute_buffers()
        record('optimizer', step=step)


if __name__ == '__main__':
    main()
