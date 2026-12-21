"""Fixed paired microbatch splits over the native heterogeneous host transport."""
from contextlib import contextmanager
from dataclasses import asdict
import json
import math
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import traceback

import numpy as np

from .backend import BACKEND_NAME, asnumpy, validate_bfloat16_backend, xp
from .config import ModelConfig
from .heterogeneous_production import Channel, ROOT, _copy, _fused_peer_reduce
from .jepa import Batch, JepaConfig, PackedViews, _merge_metrics, _scalars, accumulate_batches
from .model.decoder_lm import DecoderLanguageModel
from .model.semantic_head import SemanticHead


def peer_config(path, previous, acknowledge):
    config = json.loads(Path(path).read_text()) if path else None
    if previous is not None and previous.get('peer') != config:
        raise ValueError('paired resume requires the same heterogeneous peer configuration')
    if not path:
        if acknowledge:
            raise ValueError('paired fork acknowledgement requires a peer configuration')
        return None
    if previous is None and not acknowledge:
        raise ValueError('adding paired draws requires --acknowledge-heterogeneous-fork')
    if not isinstance(config, dict) or set(config) - {
        'python', 'backend', 'expected_runtime', 'device', 'owner_cuda_uuid', 'jepa_microbatches',
        'timeout_s', 'work_dir', 'log_file', 'env', 'jepa_runtime',
    }:
        raise ValueError('use a JEPA peer profile, not a CE draw pool')
    if any(not isinstance(config.get(k), str) or not config[k] for k in ('python', 'work_dir', 'log_file')):
        raise ValueError('paired peer requires python, work_dir and log_file')
    policy = config.get('jepa_runtime')
    if policy is not None:
        if (not isinstance(policy, dict) or set(policy) != {'profile', 'pack_width', 'resident_rows', 'optimizer_offload', 'lm_head_chunk'}
                or policy['profile'] != 'consumer-gpu' or policy['optimizer_offload'] != 'full'
                or any(type(policy[k]) is not int or policy[k] < 0 for k in ('pack_width', 'resident_rows', 'lm_head_chunk'))
                or policy['lm_head_chunk'] == 0):
            raise ValueError('invalid paired peer jepa_runtime budgets or profile')
    count = config.get('jepa_microbatches')
    if type(count) is not int or count < 1:
        raise ValueError('peer jepa_microbatches must be a positive integer')
    timeout = config.get('timeout_s', 1800)
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError('invalid paired peer timeout')
    if config.get('backend') != BACKEND_NAME or BACKEND_NAME not in ('cupy', 'numpy'):
        raise ValueError('paired replicas require matching native backends')
    env = config.get('env', {})
    if set(env) - {'CUDA_VISIBLE_DEVICES', 'OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS'}:
        raise ValueError('paired peer must inherit owner numerical settings')
    if BACKEND_NAME == 'cupy':
        owner = config.get('owner_cuda_uuid', '')
        peer = env.get('CUDA_VISIBLE_DEVICES', '')
        if (not policy or config.get('expected_runtime') != 'cuda' or xp.cuda.runtime.is_hip or config.get('device') != 0
                or os.environ.get('CUDA_VISIBLE_DEVICES') != owner or owner == peer
                or any(len(name) != 40 or not name.startswith('GPU-') or ',' in name for name in (owner, peer))):
            raise ValueError('select distinct owner and peer CUDA UUIDs matching the paired profile')
    return config


def _write_batches(path, batches):
    # Transfer the exact CPU-prepared rows, not a second draw from the campaign.
    arrays = {}
    for i, b in enumerate(batches):
        fields = dict(indices=b.indices, inputs=b.inputs, targets=b.targets, mask=b.mask,
                      equivalence_ids=b.equivalence_ids,
                      counts=[b.tokens_a, b.tokens_b, b.packed.stride if b.packed else 0])
        if b.packed:
            fields.update(vars(b.packed))
            del fields['stride']
        arrays.update({f'{i}_{k}': v for k, v in fields.items() if v is not None})
    np.savez(path, **arrays)


def _read_batches(path, count):
    batches = []
    with np.load(path, allow_pickle=False) as data:
        for i in range(count):
            prefix = f'{i}_'
            a, b, stride = map(int, data[prefix+'counts'])
            packed = None
            if stride:
                packed = PackedViews(data[prefix+'documents'], data[prefix+'positions'], data[prefix+'rows'],
                                     stride, data.get(prefix+'active_rows'))
            batches.append(Batch(tuple(data[prefix+'indices'].tolist()), data[prefix+'inputs'],
                                 data[prefix+'targets'], data[prefix+'mask'], a, b, packed,
                                 data.get(prefix+'equivalence_ids')))
    return batches


def _schema(params):
    return [[p.name, list(p.shape), str(p.data.dtype)] for p in params]


def _weights(params, buffer, outward):
    # Semantic norms and residual alpha are FP32 even on a BF16 backbone.
    # Use disjoint slices so every native BF16 bit and FP32 scalar survives.
    bf16 = [p for p in params if str(p.data.dtype) == 'bfloat16']
    fp32 = [p for p in params if str(p.data.dtype) == 'float32']
    if len(bf16) + len(fp32) != len(params):
        raise TypeError('unsupported paired parameter dtype')
    offset = sum(p.size for p in fp32)
    _copy(fp32, buffer[:offset], 'data', outward)
    if bf16:
        _copy(bf16, buffer[offset:].view(np.uint16), 'data', outward)


class JepaPeer:
    def __init__(self, channel, config, directory, params, buffer):
        self.channel, self.params, self.buffer = channel, params, buffer
        self.path = directory / 'batches.npz'
        self.count = config['jepa_microbatches']
        self.timeout = config.get('timeout_s', 1800)
        self.round = 0
        ready = channel.receive(self.timeout)
        if ready != dict(event='ready', schema=_schema(params)):
            raise RuntimeError('paired peer parameter schema mismatch')

    def begin(self, batches, options):
        self.round += 1
        self.tokens = sum(b.tokens for b in batches)
        _write_batches(self.path, batches)
        _weights(self.params, self.buffer, True)
        self.channel.send(command='begin', round=self.round, options=options)

    def reduce(self, totals, probes):
        start = time.monotonic()
        result = self.channel.receive(self.timeout)
        self.drain_s = time.monotonic() - start
        if (result.get('event') != 'gradients' or result['round'] != self.round
                or result['tokens'] != self.tokens or result['count'] != self.count
                or totals.keys() != result['metrics'].keys() or probes.keys() != result['probes'].keys()):
            raise RuntimeError('paired peer returned mismatched update')
        # Both branches were normalized globally before backward. Reweighting
        # the combined gradient by a local token fraction would corrupt VICReg.
        if BACKEND_NAME == 'cupy':
            if _fused_peer_reduce(self.params, self.buffer, 1., 1.):
                raise FloatingPointError('nonfinite paired peer gradient')
        else:
            offset = 0
            for p in self.params:
                p.grad += self.buffer[offset:offset+p.size].reshape(p.shape)
                offset += p.size
        _merge_metrics(totals, result['metrics'])
        for key, value in result['probes'].items():
            probes[key] += xp.asarray(value, dtype=xp.float32)


@contextmanager
def paired_peer(config, model, head, cfg):
    params = model.optimization_parameters() + head.parameters()
    count = sum(p.size for p in params)
    log_path = ROOT / config['log_file']
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=config['work_dir'], prefix='jepa-') as tmp, log_path.open('a') as log:
        directory = Path(tmp)
        if shutil.disk_usage(directory).free < 4 * count + 128 * 2**20:
            raise OSError('insufficient paired exchange space for FP32 gradients and batches')
        # Only one side owns this buffer at a time. The peer finishes importing
        # weights before reusing it for gradients; the owner waits for export.
        buffer = np.memmap(directory / 'exchange', mode='w+', dtype=np.float32, shape=(count,))
        setup = dict(model=asdict(model.config), jepa=asdict(cfg), count=config['jepa_microbatches'])
        (directory / 'setup.json').write_text(json.dumps(setup))
        env = dict(os.environ, **config.get('env', {}))
        env['MINI_LLM_BACKEND'] = BACKEND_NAME
        parent, child = socket.socketpair()
        with parent, child:
            channel = Channel(parent)
            command = [str(ROOT / config['python']), '-u', '-m', 'mini_llm.jepa_peer', str(child.fileno()), tmp]
            proc = subprocess.Popen(command, cwd=ROOT, env=env, pass_fds=(child.fileno(),),
                                    stdout=log, stderr=subprocess.STDOUT)
            child.close()
            try:
                yield JepaPeer(channel, config, directory, params, buffer)
            finally:
                if proc.poll() is None:
                    try:
                        channel.send(command='stop')
                        proc.wait(timeout=5)
                    except (OSError, subprocess.TimeoutExpired):
                        proc.kill()
                        proc.wait(timeout=5)



def _worker(channel, directory):
    setup = json.loads((directory / 'setup.json').read_text())
    arch = ModelConfig(**setup['model'])
    cfg = JepaConfig.from_dict(**setup['jepa'])
    if BACKEND_NAME == 'cupy':
        if xp.cuda.runtime.is_hip or xp.cuda.runtime.getDeviceCount() != 1:
            raise RuntimeError('expected one visible CUDA peer')
        validate_bfloat16_backend()
    model = DecoderLanguageModel(arch, rng_seed=0, dtype=arch.dtype)
    head = SemanticHead(cfg.semantic_head, dtype=arch.dtype)
    params = model.optimization_parameters() + head.parameters()
    buffer = np.memmap(directory / 'exchange', mode='r+', dtype=np.float32)
    channel.send(event='ready', schema=_schema(params))
    while True:
        message = channel.receive(None)
        if message['command'] == 'stop':
            return
        if message['command'] != 'begin':
            raise RuntimeError('unexpected paired command')
        _weights(params, buffer, False)
        model.refresh_compute_buffers()
        for p in params:
            p.zero_grad()
        batches = _read_batches(directory / 'batches.npz', setup['count'])
        totals, probes = accumulate_batches(model, head, batches, cfg, **message['options'])
        _copy(params, buffer, 'grad', True, direct_fp32_export=True)
        channel.send(event='gradients', round=message['round'], count=len(batches),
                     tokens=sum(b.tokens for b in batches), metrics=_scalars(totals),
                     probes={k: asnumpy(v).tolist() for k, v in probes.items()})


if __name__ == '__main__':
    with socket.socket(fileno=int(sys.argv[1])) as sock:
        channel = Channel(sock)
        try:
            _worker(channel, Path(sys.argv[2]))
        except Exception:
            channel.send(event='error', message=traceback.format_exc())
            raise
