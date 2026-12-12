#!/usr/bin/env python3
"""Finite, owned installed-Strata HTTP reference. No restart, config mutation or GPU microbench.

Run with the installed Strata Python so preparation uses its real tokenizer/template.
Every invocation has a hard deadline (including teardown); only its own process group is signalled.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import hmac
import json
import math
import os
import re
from pathlib import Path
import secrets
import signal
import socket
import subprocess
import sys
import time

import benchmark_qwen4exp_serving as bench

ROOT = Path(__file__).resolve().parents[1]
INSTALL = Path('/home/lucka/.local/share/strata')
TERMINAL = INSTALL / 'terminal/0.1.59.1'
ENGINE = INSTALL / 'components/engine/0.1.59-linux-x86_64-cuda-cuda13/strata'
GPU = 'GPU-bea264b4-9e76-3be5-5883-7bde3fe9f82d'
GIB = 1024**3


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def launch_attestation(key, config_bytes, argv):
    # Installed serve/launch_identity.py's strata-owned-launch-v1 wire contract.
    args = json.dumps(argv, ensure_ascii=False, separators=(',', ':')).encode('utf-8')
    message = (b'strata-owned-launch-v1\0' + len(config_bytes).to_bytes(8, 'big') + config_bytes +
               len(args).to_bytes(8, 'big') + args)
    return hmac.new(key, message, hashlib.sha256).hexdigest()


def verify_owned_ready(http, ready_path, pid, port, model, expected_attestation):
    record = json.loads(ready_path.read_text())
    expected = dict(schema_version=1, pid=pid, bound_host='127.0.0.1', bound_port=port,
                    api_url=f'http://127.0.0.1:{port}', model_id=model,
                    model_state='ready', api_state='ready')
    if any(record.get(k) != v for k, v in expected.items()) or not record.get('instance_id'):
        raise ValueError('Owned ready-file identity mismatch')
    telemetry = http.probe('/v1/telemetry')
    snapshot = telemetry.get('json')
    instance = snapshot.get('instance', {}) if isinstance(snapshot, dict) else {}
    proof = instance.get('launch_attestation')
    if (telemetry.get('status') != 200 or instance.get('id') != record['instance_id'] or
            instance.get('state') != 'ready' or not isinstance(proof, str) or
            not hmac.compare_digest(proof, expected_attestation)):
        raise ValueError('Owned launch attestation verification failed')
    return record['instance_id']


def memory():
    return {line.split(':')[0]: int(line.split()[1]) * 1024
            for line in Path('/proc/meminfo').read_text().splitlines()
            if line.split(':')[0] in ('MemTotal', 'MemAvailable', 'SwapFree')}


def flag_value(cfg, flag):
    args = cfg['args']
    if args.count(flag) != 1 or args.index(flag) + 1 >= len(args):
        raise ValueError('Exactly one valued ' + flag + ' required')
    return args[args.index(flag) + 1]


def production_policy(cfg):
    """These settings become proof-bound by the existing launch attestation, not runtime claims."""
    required = {'--suffix-draft': '0', '--lookup-max-t': '0', '--lookup-chain': '0',
                '--prompt-cache': '0', '--conversation-cache-mib': '0'}
    if cfg.get('mtp') is not False or cfg.get('drafting') != 'off':
        raise ValueError('Explicit mtp=false and drafting=off required')
    if cfg.get('user_args') or any(x in cfg['args'] for x in ('--mtp', '--draft', '--draft-model')):
        raise ValueError('Unreviewed drafting/user_args override')
    for flag, value in required.items():
        if flag_value(cfg, flag) != value:
            raise ValueError('Production policy requires ' + flag + '=' + value)
    env = cfg.get('env', {})
    for key in ('STRATA_ROUTE_TAIL_SKIP', 'STRATA_ROUTE_PRIOR', 'STRATA_ROUTE_RESIDENT'):
        if env.get(key) != '0':
            raise ValueError('Full top-10 policy requires ' + key + '=0')
    allowed = {'STRATA_ROUTE_TAIL_SKIP', 'STRATA_ROUTE_PRIOR', 'STRATA_ROUTE_RESIDENT',
               'STRATA_LOOKUP_MAX_T', 'STRATA_RAM_KEEP_GIB', 'STRATA_RESIDENT_HEADROOM_GIB'}
    if any(k.startswith('STRATA_') and (k not in allowed or str(v) != ('4' if 'GIB' in k else '0'))
           for k, v in env.items()):
        raise ValueError('Unreviewed STRATA environment override')
    return dict(full_top10_requested=True, drafting='off', prompt_cache=False,
                proof_scope='attested config and argv; runtime arithmetic still requires audit')


def resident_policy(cfg, requested, available):
    """Header-only audit. Reserve full logical KV even if autosplitting keeps some on GPU."""
    sys.path.insert(0, str(TERMINAL / 'tools'))
    from gguf_reader import GGUFFile
    model = GGUFFile(Path(flag_value(cfg, '--native')))
    meta = model.metadata
    if meta.get('general.architecture') != 'qwen4exp' or meta.get('qwen4exp.expert_used_count') != 10:
        raise ValueError('Audited qwen4exp full top-10 metadata required')
    if flag_value(cfg, '--kv') != 'int8':
        raise ValueError('Resident budget audit requires int8 KV')
    layers = len([t for t in model.tensors if t.name.endswith('.attn_k.weight')])
    heads = int(meta['qwen4exp.attention.head_count_kv'])
    dim = int(meta['qwen4exp.attention.key_length'])
    if not layers or dim % 64 or meta['qwen4exp.attention.value_length'] != dim:
        raise ValueError('Unsupported KV geometry')
    # kv_q8.hpp: K+V int8 plus two fp16 scales per group of 64, plus alignment per layer.
    kv = layers * (context_of(cfg) * heads * (2 * dim + 4 * (dim // 64)) + 4096)
    dense = (Path(flag_value(cfg, '--pack')) / 'dense.bin').stat().st_size
    host = dense + 2 * GIB  # conservative dense copy plus unaudited allocator/host-state allowance
    overhead = kv + host + 5 * GIB  # host reserve 4 + startup buffer 1
    ceiling = max(0, available - overhead)
    budget = (ceiling // (GIB // 1024)) * (GIB // 1024) if requested == 'auto' else int(float(requested) * GIB)
    if budget <= 0 or budget > ceiling:
        raise ValueError('Resident budget exceeds MemAvailable minus KV/host-state/reserve/startup allowances')
    return dict(expert_source_mode='resident', expected_arena_gib=None, reserve_gib=4,
                startup_allowance_gib=1, engine_resident_headroom_gib=4,
                logical_kv_bytes=kv, host_state_allowance_bytes=host, dense_file_bytes=dense,
                requested_budget_gib=requested, resolved_budget_bytes=budget,
                budget_mem_available_bytes=available, minimum_available_gib=(budget + overhead) / GIB,
                runtime_resident_source_bytes=None, full_coverage_promised=False,
                audit='qwen4exp metadata; kv_q8.hpp group=64; host allowance=dense.bin+2GiB')


def source_resolution(output):
    """Bounded log read; decimal GiB is explicitly approximate, never exact byte evidence."""
    path = output / 'engine.log'
    text = ''
    if path.is_file():
        with path.open('rb') as handle:
            text = handle.read(2 * 1024**2).decode('utf-8', errors='replace')
    matches = re.findall(r'cache complement ready: resident ([0-9.]+) GiB, pinned ([0-9.]+) GiB', text)
    if not matches:
        return dict(runtime_resident_source_bytes=None, runtime_residency_verified=False)
    resident, pinned = matches[-1]
    return dict(runtime_resident_source_bytes=None, runtime_residency_verified=True,
                resident_source_bytes_approx=int(float(resident) * GIB),
                pinned_source_bytes_approx=int(float(pinned) * GIB),
                rounding_uncertainty_bytes=math.ceil(0.005 * GIB), evidence='engine.log complement ready')


def guarded_config(original, engine, output, port, expert_source_mode='arena'):
    cfg = copy.deepcopy(original)
    if any(key in cfg for key in ('before_load', 'mcp_servers', 'replicas', 'split_serve', 'vision')):
        raise ValueError('Auxiliary services/hooks require explicit review; not launched')
    if expert_source_mode not in ('arena', 'mmap', 'resident'):
        raise ValueError('Unknown expert source mode')
    if expert_source_mode == 'arena':
        if any(flag in cfg['args'] for flag in ('--mmap-experts', '--resident-experts',
                '--resident-cpu-experts', '--resident-budget-gib', '--shared-expert-arena')):
            raise ValueError('Resident arena is required, not mmap/resident-subset mode')
    elif expert_source_mode == 'resident':
        if cfg.get('user_args') or any(flag in cfg['args'] for flag in
                ('--mmap-experts', '--resident-experts', '--resident-cpu-experts',
                 '--resident-budget-gib', '--shared-expert-arena')):
            raise ValueError('Resident opt-in requires a plain config; budget is supplied by the runner')
        cfg.setdefault('env', {})['STRATA_RESIDENT_HEADROOM_GIB'] = '4'
    else:
        if cfg['args'].count('--mmap-experts') != 1:
            raise ValueError('mmap opt-in requires exactly one --mmap-experts in config args')
        conflicting = ('--resident-experts', '--resident-cpu-experts', '--resident-budget-gib',
                       '--shared-expert-arena')
        if any(flag in cfg['args'] for flag in conflicting) or cfg.get('user_args'):
            raise ValueError('mmap requires plain file-backed experts without resident overrides/user_args')
    cfg.update(exe=str(engine), gpu=[0], gpu_roles={'0': 'main'}, gpus_asked=True,
               gpu_order='as_given', layer_split='auto', port=port,
               log=str(output / 'engine.log'), host='127.0.0.1')
    # Keep the host reserve for either source; mmap does not promise a resident arena.
    if '--ram-keep-gib' not in cfg['args']:
        cfg['args'] += ['--ram-keep-gib', '4']
    elif float(cfg['args'][cfg['args'].index('--ram-keep-gib') + 1]) < 4:
        raise ValueError('Host reserve must be at least 4 GiB')
    return cfg


def context_of(cfg):
    args = cfg['args']
    if '--max-context' not in args:
        return 262144
    if args.count('--max-context') != 1:
        raise ValueError('Exactly one --max-context is required')
    try:
        context = int(args[args.index('--max-context') + 1])
    except (IndexError, ValueError) as exc:
        raise ValueError('Invalid --max-context') from exc
    if context <= 0:
        raise ValueError('Positive --max-context required')
    return context


def headroom_policy(expert_source_mode):
    arena = 46.84 if expert_source_mode == 'arena' else None
    return dict(expert_source_mode=expert_source_mode, expected_arena_gib=arena,
                reserve_gib=4, startup_allowance_gib=1,
                minimum_available_gib=(arena or 0) + 4 + 1)


def verify_manifest(manifest, cfg, enable_thinking):
    canonical = dict(manifest)
    claimed = canonical.pop('workload_sha256')
    if digest(json.dumps(canonical, ensure_ascii=False, sort_keys=True).encode('utf-8')) != claimed:
        raise ValueError('Workload manifest hash mismatch')
    if manifest['context'] != context_of(cfg):
        raise ValueError('Workload context must match configured --max-context')
    for request in manifest['requests']:
        payload = json.loads(request['request_utf8'])
        thinking = payload.get('chat_template_kwargs', {}).get('enable_thinking', True)
        if thinking is not enable_thinking:
            raise ValueError('Workload thinking mode must match --no-thinking selection')
        raw = request['request_utf8'].encode('utf-8')
        if digest(raw) != request['request_sha256'] or payload.get('model') != cfg['model_name']:
            raise ValueError('Request hash/model mismatch')
    hashes = [r['request_sha256'] for r in manifest['requests']]
    if len(set(hashes)) != len(hashes):
        raise ValueError('Fresh matrix must not repeat payloads')


def prepare(cfg, source_files, workload_id, max_output, enable_thinking=True,
            sizes=(128, 1024, 4096), repeat=1):
    """Same standard workload generator, but installed server tokenizer/template (CPU only)."""
    sys.path.insert(0, str(TERMINAL))
    sys.path.insert(0, str(TERMINAL / 'tools'))
    from serve.frontend import ChatTemplate
    import strata_tokenizer as st
    directory = Path(cfg['tokenizer'])
    vocab = json.loads((directory / 'vocab.json').read_text())
    tokens = [None] * len(vocab)
    for token, index in vocab.items():
        tokens[index] = token
    tcfg = json.loads((directory / 'tokenizer.json').read_text())
    tok = st.Tokenizer(tokens, (directory / 'merges.txt').read_text().split('\n'),
                       json.loads((directory / 'token_type.json').read_text()),
                       tcfg.get('pre') or 'qwen35', tcfg.get('special_ids') or None)
    template = ChatTemplate(directory / 'chat_template.jinja')

    class Sizer:
        def count(self, messages):
            return len(tok.encode(template.render(messages, enable_thinking=enable_thinking), parse_special=True))

    source, files = bench.load_source_files(source_files) if source_files else (None, [])
    sampling = {'temperature': 1.0, 'top_p': 0.95, 'top_k': 20, **cfg.get('sampling', {})}
    rows = []
    matrix = [(target, run) for target in sizes for run in range(repeat)]
    for index, (target, run) in enumerate(matrix):
        label = {1024: '1K', 4096: '4K', 16384: '16K'}.get(target, str(target))
        nonce = f'{workload_id}-{index}-{secrets.token_hex(16)}'
        messages, count = bench.sized_source(Sizer(), target, nonce, source)
        if count + max_output > context_of(cfg):
            raise ValueError('Prompt plus output exceeds context capacity')
        payload = dict(model=cfg['model_name'], messages=messages, max_tokens=max_output,
                       stream=True, stream_options={'include_usage': True},
                       chat_template_kwargs={'enable_thinking': enable_thinking}, **sampling)
        raw = json.dumps(payload, ensure_ascii=False).encode('utf-8')
        rows.append(dict(size=label, repeat=run + 1, request_nonce=nonce,
                         target_prompt_tokens=target, sizing_prompt_tokens=count,
                         request_utf8=raw.decode('utf-8'), request_sha256=digest(raw)))
    identities = {p.name: digest(p.read_bytes()) for p in sorted(directory.iterdir()) if p.is_file()}
    manifest = dict(schema='production-http-v1', context=context_of(cfg), max_output=max_output,
                    workload_id=workload_id, source_files=files, tokenizer_files=identities,
                    sampler=sampling, user_agent='qwen4exp-production-http/1', requests=rows)
    canonical = json.dumps(manifest, ensure_ascii=False, sort_keys=True).encode('utf-8')
    return dict(**manifest, workload_sha256=digest(canonical))


def acceptance(rows, expected=3):
    """Conservative evidence gate, not an HTTP-success count or token-parity claim."""
    pending = []
    if len(rows) != expected:
        pending.append('incomplete fresh matrix')
    for row in rows:
        r = row['response']
        name = row['size']
        rates = r.get('production_rates', {})
        tokens = r.get('tokens', {})
        if not r.get('ok') or not r.get('done') or not r.get('usage_available'):
            pending.append(name + ': incomplete HTTP/SSE/usage')
        if (tokens.get('completion_tokens') or 0) < 128:
            pending.append(name + ': natural response too short for sustained decode acceptance')
        if tokens.get('reused_prompt_tokens') is None:
            pending.append(name + ': cache reuse unverified')
        elif tokens['reused_prompt_tokens'] != 0:
            pending.append(name + ': fresh prompt has cache reuse; classify separately')
        if tokens.get('prompt_tokens') != row.get('sizing_prompt_tokens'):
            pending.append(name + ': template/tokenizer agreement unverified')
        prefill = rates.get('uncached_prompt_tokens_per_prefill_second')
        decode = rates.get('emitted_tokens_per_active_decode_second')
        if prefill is None or prefill < 2500:
            pending.append(name + ': prefill target not established')
        if decode is None or decode < 75:
            pending.append(name + ': emitted decode target not established')
    return dict(status='pending' if pending else 'rate_targets_observed_reference_only',
                reasons=pending, matched_candidate_pipeline_verified=False,
                production_comparison_accepted=False)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', required=True)
    p.add_argument('--config', default=str(INSTALL / 'install/strata-iq3_s.json'))
    p.add_argument('--engine', default=str(ENGINE))
    p.add_argument('--expert-source-mode', choices=('arena', 'mmap', 'resident'), default='arena',
                   help='mmap requires explicit --mmap-experts in config; changes placement, not an arithmetic-match claim')
    p.add_argument('--resident-budget-gib', help='Explicit resident opt-in: auto or positive GiB ceiling')
    p.add_argument('--sizes', default='128,1024,4096', help='Comma-separated fresh prompt token targets')
    p.add_argument('--repeat', type=int, default=1)
    p.add_argument('--no-thinking', action='store_true', help='Disable thinking in sizing and HTTP payloads')
    p.add_argument('--deadline', type=float, default=170)
    p.add_argument('--startup-timeout', type=float, default=75)
    p.add_argument('--max-output', type=int, default=256)
    p.add_argument('--max-requests', type=int, default=None)
    p.add_argument('--source-file', action='append', default=[])
    p.add_argument('--workload-id', default='production-coding-http-v1')
    p.add_argument('--manifest', help='Reuse exact frozen payload bytes; model ID must match')
    args = p.parse_args(argv)
    if not math.isfinite(args.deadline) or not 30 <= args.deadline <= 600:
        p.error('--deadline must be 30..600 seconds (plus at most 4 seconds owned teardown)')
    try:
        sizes = tuple(int(x) for x in args.sizes.split(','))
        if not sizes or len(set(sizes)) != len(sizes) or min(sizes) < 128 or max(sizes) > 262016:
            raise ValueError()
    except ValueError:
        p.error('--sizes must contain unique integers in 128..262016')
    if not 1 <= args.repeat <= 4 or len(sizes) * args.repeat > 16:
        p.error('Fresh matrix must have 1..4 repeats and at most 16 requests')
    if (args.expert_source_mode == 'resident') != (args.resident_budget_gib is not None):
        p.error('--resident-budget-gib is required only with --expert-source-mode resident')
    if args.resident_budget_gib is not None and args.resident_budget_gib != 'auto':
        try:
            budget = float(args.resident_budget_gib)
            if not math.isfinite(budget) or budget <= 0:
                raise ValueError()
        except ValueError:
            p.error('--resident-budget-gib must be auto or finite positive GiB')
    if not math.isfinite(args.startup_timeout) or args.startup_timeout <= 0:
        p.error('Positive finite --startup-timeout required')
    if args.max_output not in (128, 256) or (args.max_requests is not None and not 1 <= args.max_requests <= 16):
        p.error('128 or 256 natural output budget and 1..16 requests required')
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    server = None
    owner_write = None
    rows = []
    summary = dict(status='pending', production_comparison_accepted=False)
    started = time.monotonic()

    def expired(signum, frame):
        raise TimeoutError('Finite production run deadline exceeded')

    previous = signal.signal(signal.SIGALRM, expired)
    signal.setitimer(signal.ITIMER_REAL, args.deadline)
    try:
        original_raw = Path(args.config).read_bytes()
        original = json.loads(original_raw)
        cfg = guarded_config(original, Path(args.engine).resolve(), output, 0, args.expert_source_mode)
        context = context_of(cfg)
        policy = headroom_policy(args.expert_source_mode)
        summary.update(expert_source_mode=args.expert_source_mode, context=context,
                       enable_thinking=not args.no_thinking)
        gpu_info = subprocess.check_output(['nvidia-smi', '--query-gpu=index,uuid,name', '--format=csv,noheader'],
                                           text=True, timeout=5)
        if not any(line.startswith('0, ' + GPU + ',') and '5080' in line for line in gpu_info.splitlines()):
            raise ValueError('Physical GPU 0 is not the contracted RTX 5080 UUID')
        processes = subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid,gpu_uuid,process_name',
                                             '--format=csv,noheader'], text=True, timeout=5)
        competitors = [line for line in processes.splitlines() if GPU in line and 'zed' not in line.lower()]
        if competitors:
            raise ValueError('Target GPU busy; no existing job will be stopped: ' + repr(competitors))
        before = memory()
        if args.expert_source_mode == 'resident':
            policy = resident_policy(cfg, args.resident_budget_gib, before['MemAvailable'])
            cfg['args'] += ['--resident-budget-gib', str(policy['resolved_budget_bytes'] / GIB)]
        cfg['args_written'] = list(cfg['args'])
        summary['memory_policy'] = policy
        bench.save_json(output / 'preflight.json', dict(memory=before, gpu=gpu_info, processes=processes,
                        **policy, installed_config_sha256=digest(original_raw)))
        bench.save_json(output / 'installed_config_snapshot.json', original)
        bench.save_json(output / 'engine_identity.json', dict(
            path=str(Path(args.engine).resolve()), sha256=digest(Path(args.engine).read_bytes()),
            server_sha256=digest((TERMINAL / 'serve/server.py').read_bytes())))
        with socket.socket() as sock:
            sock.bind(('127.0.0.1', 0))
            port = sock.getsockname()[1]
        cfg['port'] = port
        manifest = json.loads(Path(args.manifest).read_text()) if args.manifest else prepare(
            cfg, args.source_file, args.workload_id, args.max_output, enable_thinking=not args.no_thinking,
                        sizes=sizes, repeat=args.repeat)
        verify_manifest(manifest, cfg, not args.no_thinking)
        bench.save_json(output / 'workload.json', manifest)
        current_memory = memory()
        if args.expert_source_mode == 'resident' and args.resident_budget_gib == 'auto':
            overhead = round(policy['minimum_available_gib'] * GIB) - policy['resolved_budget_bytes']
            ceiling = max(0, current_memory['MemAvailable'] - overhead)
            budget = min(policy['resolved_budget_bytes'], (ceiling // (GIB // 1024)) * (GIB // 1024))
            if budget <= 0:
                raise ValueError('No resident budget remains at launch after host/KV allowances')
            policy.update(resolved_budget_bytes=budget,
                          launch_mem_available_bytes=current_memory['MemAvailable'],
                          minimum_available_gib=(budget + overhead) / GIB)
            cfg['args'][cfg['args'].index('--resident-budget-gib') + 1] = str(budget / GIB)
            cfg['args_written'] = list(cfg['args'])
        # Freeze once, after AUTO resolution: save_json deliberately refuses overwrites.
        bench.save_json(output / 'runconfig.json', cfg)
        bench.save_json(output / 'launch_headroom.json', dict(current_memory, memory_policy=policy))
        if current_memory['MemAvailable'] < policy['minimum_available_gib'] * GIB:
            raise ValueError('Insufficient MemAvailable for ' + args.expert_source_mode +
                             ' + KV/host-state allowances where applicable + 4-GiB reserve + 1-GiB startup allowance')
        proof_policy = production_policy(cfg)
        summary['policy'] = proof_policy
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=GPU, CUDA_DEVICE_ORDER='PCI_BUS_ID',
                   PYTHONPATH=str(TERMINAL), PYTHONUNBUFFERED='1', STRATA_RAM_KEEP_GIB='4')
        # Remove inherited experiment knobs; preserve ordinary loader paths.
        removed = {}
        for key in list(env):
            if key.startswith('STRATA_') and key != 'STRATA_RAM_KEEP_GIB':
                value = env.pop(key)
                removed[key] = '<redacted>' if key == 'STRATA_OWNER_ATTEST_KEY' else value
        command = [str(TERMINAL / 'python/bin/python3'), '-m', 'serve.server', '--engine', 'strata',
                   '--config', str(output / 'runconfig.json'), '--host', '127.0.0.1', '--port', str(port),
                   '--ready-file', str(output / 'instance.json'), '--shutdown-timeout', '2', '--offline']
        bench.save_json(output / 'launch.json', dict(command=command, cwd=str(TERMINAL),
                        env_overrides={k: env[k] for k in ('CUDA_VISIBLE_DEVICES', 'CUDA_DEVICE_ORDER',
                            'PYTHONPATH', 'STRATA_RAM_KEEP_GIB')}, removed_experiment_environment=removed))
        attestation_key = secrets.token_bytes(32)
        env['STRATA_OWNER_ATTEST_KEY'] = attestation_key.hex()
        owner_read, owner_write = os.pipe()
        command += ['--owner-fd', str(owner_read)]
        try:
            expected_attestation = launch_attestation(
                attestation_key, (output / 'runconfig.json').read_bytes(), command[3:])
            with (output / 'server.log').open('x') as log:
                server = subprocess.Popen(command, cwd=TERMINAL, env=env, stdout=log,
                    stderr=subprocess.STDOUT, start_new_session=True, pass_fds=(owner_read,))
        finally:
            os.close(owner_read)
        bench.save_json(output / 'owned.json', dict(pid=server.pid, pgid=server.pid))
        http = bench.HTTP(f'http://127.0.0.1:{port}', timeout=2)
        ready_deadline = min(started + args.deadline - 10, time.monotonic() + args.startup_timeout)
        while time.monotonic() < ready_deadline:
            if server.poll() is not None:
                raise RuntimeError(f'Owned server exited {server.returncode}; see server.log/engine.log')
            health = http.probe('/health')
            if (health['status'] == 200 and (health['json'] or {}).get('loaded') and
                    (output / 'instance.json').is_file()):
                instance_id = verify_owned_ready(http, output / 'instance.json', server.pid, port,
                                                 cfg['model_name'], expected_attestation)
                break
            if memory()['MemAvailable'] < 4 * GIB:
                raise MemoryError('Host reserve fell below 4 GiB during startup')
            time.sleep(0.5)
        else:
            raise TimeoutError('Production readiness deadline exceeded')
        snapshot = http.snapshot()
        bench.save_json(output / 'ready.json', dict(snapshot=snapshot, memory=memory(),
                        instance_id=instance_id, launch_attestation_verified=True,
                        startup_seconds=time.monotonic() - started))
        bench.verify_context(snapshot, cfg['model_name'], context)
        resolved_source = source_resolution(output)
        summary['resolved_source'] = resolved_source
        bench.save_json(output / 'resolved_policy.json', dict(
            configured_args=cfg['args'], configured_env=cfg.get('env', {}),
            launch_attestation_verified=True, memory_policy=policy, snapshot=snapshot,
            source_resolution=resolved_source,
            runtime_note='Budget is a ceiling, not resident bytes; inspect raw telemetry and engine.log'))
        for index, request in enumerate(manifest['requests'][:args.max_requests]):
            if memory()['MemAvailable'] < 4 * GIB:
                raise MemoryError('Host reserve below 4 GiB; refusing next request')
            raw = request['request_utf8'].encode('utf-8')
            payload = json.loads(raw)
            if digest(raw) != request['request_sha256'] or payload['model'] != cfg['model_name']:
                raise ValueError('Request hash/model mismatch; no silent model rewrite')
            if not payload.get('stream') or payload.get('max_tokens', 0) < 128:
                raise ValueError('Production streaming/natural budget contract violated')
            forbidden = ('ignore_eos', 'min_tokens', 'logit_bias', 'allowed_token_ids')
            if any(k in payload for k in forbidden):
                raise ValueError('Forced continuation/masking is not a production workload')
            http.timeout = min(120, started + args.deadline - time.monotonic() - 8)
            if http.timeout < 3:
                raise TimeoutError('No deadline remaining for next production request')
            metadata = dict(context=context, expert_source_mode=args.expert_source_mode,
                            enable_thinking=not args.no_thinking, workload='fresh_first_submission', **request)
            metadata.pop('request_utf8')
            response = bench.benchmark_request(http, payload, output / f'{index:04d}-{request["size"]}',
                metadata, resource_pid=server.pid, resource_gpu_uuid=GPU, raw_body=raw)
            row = dict(size=request['size'], sizing_prompt_tokens=request['sizing_prompt_tokens'], response=response)
            rows.append(row)
            bench.journal(output / 'results.jsonl', row)
            print(json.dumps(dict(size=request['size'], ok=response['ok'], tokens=response['tokens'],
                                  ttft=response['ttft_seconds'], rates=response['production_rates'])), flush=True)
            if not response['ok']:
                break
        summary.update(acceptance(rows, expected=len(manifest['requests'])))
        summary['policy_proof'] = dict(proof_policy, launch_attestation_verified=True,
                                     config_sha256=digest((output / 'runconfig.json').read_bytes()),
                                     runtime_top10_verified=False)
        summary['reasons'].append('Runtime full top-10 arithmetic requires source/telemetry audit')
        summary['status'] = 'pending'
        summary['workload_sha256'] = manifest['workload_sha256']
        summary['pipeline_evidence'] = 'Raw ready/before/after metrics plus engine.log; manual matching required'
    except Exception as exc:
        summary.update(status='pending', error=f'{type(exc).__name__}: {exc}')
        print(summary['error'], file=sys.stderr, flush=True)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)
        if owner_write is not None:
            os.close(owner_write)
        # The group is unique to this Popen. Signal it even when the parent exited first.
        if server is not None:
            try:
                os.killpg(server.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                server.wait(timeout=2)
            except subprocess.TimeoutExpired:
                pass
            try:
                os.killpg(server.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            try:
                server.wait(timeout=2)
            except subprocess.TimeoutExpired:
                summary['error'] = 'Owned process did not reap within bounded teardown'
        summary.update(requests_completed=len(rows), elapsed_seconds=time.monotonic() - started,
                       final_memory=memory(), server_returncode=server.returncode if server else None)
        bench.save_json(output / 'summary.json', summary)
    return 1 if summary.get('error') or any(not r['response']['ok'] for r in rows) else 0


if __name__ == '__main__':
    sys.exit(main())
