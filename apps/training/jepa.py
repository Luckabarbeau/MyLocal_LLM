"""Opt-in paired phase for the native train_model.py entry point."""
from contextlib import nullcontext
from dataclasses import asdict, replace
import hashlib
import json
import os
from pathlib import Path
import shutil
import time

from . import jepa_output
from mini_llm.backend import BACKEND_NAME, validate_bfloat16_backend, xp
from mini_llm.runtime_defaults import apply_jepa_defaults, apply_runtime_defaults
from mini_llm.checkpoint.jepa import normalized_paired_config, restore_paired, save_paired
from mini_llm.config import ModelConfig
from mini_llm.data.jepa import PairStream
from mini_llm.jepa import JepaConfig, evaluate, pair_batch, train_step
from mini_llm.model.decoder_lm import DecoderLanguageModel
from mini_llm.model.semantic_head import SemanticHead
from mini_llm.model_loading import read_native_config
from mini_llm.optim.adamw import AdamW
from mini_llm.optim.schedule import WarmupCosineSchedule
from mini_llm.tokenizer import FastBPETokenizer


_OPTIONS = set('''jepa_config model backend precision objective optimizer optimizer_offload
    context_length grad_accum_steps activation_checkpoint lm_head_chunk tokenizer_path seed
    runtime_profile jepa_pack_width jepa_resident_rows compact_grouped_ffn_padding
    heterogeneous_peer_config acknowledge_heterogeneous_fork jepa_log_format jepa_cost_ratio jepa_alignment log_interval log_file
    jepa_random_validation_fork
    model_d_split_replay_mib model_d_resident_ffn_mib
    total_steps warmup_steps peak_lr min_lr_ratio grad_clip weight_decay adam_beta1 adam_beta2
    adam_eps unembedding_lr_ratio resume_from checkpoint_dir max_run_steps save_interval val_interval'''.split())


def _runtime(args, explicit, options, architecture, cfg, previous, peer_policy=None):
    saved = previous.get('runtime') if previous else None
    if saved:
        profile, width, resident = (saved[k] for k in ('profile', 'pack_width', 'resident_rows'))
        if explicit.get('runtime_profile') not in (None, 'auto', profile):
            raise ValueError('paired resume runtime profile changed')
        # Bootstrap has already restored these before backend import. Also
        # support in-process callers that do not run CLI bootstrap again.
        os.environ.update(saved['environment'])
    elif previous:
        # Legacy paired runs had no automatic runtime defaults or packing.
        profile, width, resident = 'reference', 0, 0
    for key in explicit.keys() & options.keys():
        value = explicit[key]
        if key == 'optimizer_offload' and value in ('false', 'off', '0'):
            value = 'none'
        if isinstance(value, int) and value < 0:
            raise ValueError(f'negative paired runtime budget: {key}')
        os.environ[options[key]] = str(int(value) if isinstance(value, bool) else value)
    if not previous:
        device, free = None, 0
        if BACKEND_NAME == 'cupy' and not xp.cuda.runtime.is_hip:
            cuda = xp.cuda.runtime
            device = cuda.getDeviceProperties(cuda.getDevice())['name']
            if isinstance(device, bytes):
                device = device.decode()
            free = cuda.memGetInfo()[0] // 2**20
        requested = explicit.get('runtime_profile') or os.environ.get('MINI_LLM_RUNTIME_PROFILE', 'auto')
        if peer_policy and requested in ('auto', peer_policy['profile']):
            requested = peer_policy['profile']
            os.environ.setdefault(options['optimizer_offload'], peer_policy['optimizer_offload'])
            os.environ.setdefault(options['lm_head_chunk'], str(peer_policy['lm_head_chunk']))
            os.environ.setdefault('MINI_LLM_ORDERED_PARAMETER_REDUCTIONS', '1')
            width = peer_policy['pack_width']
            resident = 0
            if (os.environ[options['optimizer_offload']] == 'full'
                    and options['activation_checkpoint'] not in os.environ and peer_policy['resident_rows']):
                resident = peer_policy['resident_rows']
                os.environ[options['activation_checkpoint']] = 'none'
                os.environ.setdefault('MINI_LLM_SHORT_BATCH_TOKENS', str(resident))
            profile = apply_runtime_defaults(requested, backend_name=BACKEND_NAME, config=architecture,
                                             training=True, precision=args.precision).resolved
        else:
            profile, width, resident = apply_jepa_defaults(
                requested, backend_name=BACKEND_NAME, config=architecture,
                precision=args.precision, pairs=cfg.pairs_per_batch, device=device, free_mib=free,
                accumulation=args.grad_accum_steps)
        args.activation_checkpoint = os.environ.get(options['activation_checkpoint'])
        args.lm_head_chunk = int(os.environ.get(options['lm_head_chunk'], '1024'))
    width = explicit.get('jepa_pack_width', width)
    resident = explicit.get('jepa_resident_rows', resident)
    if width < 0 or resident < 0 or width % architecture.dual_resolution.sparse_retrieval_stride:
        raise ValueError('require nonnegative JEPA budgets and stride-aligned pack width')
    if previous and not saved and (width or resident or explicit.get('runtime_profile') not in (None, 'reference')):
        raise ValueError('legacy paired resume requires unpacked reference execution')
    env = {k: v for k, v in os.environ.items() if k.startswith('MINI_LLM_')}
    env['MINI_LLM_BACKEND'] = BACKEND_NAME
    checkpoint = (saved['checkpoint'] if saved and 'jepa_resident_rows' not in explicit else
                  args.activation_checkpoint == 'block' or 'jepa_resident_rows' in explicit or resident > 0)
    runtime = dict(profile=profile, pack_width=width, resident_rows=resident, checkpoint=checkpoint, environment=env)
    if saved and saved != runtime:
        raise ValueError('paired resume runtime settings changed; restore the saved configuration')
    return runtime


def _resume_schedule(info, contract, explicit, start, schedule):
    saved = info['contract']
    old_end = saved['total_steps']
    end = contract['total_steps']
    if saved != dict(contract, total_steps=old_end):
        raise ValueError('paired resume settings changed; restore the saved training configuration')
    cooldown = info.get('cooldown')
    if (cooldown and explicit.get('jepa_random_validation_fork') and
            explicit.get('total_steps') == end == cooldown['original_total_steps']):
        info['previous_cooldown'] = dict(info.pop('cooldown'), stopped_at=start, total_steps=old_end)
        print(f'JEPA restored original schedule: step {start+1} lr={schedule(start):.10g}', flush=True)
        return schedule
    if end != old_end:
        if (explicit.get('total_steps') != end or cooldown is not None or
                not (0 < start < end < old_end and start >= schedule.warmup_steps)):
            raise ValueError('paired resume settings changed; only one explicit post-warmup shortening is supported')
        original = WarmupCosineSchedule(schedule.peak_lr, schedule.warmup_steps, old_end, contract['min_lr_ratio'])
        cooldown = dict(start_step=start, start_lr=original(start - 1), original_total_steps=old_end)
        info['cooldown'] = cooldown
    if cooldown is None:
        return schedule
    anchor = cooldown['start_step']
    if not schedule.warmup_steps <= anchor <= start or not 0 < anchor < end < cooldown['original_total_steps']:
        raise ValueError('invalid paired cooldown checkpoint')
    # Index zero is the last completed update. Keep the original absolute LR floor.
    initial = cooldown['start_lr']
    decay = WarmupCosineSchedule(initial, 0, end - anchor + 1, schedule.min_lr / initial)
    print(f'JEPA cosine cooldown: step {anchor} lr={initial:.10g} -> step {end} lr={schedule.min_lr:.10g}', flush=True)
    return lambda index: decay(index + 1 - anchor)


def run(args, explicit, settings, source, state, adam, runtime_options):
    if extra := set(explicit) - _OPTIONS:
        raise ValueError(f'unsupported paired-phase arguments: {sorted(extra)}')
    if (BACKEND_NAME not in ('numpy', 'cupy') or args.optimizer not in (None, 'adamw') or
            args.objective not in (None, 'ar') or args.precision not in ('float32', 'bf16-mixed')):
        raise ValueError('JEPA requires native AR, AdamW and float32 or bf16-mixed')
    if not args.checkpoint_dir or not args.tokenizer_path:
        raise ValueError('provide --checkpoint-dir and --tokenizer-path for paired training')
    if not source and args.model != 'model-d' or explicit.get('model', 'model-d') != 'model-d':
        raise ValueError('JEPA requires --model model-d')
    if args.grad_accum_steps < 1 or args.save_interval < 1 or args.val_interval < 0 or args.grad_clip <= 0:
        raise ValueError('invalid paired training interval, accumulation or clipping')
    if args.max_run_steps is not None and args.max_run_steps < 1:
        raise ValueError('--max-run-steps must be positive')
    if (state.get('data_provenance') or {}).get('streaming') or state.get('kv_adaptation'):
        raise ValueError('paired phase requires a local, non-adaptation checkpoint')
    destination = Path(args.checkpoint_dir).expanduser().resolve()
    continuing = 'jepa' in state
    output_json = args.jepa_log_format == 'json'
    interval = explicit.get('log_interval', 1)
    if interval < 1:
        raise ValueError('--log-interval must be positive')
    peer_settings = None
    if args.heterogeneous_peer_config or args.acknowledge_heterogeneous_fork or state.get('jepa', {}).get('peer'):
        from mini_llm.jepa_peer import paired_peer, peer_config
        peer_settings = peer_config(args.heterogeneous_peer_config, state.get('jepa'), args.acknowledge_heterogeneous_fork)
        if BACKEND_NAME == 'cupy' and args.precision != 'bf16-mixed':
            raise ValueError('paired CUDA workers require bf16-mixed')
    peer_count = peer_settings['jepa_microbatches'] if peer_settings else 0
    same = source is not None and destination == Path(args.resume_from).expanduser().resolve()
    if not (continuing and same) and (destination.exists() or destination.with_name(destination.name + '.previous').exists()):
        raise ValueError('use a new checkpoint directory when entering JEPA or forking a run')
    root = Path(args.jepa_config).resolve().parent / settings.pop('dataset')
    saved_split = state['jepa'].get('validation_split', 'structure') if continuing else None
    fork = explicit.get('jepa_random_validation_fork', False)
    if fork and (same or saved_split != 'structure' or not args.val_interval):
        raise ValueError('random validation fork requires structural JEPA resume, validation and a fresh destination')
    validation_split = settings.pop('validation_split', 'random' if fork else saved_split or 'random')
    if (validation_split not in ('random', 'structure') or fork and validation_split != 'random'
            or continuing and not fork and validation_split != saved_split):
        raise ValueError('JEPA validation_split must be random or structure and cannot change on resume')
    if continuing:
        # Older paired runs implicitly used a multiplier of one. Restore against
        # their original contract even when the next update explicitly retunes it.
        saved_ratio = state['jepa']['config'].get('jepa_cost_ratio', 1.)
        settings['jepa_cost_ratio'] = saved_ratio
    loss = settings.setdefault('loss', {})
    if continuing:
        saved_mode = state['jepa']['config']['loss'].get('alignment', 'cosine')
        if explicit.get('jepa_alignment', saved_mode) != saved_mode:
            raise ValueError('cannot change JEPA alignment on resume; start a new paired phase')
        loss['alignment'] = saved_mode
    elif 'jepa_alignment' in explicit:
        loss['alignment'] = args.jepa_alignment
    if 'jepa_cost_ratio' in explicit:
        settings['jepa_cost_ratio'] = args.jepa_cost_ratio
    cfg = JepaConfig.from_dict(**settings)
    source_cfg = replace(cfg, jepa_cost_ratio=saved_ratio) if continuing else cfg
    architecture = read_native_config(source) if source else ModelConfig.model_d()
    if not architecture.is_model_d or cfg.semantic_head.state_dim != architecture.d_model:
        raise ValueError('semantic state_dim must match the Model D residual width')
    context = args.context_length or architecture.context_length
    if not 0 < context <= architecture.context_length:
        raise ValueError('invalid Model D context length')
    tokenizer_path = Path(args.tokenizer_path).expanduser()
    digest = hashlib.sha256(tokenizer_path.read_bytes()).hexdigest()
    provenance = state.get('data_provenance') or {}
    if provenance.get('tokenizer_sha256') not in (None, digest):
        raise ValueError('source checkpoint tokenizer differs from paired tokenizer')
    if source and (source / 'tokenizer.json').is_file():
        if hashlib.sha256((source / 'tokenizer.json').read_bytes()).hexdigest() != digest:
            raise ValueError('source checkpoint tokenizer.json differs from paired tokenizer')
    tokenizer = FastBPETokenizer.load(str(tokenizer_path))
    eos = tokenizer._tokenizer.token_to_id(tokenizer.eos_token)
    if eos is None or tokenizer._tokenizer.get_vocab_size() != architecture.tokenizer_vocab_size:
        raise ValueError('incompatible tokenizer or missing EOS')
    holdout = cfg.pairs_per_batch if args.val_interval and validation_split == 'random' else 0
    stream_options = dict(seed=args.seed, tokenizer=tokenizer_path, random_holdout=holdout)
    prefix = state.get('jepa', {}).get('holdout_after')
    if fork:
        prefix = state['jepa']['processed_pairs']
        original = PairStream(root, split='train', seed=args.seed, tokenizer=tokenizer_path)
        original.seek_first_pass(prefix)
        if original.state_dict() != state['jepa']['train_cursor']:
            raise ValueError('random validation fork requires the verified original first-pass cursor')
    stream_options['holdout_after'] = prefix
    train = PairStream(root, split='train', **stream_options)
    validation = PairStream(root, split='eval', **stream_options) if args.val_interval else None
    fixed_validation = None
    schedule = WarmupCosineSchedule(args.peak_lr, args.warmup_steps, args.total_steps, args.min_lr_ratio)
    # Generic CLI resolution deliberately excludes runtime-only switches.
    if continuing:
        for key in ('activation_checkpoint', 'lm_head_chunk', 'context_length'):
            if key not in explicit:
                setattr(args, key, state['jepa']['contract'][key])
        context = args.context_length
    runtime = _runtime(args, explicit, runtime_options, architecture, cfg, state.get('jepa'),
                       (peer_settings or {}).get('jepa_runtime'))
    env = runtime['environment']
    compact = env.get('MINI_LLM_COMPACT_GROUPED_FFN_PADDING', '0').lower() in ('1', 'true', 'on', 'yes')
    resident = runtime['resident_rows']
    checkpoint = runtime['checkpoint']
    summary = dict(validation_split=validation_split if validation else 'disabled',
                   profile=runtime['profile'], pack_width=runtime['pack_width'], compact_ffn=compact,
                   checkpoint=checkpoint, resident_rows=resident,
                   optimizer_offload=env.get('MINI_LLM_OPTIMIZER_OFFLOAD', 'none'),
                   split_replay_mib=int(env.get('MINI_LLM_MODEL_D_SPLIT_REPLAY_MIB', 0)),
                   resident_ffn_mib=int(env.get('MINI_LLM_MODEL_D_RESIDENT_FFN_MIB', 0)),
                   lm_head_chunk=args.lm_head_chunk or 1024, owner_microbatches=args.grad_accum_steps,
                   peer_microbatches=peer_count, pairs_per_batch=cfg.pairs_per_batch,
                   iterations=cfg.semantic_head.iterations, update=cfg.semantic_head.update,
                   jepa_cost_ratio=cfg.jepa_cost_ratio, alignment_mode=cfg.loss.alignment)
    regularization = getattr(cfg.loss, 'regularization', None)
    if regularization is not None:
        summary['regularization'] = regularization
    resume_log = continuing and same
    saved_log = state['jepa'].get('log_file') if resume_log else None
    log_path = Path(explicit.get('log_file') or saved_log or destination.parent / 'model_D.csv').expanduser().resolve()
    if saved_log and log_path != Path(saved_log):
        raise ValueError('reuse the paired checkpoint log file on resume')
    summary['log_file'] = str(log_path)
    print(json.dumps(dict(jepa_runtime=summary)) if output_json else
          'JEPA runtime: ' + ' '.join(f'{k}={v}' for k, v in summary.items()), flush=True)
    ratio = 1. if args.unembedding_lr_ratio is None else args.unembedding_lr_ratio
    options = {k: getattr(args, k) for k in (
        'precision', 'seed', 'warmup_steps', 'peak_lr', 'min_lr_ratio', 'total_steps', 'weight_decay',
        'grad_clip', 'grad_accum_steps', 'activation_checkpoint', 'lm_head_chunk', 'val_interval')}
    options.update(model='model-d', context_length=context)
    contract = dict(options, adam=adam, unembedding_lr_ratio=ratio,
                    backend=BACKEND_NAME, config=asdict(cfg))
    if continuing:
        info = state['jepa']
        info['contract']['config'] = normalized_paired_config(info['contract']['config'])
        schedule = _resume_schedule(info, dict(contract, config=asdict(source_cfg)), explicit,
                                    int(state['step']), schedule)
        if cfg.jepa_cost_ratio != saved_ratio:
            print(f'JEPA cost ratio changed at step {state["step"]}: {saved_ratio:g} -> {cfg.jepa_cost_ratio:g}; '
                  'continuing with a modified objective.', flush=True)
        info.update(config=asdict(cfg), contract=contract)
        if fork:
            info['holdout_after'] = prefix
            info['validation_fork'] = dict(source=str(source), step=state['step'],
                                           train_cursor=info['train_cursor'], eval_cursor=info['eval_cursor'])
            train.seek_first_pass(prefix)
        else:
            train.load_state_dict(info['train_cursor'])
            if validation:
                validation.load_state_dict(info['eval_cursor'])
    else:
        info = dict(enabled=True, config=asdict(cfg), contract=contract, steps=0, processed_pairs=0,
                    supervised_tokens_a=0, supervised_tokens_b=0)
    info['validation_split'] = validation_split
    info['runtime'] = runtime
    if peer_settings:
        info['peer'] = peer_settings
    start = int(state.get('step', 0))
    stop = min(args.total_steps, start + (args.max_run_steps or args.total_steps))
    if start >= stop:
        raise ValueError('no updates left in the schedule')
    dtype = 'float32'
    if args.precision == 'bf16-mixed':
        validate_bfloat16_backend()
        dtype = 'bfloat16'
    architecture = replace(architecture, dtype=dtype)
    model = DecoderLanguageModel(architecture, rng_seed=args.seed, dtype=dtype)
    head = SemanticHead(cfg.semantic_head, rng_seed=args.seed + 1, dtype=dtype)
    optim = AdamW(model.optimization_parameters(), weight_decay=args.weight_decay, unembedding_lr_ratio=ratio, **adam)
    head_optim = AdamW(head.parameters(), weight_decay=args.weight_decay, **adam)
    if source:
        state = restore_paired(source, model, optim, head_optim, source_cfg)
    state.update(jepa=info, total_steps=args.total_steps, gradient_accumulation_weighting='supervised_tokens',
                 data_provenance=dict(provenance, tokenizer_sha256=digest),
                 training_options=dict(state.get('training_options') or {}, **options))
    info.pop('log_file', None)
    if log_path != destination.parent / 'model_D.csv':
        info['log_file'] = str(log_path)
    session = paired_peer(peer_settings, model, head, cfg) if peer_settings else nullcontext()
    with jepa_output.history(log_path, destination, start, resume_log) as record, session as peer:
        if not resume_log:
            destination.mkdir(parents=True, exist_ok=False)
            (destination / 'config.json').write_text(json.dumps(asdict(architecture), indent=2))
            shutil.copyfile(tokenizer_path, destination / 'tokenizer.json')
        for step in range(start + 1, stop + 1):
            tick = time.perf_counter()
            size = cfg.pairs_per_batch
            report = validation is not None and step % args.val_interval == 0
            log = step % interval == 0 or step == stop or report
            # One verified draw across both replicas also rejects overlapping wraparound.
            pairs = train.take(size * (args.grad_accum_steps + peer_count))
            batches = []
            for role, count in [('Owner', args.grad_accum_steps), ('Peer', peer_count)]:
                for draw in range(1, count + 1):
                    i = len(batches) * size
                    batches.append(pair_batch(pairs[i:i+size], eos, context, include_eos=not cfg.semantic_head.exclude_eos,
                                              pack_width=runtime['pack_width'], compact_ffn=compact,
                                              stride=architecture.dual_resolution.sparse_retrieval_stride))
                    if log and not output_json:
                        jepa_output.sampling(step, role, draw, count, size)
            sampling_s = time.perf_counter() - tick
            lr = schedule(step - 1)
            metrics = train_step(model, head, optim, head_optim, batches, cfg, lr=lr, grad_clip=args.grad_clip,
                                 chunk=args.lm_head_chunk or 1024, checkpoint=checkpoint,
                                 resident_rows=resident, diagnostics=report, peer=peer)
            if BACKEND_NAME == 'cupy':
                xp.cuda.get_current_stream().synchronize()
            seconds = time.perf_counter() - tick
            tokens_a = sum(b.tokens_a for b in batches)
            tokens_b = sum(b.tokens_b for b in batches)
            tokens = tokens_a + tokens_b
            executed = sum(b.inputs.size for b in batches)
            state.update(step=step, production_schedule_step=step,
                         tokens_processed=state.get('tokens_processed', 0) + executed,
                         executed_tokens_total=state.get('executed_tokens_total', 0) + executed,
                         supervised_tokens_total=state.get('supervised_tokens_total', 0) + tokens)
            info['steps'] += 1
            info['processed_pairs'] += len(pairs)
            info['supervised_tokens_a'] += tokens_a
            info['supervised_tokens_b'] += tokens_b
            cursor = train.state_dict()
            if log:
                if report:
                    ce_norm = metrics['ce_final_norm_grad']
                    metrics['semantic_to_ce_grad'] = metrics['semantic_final_norm_grad'] / ce_norm if ce_norm else None
                if regularization is not None:
                    metrics['regularization'] = regularization
                metrics.update(step=step, lr=lr, alignment_mode=cfg.loss.alignment,
                               alignment_cosine=1. - metrics['alignment'], supervised_tokens=tokens, pairs=len(pairs),
                               supervised_total=state['supervised_tokens_total'], pairs_total=info['processed_pairs'],
                               tokens_a=tokens_a, tokens_b=tokens_b, capacity_tokens=2*context*len(pairs),
                               sampling_s=sampling_s, elapsed_s=seconds, shard=cursor['shard'], offset=cursor['offset'],
                               owner_microbatches=args.grad_accum_steps, peer_microbatches=peer_count,
                               peer_pairs=size*peer_count, peer_tokens=peer.tokens if peer else 0,
                               peer_drain_s=peer.drain_s if peer else 0.,
                               physical_rows=executed, packed_batches=sum(b.packed is not None for b in batches),
                               replay_batches=sum(checkpoint and b.inputs.size > resident for b in batches),
                               ffn_rows=sum(len(b.packed.active_rows) if b.packed and b.packed.active_rows is not None
                                            else b.inputs.size for b in batches),
                               tokens_per_second=tokens/seconds, pairs_per_second=len(pairs)/seconds)
                if not output_json:
                    jepa_output.report_step(metrics, total_steps=args.total_steps, ratio=ratio, source=root.resolve().name)
                if report:
                    if holdout and fixed_validation is None:
                        fixed_validation = validation.take(size)
                    metrics['evaluation'] = evaluate(model, head, fixed_validation or validation.take(size),
                                                     eos, context, chunk=args.lm_head_chunk or 1024)
                    metrics['evaluation']['validation_split'] = validation_split
                record(metrics)
                if report and not output_json:
                    jepa_output.report_eval(step, metrics['evaluation'])
                if output_json:
                    print(json.dumps(metrics, allow_nan=False), flush=True)
            if step % args.save_interval == 0 or step == stop:
                info.update(train_cursor=cursor, eval_cursor=validation.state_dict() if validation else None)
                save_paired(destination, model, optim, head_optim, state)
