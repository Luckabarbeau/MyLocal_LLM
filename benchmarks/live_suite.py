"""0092: in-process, configuration-driven evaluation for autoregressive training.

No model checkpoint is created. Full WikiText-2 windowed and production
TextGenerator evaluations share the live trained model. Any GPU exception is
fatal by default; partial JSON cannot be mistaken for a completed evaluation.
"""
from __future__ import annotations

import contextlib
import dataclasses
import copy
import csv
import gc
import hashlib
import json
import math
import os
import inspect
import random
import uuid
from pathlib import Path
import time

import numpy as np

from mini_llm.backend import xp, asnumpy, synchronize
from benchmarks.natural_long_context import FAMILY as NATURAL_LONG_CONTEXT, PARAMETERS as NATURAL_PARAMETERS


SUPPORTED = {'wikitext', 'corpus', 'lambada', 'generation', 'reference_continuation',
             'python_code', 'cpp_code', 'math', 'logic', 'terminal', 'narrative',
             'long_retrieval', NATURAL_LONG_CONTEXT, 'reasoning_v2_pilot', 'reasoning_v2'}


def _atomic_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.tmp')
    temp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    temp.replace(path)


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _release_benchmark_device_memory():
    """Release benchmark-only caches and idle allocator blocks at safe boundaries."""
    from mini_llm.ops.attention import GQAAttention

    if xp is not np:
        synchronize()
    GQAAttention.clear_caches()
    gc.collect()
    if xp is not np:
        getattr(xp, 'get_default_memory_pool')().free_all_blocks()
        getattr(xp, 'get_default_pinned_memory_pool')().free_all_blocks()


@contextlib.contextmanager
def _plain_4096_model(model):
    """Temporarily bypass historical_read and independent full-history heads.

    Verified only for historical_read and dense models; do not silently alter
    other hierarchical architectures. Training mode is always restored.
    """
    memory = getattr(model, 'historical_memory', None)
    original_config = model.config
    full_history_heads = [
        (block, block.full_history_head)
        for block in getattr(model, 'blocks', ())
        if getattr(block, 'full_history_head', None) is not None
    ]
    if getattr(model, 'hierarchical_memory_enabled', False):
        cfg = original_config.memory_context
        if not (memory is not None and cfg.integration_mode == 'historical_read'):
            raise NotImplementedError('0092 plain live evaluation supports historical_read or no memory')
    try:
        if memory is not None:
            model.historical_memory = None
            for block, _ in full_history_heads:
                block.full_history_head = None
            model.config = dataclasses.replace(
                original_config,
                memory_context=dataclasses.replace(
                    original_config.memory_context, enabled=False
                ),
                full_history_layers=(),
            )
        yield
    finally:
        for block, head in full_history_heads:
            block.full_history_head = head
        model.historical_memory = memory
        model.config = original_config


@contextlib.contextmanager
def _preserve_global_rng():
    """Isolate seeded evaluation: swap CuPy's global RandomState object.

    CuPy RandomState need not offer get_state/set_state. Saving the original
    generator *object* and switching the global pointer to a fresh generator
    means TextGenerator.generate(seed=...) mutates only the temporary state.
    """
    python_state = random.getstate()
    np_state = np.random.get_state()
    original_gpu_state = None
    if xp is not np:
        original_gpu_state = xp.random.get_random_state()
        xp.random.set_random_state(xp.random.RandomState(0))
    try:
        yield
    finally:
        random.setstate(python_state)
        np.random.set_state(np_state)
        if original_gpu_state is not None:
            xp.random.set_random_state(original_gpu_state)


class _BenchmarkGradientMutationError(RuntimeError):
    pass


@contextlib.contextmanager
def _preserve_parameter_gradients(model):
    """Allow packed-view rebinding, but never conceal mutated training gradients.

    Keep references and per-array fingerprints, not a model-sized backup. A
    value mutation cannot be repaired from hashes and must stop the caller.
    """
    def fingerprint(gradient):
        if gradient is None:
            return None
        data = np.ascontiguousarray(asnumpy(gradient))
        return (data.shape, str(data.dtype), hashlib.sha256(data.tobytes()).hexdigest())

    parameters = model.parameters() if callable(getattr(model, 'parameters', None)) else ()
    saved = [(param, param.grad, fingerprint(param.grad)) for param in parameters]
    try:
        yield
    finally:
        changed = []
        try:
            for index, (param, original, before) in enumerate(saved):
                # Check detached originals too: restoring a mutated old buffer
                # would otherwise hide damage behind an unchanged replacement.
                if fingerprint(param.grad) != before or fingerprint(original) != before:
                    changed.append(index)
        finally:
            for param, original, _ in saved:
                param.grad = original
        if changed:
            raise _BenchmarkGradientMutationError(
                f'Benchmark changed training gradient values at parameter indices {changed}; '
                'original references restored, values cannot be recovered from fingerprints')


def run_wikitext(model, tokenizer, *, data, context_length, stride=None,
                 document_mode='continuous', max_tokens=None):
    from benchmarks.evaluate_wikitext import tokenize_eval_streams, suffix_nll
    path = Path(data)
    raw = path.read_text(encoding='utf-8')
    context = int(context_length)
    stride = context if stride is None else int(stride)
    if not 1 <= stride <= context:
        raise ValueError('WikiText stride must be in [1,context]')
    streams, token_count, _ = tokenize_eval_streams(
        raw, tokenizer, document_mode=document_mode, max_tokens=max_tokens,
    )
    nll, scored, windows = 0.0, 0, 0
    with _plain_4096_model(model):
        for stream in streams:
            if len(stream) < 2:
                continue
            for target_start in range(1, len(stream), stride):
                target_end = min(target_start + stride, len(stream))
                begin = max(0, target_end - context - 1)
                arr = np.asarray(stream[begin:target_end], dtype=np.int64)
                inputs = xp.asarray(arr[:-1][None, :]); targets = xp.asarray(arr[1:][None, :])
                logits = model.forward(inputs, return_cache=False)
                current_nll, current_count = suffix_nll(logits, targets, target_start - (begin+1))
                nll += current_nll
                scored += current_count
                windows += 1
                del inputs, targets, logits
    if scored == 0:
        raise ValueError('WikiText benchmark had no scoreable tokens')
    ce = nll / scored
    return {
        'cross_entropy': ce, 'perplexity': math.exp(ce),
        'bits_per_byte': (nll / (len(raw.encode('utf-8')) * math.log(2))
                          if max_tokens is None else None),
        'scored_tokens': scored, 'tokenizer_tokens': token_count,
        'windows': windows, 'context_length': context, 'stride': stride,
        'memory_mode': 'plain', 'document_mode': document_mode,
        'dataset_sha256': _sha256(path),
    }


def run_corpus(model, tokenizer, *, data, data_format, context_length,
               dataset_name='External corpus', text_field='text', stride=None,
               max_documents=None, max_tokens=None, batch_size=1):
    """Score a fixed text/JSONL snapshot with WikiText-identical NLL math."""
    from benchmarks.evaluate_corpus import iter_documents
    from benchmarks.evaluate_wikitext import suffix_nll
    path = Path(data)
    context = int(context_length)
    stride = context if stride is None else int(stride)
    if not path.is_file():
        raise FileNotFoundError(path)
    if data_format not in ('text', 'jsonl'):
        raise ValueError('corpus data_format must be text or jsonl')
    if not 1 <= stride <= context:
        raise ValueError('corpus stride must be in [1,context]')
    if max_documents is not None and int(max_documents) <= 0:
        raise ValueError('max_documents must be positive')
    if max_tokens is not None and int(max_tokens) < 2:
        raise ValueError('max_tokens must be at least 2')
    batch_size = int(batch_size)
    if batch_size <= 0:
        raise ValueError('batch_size must be positive')

    nll = 0.0
    scored = windows = source_documents = tokenized_documents = token_count = raw_bytes = 0
    forward_batches = 0
    pending = []

    def score_pending():
        nonlocal nll, scored, windows, forward_batches
        if not pending:
            return
        lengths = [len(arr) - 1 for arr, _ in pending]
        padded_length = max(lengths)
        batch_inputs = np.zeros((len(pending), padded_length), dtype=np.int64)
        batch_targets = np.zeros_like(batch_inputs)
        for row, ((arr, _), length) in enumerate(zip(pending, lengths)):
            batch_inputs[row, :length] = arr[:-1]
            batch_targets[row, :length] = arr[1:]
        inputs = xp.asarray(batch_inputs)
        targets = xp.asarray(batch_targets)
        logits = model.forward(inputs, return_cache=False)
        for row, ((_, suffix_start), length) in enumerate(zip(pending, lengths)):
            current_nll, current_count = suffix_nll(
                logits[row:row + 1, :length],
                targets[row:row + 1, :length], suffix_start)
            nll += current_nll
            scored += current_count
        windows += len(pending)
        forward_batches += 1
        pending.clear()
        del inputs, targets, logits

    with _plain_4096_model(model):
        for document in iter_documents(path, data_format, text_field):
            if max_documents is not None and source_documents >= int(max_documents):
                break
            if max_tokens is not None and token_count >= int(max_tokens):
                break
            source_documents += 1
            raw_bytes += len(document.encode('utf-8'))
            ids = tokenizer.encode(document)
            if max_tokens is not None:
                ids = ids[:max(0, int(max_tokens) - token_count)]
            if not ids:
                continue
            tokenized_documents += 1
            token_count += len(ids)
            if len(ids) < 2:
                continue
            for target_start in range(1, len(ids), stride):
                target_end = min(target_start + stride, len(ids))
                begin = max(0, target_end - context - 1)
                arr = np.asarray(ids[begin:target_end], dtype=np.int64)
                pending.append((arr, target_start - (begin + 1)))
                if len(pending) == batch_size:
                    score_pending()
        score_pending()
    if scored == 0:
        raise ValueError('corpus benchmark had no scoreable tokens')
    ce = nll / scored
    complete = max_documents is None and max_tokens is None
    return {
        'dataset_name': dataset_name, 'cross_entropy': ce,
        'perplexity': math.exp(ce),
        'bits_per_byte': (nll / (raw_bytes * math.log(2))
                          if complete and raw_bytes else None),
        'scored_tokens': scored, 'tokenizer_tokens': token_count,
        'source_documents': source_documents,
        'tokenized_documents': tokenized_documents,
        'raw_bytes': raw_bytes, 'windows': windows,
        'forward_batches': forward_batches, 'batch_size': batch_size,
        'context_length': context, 'stride': stride,
        'memory_mode': 'plain', 'data_format': data_format,
        'dataset_sha256': _sha256(path),
    }


def run_lambada(model, tokenizer, *, data, context_length=4096,
                text_field='text', max_examples=None):
    """Score exact final-word prediction and target-token NLL in process."""
    from benchmarks.evaluate_lambada import iter_lambada, split_lambada_target
    from benchmarks.evaluate_wikitext import suffix_nll
    path = Path(data)
    context = int(context_length)
    if not path.is_file():
        raise FileNotFoundError(path)
    if context < 2:
        raise ValueError('LAMBADA context_length must be at least 2')
    if max_examples is not None and int(max_examples) <= 0:
        raise ValueError('max_examples must be positive')

    examples = exact = skipped = target_tokens = 0
    total_nll = 0.0
    target_lengths = []
    with _plain_4096_model(model):
        for text in iter_lambada(path, text_field):
            if max_examples is not None and examples >= int(max_examples):
                break
            try:
                context_ids, target_ids, _ = split_lambada_target(tokenizer, text)
            except ValueError:
                skipped += 1
                continue
            if len(target_ids) >= context:
                skipped += 1
                continue
            context_ids = context_ids[-(context - len(target_ids)):]
            if not context_ids:
                skipped += 1
                continue
            sequence = np.asarray(context_ids + target_ids, dtype=np.int64)
            inputs = xp.asarray(sequence[:-1][None, :])
            targets = xp.asarray(sequence[1:][None, :])
            logits = model.forward(inputs, return_cache=False)
            suffix_start = len(context_ids) - 1
            current_nll, current_count = suffix_nll(logits, targets, suffix_start)
            prediction = asnumpy(xp.argmax(
                logits.reshape(-1, int(logits.shape[-1]))[suffix_start:], axis=-1))
            actual = sequence[len(context_ids):]
            exact += int(np.array_equal(np.asarray(prediction), actual))
            examples += 1
            target_tokens += current_count
            total_nll += current_nll
            target_lengths.append(len(target_ids))
            del inputs, targets, logits
    if examples == 0 or target_tokens == 0:
        raise ValueError('LAMBADA benchmark had no scoreable examples')
    ce = total_nll / target_tokens
    return {
        'examples': examples, 'skipped': skipped,
        'exact_accuracy': exact / examples,
        'exact_matches': exact, 'cross_entropy': ce,
        'perplexity': math.exp(ce), 'scored_tokens': target_tokens,
        'mean_target_tokens': sum(target_lengths) / len(target_lengths),
        'context_length': context, 'memory_mode': 'plain',
        'dataset_sha256': _sha256(path),
    }


def _generator(model, tokenizer, *, max_context=None):
    external_factory = getattr(model, 'create_benchmark_generator', None)
    if external_factory is not None:
        return external_factory(max_context=max_context)
    from mini_llm.legacy_generation import TextGenerator
    memory_cfg = model.config.memory_context
    if memory_cfg.enabled and memory_cfg.integration_mode in {
        'historical_read', 'terminal_landmark', 'routed_prefix'
    }:
        horizon = int(memory_cfg.memory_length)
    else:
        horizon = int(model.config.context_length)
    return TextGenerator(model, tokenizer, max_context=min(horizon, int(max_context)) if max_context else horizon)


@contextlib.contextmanager
def _strict_graph_decode_for_generation(required, preferred=False):
    """Activate native CUDA graphs only for this benchmark, never globally.

    Running the complete capability suite must not accidentally apply strict
    CUDA-graph constraints to unrelated long-context inference benchmarks.
    The caller's original environment is restored even if generation fails.
    """
    if not required and not preferred:
        yield
        return
    names = ('MINI_LLM_NATIVE_CUDA_GRAPH_DECODE',
             'MINI_LLM_NATIVE_CUDA_GRAPH_DECODE_STRICT')
    original = {name: os.environ.get(name) for name in names}
    try:
        os.environ['MINI_LLM_NATIVE_CUDA_GRAPH_DECODE'] = '1'
        os.environ['MINI_LLM_NATIVE_CUDA_GRAPH_DECODE_STRICT'] = '1' if required else '0'
        from mini_llm.native_cuda_graph_decode import enabled, strict
        if required and not (enabled() and strict()):
            raise RuntimeError('native CUDA graph decode requires MINI_LLM_BACKEND=cupy')
        yield
    finally:
        for name, value in original.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def run_generation(model, tokenizer, *, prompt_suite, prompt_ids=None, seeds=(42,),
                   strategies=('greedy', 'top-k'), max_new_tokens=128, temperature=0.8,
                   top_k=40, top_p=1.0, use_kv_cache=True, max_context=None,
                   require_native_cuda_graph_decode=False,
                   prefer_native_cuda_graph_decode=False, print_generations=False,
                   lookahead=None):
    from benchmarks.evaluate_generation import select_prompts
    from mini_llm_eval.metrics.generation_metrics import repetition_metrics, grouped_summary
    suite_path = Path(prompt_suite)
    suite = json.loads(suite_path.read_text(encoding='utf-8'))
    prompts = select_prompts(suite, ','.join(prompt_ids) if prompt_ids else None, None, None)
    if max_context is not None and int(max_context) <= 0:
        raise ValueError('generation max_context must be positive')
    if (require_native_cuda_graph_decode or prefer_native_cuda_graph_decode) and not use_kv_cache:
        raise ValueError('native CUDA graph decode requires use_kv_cache=true')
    if lookahead is not None and 'lookahead' not in strategies:
        raise ValueError('lookahead parameters require the lookahead strategy')
    if 'lookahead' in strategies:
        if not use_kv_cache or require_native_cuda_graph_decode:
            raise ValueError('lookahead requires KV caching without strict CUDA graphs')
        if not isinstance(lookahead, dict) or set(lookahead) - {
            'lookahead_depth', 'root_candidates', 'branch_width', 'beam_width', 'root_probability_mass',
            'future_weight', 'commit_tokens', 'ngram_size', 'ngram_penalty',
            'model_d_shared_prefix', 'repetition_window', 'repetition_penalty',
        }:
            raise ValueError('expected a lookahead object with supported search parameters')
    records = []
    plain_model = (
        _plain_4096_model(model)
        if getattr(getattr(model, 'config', None), 'full_history_layers', ())
        else contextlib.nullcontext()
    )
    with (_strict_graph_decode_for_generation(
              require_native_cuda_graph_decode, prefer_native_cuda_graph_decode),
          _preserve_global_rng(), plain_model):
        generator = _generator(model, tokenizer, max_context=max_context)
        # Keep the baselines' captured graph alive across prompts. Shared-prefix
        # search uses its own eager state, bound to the same in-process weights.
        search_generator = (_generator(model, tokenizer, max_context=max_context)
                            if 'lookahead' in strategies else None)
        for prompt in prompts:
            for seed in seeds:
                for strategy in strategies:
                    searching = strategy == 'lookahead'
                    active = search_generator if searching else generator
                    text_out, timing = active.generate(
                        prompt=prompt['prompt'], max_new_tokens=int(max_new_tokens),
                        strategy=strategy, temperature=float(temperature),
                        top_k=int(top_k) if strategy == 'top-k' else None,
                        top_p=float(top_p) if strategy == 'top-p' else None,
                        seed=int(seed), use_kv_cache=use_kv_cache,
                        log_speed=True, return_token_ids=True,
                        **({'lookahead': lookahead} if searching else {}),
                    )
                    state = getattr(active, '_state', None)
                    graph_active = getattr(state, '_native_cuda_graph', None) is not None
                    if require_native_cuda_graph_decode and not graph_active:
                        reason = getattr(state, '_native_cuda_graph_failure', None)
                        raise RuntimeError(
                            'native CUDA graph decode was requested but not active'
                            + (f': {reason}' if reason else '')
                        )
                    generated_count = len(timing.get('generated_token_ids') or ())
                    print(
                        f"    Speed prompt={prompt['id']} seed={int(seed)} "
                        f"strategy={strategy} tokens={generated_count} "
                        f"decode={float(timing.get('decode_tokens_per_sec') or 0.0):.2f} tok/s "
                        f"request={float(timing.get('tokens_per_sec') or 0.0):.2f} tok/s "
                        f"prefill={float(timing.get('prefill_time_s') or 0.0):.3f}s "
                        f"native_graph={'yes' if graph_active else 'no'}",
                        flush=True,
                    )
                    if print_generations:
                        print('    Generated:\n' + text_out[:1200] +
                              ('...' if len(text_out) > 1200 else ''), flush=True)
                    raw_ids = timing['generated_token_ids']
                    ended = bool(raw_ids and raw_ids[-1] == timing['eos_token_id'])
                    ids = raw_ids[:-1] if ended else raw_ids
                    records.append({
                        'prompt': prompt, 'seed': int(seed),
                        'decoding': {'strategy': strategy, 'temperature': None if searching else temperature,
                                     'top_k': top_k if strategy == 'top-k' else None,
                                     'top_p': top_p if strategy == 'top-p' else None,
                                     **({'lookahead': lookahead} if searching else {})},
                        'generated_text': text_out, 'generated_token_ids': ids,
                        'stopped_on_eos': ended, 'metrics': repetition_metrics(ids),
                        'timing': {
                            'total_time_s': timing.get('total_time_s'),
                            'prefill_time_s': timing.get('prefill_time_s'),
                            'tokens_per_sec': timing.get('tokens_per_sec'),
                            'decode_tokens_per_sec': timing.get('decode_tokens_per_sec'),
                            'native_cuda_graph_decode': graph_active,
                        },
                    })
    generated_tokens = sum(record['metrics']['generated_tokens'] for record in records)
    total_time = sum(float(record['timing'].get('total_time_s') or 0.0) for record in records)
    prefill_time = sum(float(record['timing'].get('prefill_time_s') or 0.0) for record in records)
    decode_time = max(total_time - prefill_time, 0.0)
    timing_summary = {
        'generations': len(records),
        'generated_tokens': generated_tokens,
        'total_time_s': total_time,
        'prefill_time_s': prefill_time,
        'decode_time_s': decode_time,
        'request_tokens_per_sec': generated_tokens / total_time if total_time > 0 else 0.0,
        'decode_tokens_per_sec': generated_tokens / decode_time if decode_time > 0 else 0.0,
        'native_cuda_graph_generations': sum(
            bool(record['timing'].get('native_cuda_graph_decode')) for record in records
        ),
    }
    # Force recreation at each future checkpoint: cached InferenceModel copies
    # must never accidentally carry earlier step's weights.
    active = None
    del generator, search_generator
    gc.collect()
    return {'summary': grouped_summary(records), 'records': records,
            'timing': timing_summary,
            'prompt_suite_sha256': _sha256(suite_path)}


def run_reference(model, tokenizer, *, references, top_k_predictions=10,
                  cutoffs=(0.25, 0.5, 0.75), generation_tokens=128,
                  seeds=(42,), strategy='top-k', temperature=0.8,
                  top_k=40, use_kv_cache=True, branch_top_k=0, max_context=4096,
                  reference_ids=None, reference_categories=None,
                  require_native_cuda_graph_decode=False,
                  prefer_native_cuda_graph_decode=False):
    from benchmarks.reference_continuation import analyze_reference, load_references
    cases, digest = load_references(references)
    if reference_ids is not None:
        requested = set(reference_ids)
        known = {case['id'] for case in cases}
        if requested - known:
            raise ValueError(f'Unknown reference IDs: {sorted(requested - known)}')
        cases = [case for case in cases if case['id'] in requested]
    if reference_categories is not None:
        categories = set(reference_categories)
        cases = [case for case in cases if case.get('category') in categories]
    if not cases:
        raise ValueError('Reference filters selected no texts')
    if int(generation_tokens) < 0:
        raise ValueError('generation_tokens must be nonnegative')
    if (int(generation_tokens) > 0 and
            (require_native_cuda_graph_decode or prefer_native_cuda_graph_decode) and
            not use_kv_cache):
        raise ValueError('native CUDA graph decode requires use_kv_cache=true')
    results = []
    graph_decode = (
        _strict_graph_decode_for_generation(
            require_native_cuda_graph_decode, prefer_native_cuda_graph_decode)
        if int(generation_tokens) > 0 else contextlib.nullcontext()
    )
    with _preserve_global_rng(), graph_decode:
        with _plain_4096_model(model):
            # Build a fresh plain-context KV inference model, backed by the
            # live training weights. Do not mutate the frozen training memory
            # configuration outside this context manager.
            generator = (_generator(model, tokenizer, max_context=max_context)
                         if int(generation_tokens) > 0 else None)
            for ref in cases:
                result = analyze_reference(
                    model, tokenizer, ref['text'], category=ref.get('category'),
                    top_k=int(top_k_predictions),
                    max_context=int(max_context), cutoffs=cutoffs,
                    max_new_tokens=int(generation_tokens), generator=generator,
                    seeds=seeds, strategy=strategy, temperature=float(temperature),
                    sampling_top_k=int(top_k), use_kv_cache=use_kv_cache,
                    branches=int(branch_top_k),
                )
                results.append({'id': ref['id'], 'category': ref.get('category'), **result})
            del generator
    from mini_llm_eval.metrics.reference_diagnostics import summarize_cases
    gc.collect()
    return {'references_sha256': digest, 'cases': results,
            'diagnostics': summarize_cases(results)}


def _print_generation_speed(name, result):
    timing = result.get('timing', {})
    required = (
        'decode_tokens_per_sec', 'request_tokens_per_sec', 'prefill_time_s',
        'native_cuda_graph_generations', 'generations',
    )
    if not all(key in timing for key in required):
        return
    print(
        f"[0093] Benchmark {name} speed: "
        f"decode={timing['decode_tokens_per_sec']:.2f} tok/s "
        f"request={timing['request_tokens_per_sec']:.2f} tok/s "
        f"prefill={timing['prefill_time_s']:.3f}s "
        f"native_graph={timing['native_cuda_graph_generations']}/"
        f"{timing['generations']}",
        flush=True,
    )


def _reasoning_identity(params, tokenizer):
    from benchmarks.reasoning_v2.bank import digest
    from benchmarks.reasoning_v2.evaluate import run_reasoning_pilot, tokenizer_identity
    try:
        inspect.signature(run_reasoning_pilot).bind(None, tokenizer, **params)
    except TypeError as exc:
        raise ValueError(str(exc)) from exc
    bank = json.loads(Path(params['tasks']).read_text(encoding='utf-8'))
    if bank.get('population_version'):
        from benchmarks.reasoning_v2.population import validate_population
        validate_population(bank)
    elif digest(bank['cases']) != bank['cases_sha256']:
        raise ValueError('Reasoning task hash mismatch')
    tier = params.get('tier', bank.get('tier', 'pilot'))
    cases = bank['cases']
    if 'tier' in params:
        if tier not in ('fast', 'standard', 'full', 'unseen'):
            raise ValueError('Invalid reasoning tier')
        ids = set(bank['tier_ids'][tier])
        cases = [c for c in cases if c['id'] in ids]
    if params.get('task_ids') is not None:
        ids = params['task_ids']
        if not isinstance(ids, list) or len(ids) != len(set(ids)) or not set(ids) <= {c['id'] for c in cases}:
            raise ValueError('Invalid reasoning task_ids')
        cases = [c for c in cases if c['id'] in ids]
    if not cases:
        raise ValueError('Empty reasoning population')
    for key, value in params.items():
        if key in ('max_context', 'max_new_tokens', 'top_k_predictions') or 'budget' in key or key.endswith('_tokens'):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f'{key} must be a positive integer')
    if bank.get('population_version'):
        from benchmarks.reasoning_v2.evaluate import select_modes
        modes = select_modes(tier, params.get('modes'))
        for key in ('fewshot_examples', 'bootstrap_samples'):
            if key in params and (type(params[key]) is not int or params[key] < 1):
                raise ValueError(f'{key} must be a positive integer')
        for key in ('fewshot_cases', 'explanation_cases'):
            value = params.get(key)
            if value is not None and (type(value) is not int or value < 0):
                raise ValueError(f'{key} must be a nonnegative integer or null')
    else:
        modes = ['completion_candidates', 'completion_free', 'explicit_mcq', 'open_free']
    # Source identity includes population/formal verification as well as evaluator settings.
    base = Path(__file__).parent / 'reasoning_v2'
    sources = {p.name: _sha256(p) for p in sorted(base.glob('*.py'))}
    return {'tier': tier, 'population': len(cases), 'modes': modes,
            'tasks_sha256': digest(cases), 'source_tasks_sha256': bank['cases_sha256'],
            'protocol_identity_sha256': digest({'parameters': params, 'sources': sources,
                                               'tokenizer': tokenizer_identity(tokenizer)})}


class LiveBenchmarkScheduler:
    """Schedule each benchmark independently by cumulative supervised tokens."""

    def __init__(self, suite, tokenizer, initial_tokens, *, suite_path):
        self.suite = suite
        self.tokenizer = tokenizer
        self.suite_path = Path(suite_path)
        self.config_hash = _sha256(suite_path)
        self.previous_hash = suite.get('previous_suite_hash')
        if self.previous_hash is not None and (
                not isinstance(self.previous_hash, str) or len(self.previous_hash) != 64 or
                any(c not in '0123456789abcdef' for c in self.previous_hash)):
            raise ValueError('previous_suite_hash must be a SHA-256 hex digest')
        self.output_root = Path(suite.get('output_root', './benchmarks/results/live'))
        self.last_step = None
        self.next_due = {}
        self.pending = {}
        self.required_events = []
        self.session_id = uuid.uuid4().hex
        self.resolved = {}
        if suite.get('version') != 1:
            raise ValueError('Benchmark suite version must be 1')
        if suite.get('on_error', 'raise') not in ('raise', 'continue'):
            raise ValueError('on_error must be raise or continue')
        benchmarks = suite.get('benchmarks', [])
        if not isinstance(benchmarks, list) or not benchmarks:
            raise ValueError('benchmarks must be a nonempty list')
        seen = set()
        for benchmark in benchmarks:
            name = benchmark.get('id')
            kind = benchmark.get('type')
            if not name or name in seen or kind not in SUPPORTED:
                raise ValueError(f'Unsupported or duplicate benchmark: {benchmark}')
            seen.add(name)
            if not benchmark.get('enabled', True):
                continue
            token_interval = benchmark.get('every_supervised_tokens')
            step_interval = benchmark.get('every_optimizer_steps')
            if (token_interval is None) == (step_interval is None):
                raise ValueError(f'{name} needs exactly one scheduling interval')
            amount = int(token_interval if token_interval is not None else step_interval)
            if amount <= 0:
                raise ValueError(f'{name} needs a positive scheduling interval')
            params = benchmark.get('parameters', {})
            if not isinstance(params, dict):
                raise ValueError(f'{name} parameters must be an object')
            allowed = {
                'wikitext': {'data', 'context_length', 'stride', 'document_mode', 'max_tokens'},
                'corpus': {'data', 'data_format', 'context_length', 'dataset_name',
                           'text_field', 'stride', 'max_documents', 'max_tokens',
                           'batch_size'},
                'lambada': {'data', 'context_length', 'text_field', 'max_examples'},
                'generation': {'prompt_suite', 'prompt_ids', 'seeds', 'strategies',
                               'max_new_tokens', 'temperature', 'top_k', 'top_p', 'use_kv_cache',
                               'max_context', 'require_native_cuda_graph_decode',
                               'prefer_native_cuda_graph_decode', 'print_generations', 'lookahead'},
                'reference_continuation': {'references', 'top_k_predictions', 'cutoffs',
                    'generation_tokens', 'seeds', 'strategy', 'temperature', 'top_k',
                    'use_kv_cache', 'branch_top_k', 'max_context',
                    'reference_ids', 'reference_categories',
                    'require_native_cuda_graph_decode', 'prefer_native_cuda_graph_decode'},
                'python_code': {'tasks', 'task_ids', 'run_tests', 'max_new_tokens', 'seeds', 'strategy',
                    'temperature', 'top_k', 'use_kv_cache', 'require_native_cuda_graph_decode',
                    'prefer_native_cuda_graph_decode'},
                'cpp_code': {'tasks', 'task_ids', 'run_tests', 'max_new_tokens', 'seeds', 'strategy',
                    'temperature', 'top_k', 'use_kv_cache', 'require_native_cuda_graph_decode',
                    'prefer_native_cuda_graph_decode'},
                'math': {'tasks', 'task_ids', 'scoring', 'max_context'},
                'logic': {'tasks', 'task_ids', 'scoring', 'max_context'},
                'terminal': {'tasks', 'task_ids', 'scoring', 'max_context', 'max_new_tokens', 'seeds',
                    'strategy', 'temperature', 'top_k', 'use_kv_cache',
                    'require_native_cuda_graph_decode', 'prefer_native_cuda_graph_decode'},
                'narrative': {'tasks', 'task_ids', 'scoring', 'max_context', 'max_new_tokens', 'seeds',
                    'strategy', 'temperature', 'top_k', 'use_kv_cache',
                    'require_native_cuda_graph_decode', 'prefer_native_cuda_graph_decode'},
                'long_retrieval': {'tasks','task_ids','distances','include_counterfactual','max_cases',
                                   'skip_unsupported_distances','repetitions'},
                NATURAL_LONG_CONTEXT: NATURAL_PARAMETERS,
                'reasoning_v2_pilot': {'tasks','task_ids','max_context','max_new_tokens',
                    'top_k_predictions','require_native_cuda_graph_decode','prefer_native_cuda_graph_decode'},
                'reasoning_v2': self._reasoning_parameters(),
            }[kind]
            if set(params) - allowed:
                raise ValueError(f'{name} unknown parameters: {sorted(set(params)-allowed)}')
            if kind in ('reasoning_v2', 'reasoning_v2_pilot'):
                self.resolved[name] = _reasoning_identity(params, tokenizer)
                if kind == 'reasoning_v2' and self.resolved[name]['tier'] == 'pilot':
                    raise ValueError('reasoning_v2 requires a population bank; use reasoning_v2_pilot for pilot tasks')
            if kind == 'wikitext' and not {'data', 'context_length'} <= set(params):
                raise ValueError(f'{name}: wikitext requires data/context_length')
            if kind == 'corpus' and not {'data', 'data_format', 'context_length'} <= set(params):
                raise ValueError(f'{name}: corpus requires data/data_format/context_length')
            if kind == NATURAL_LONG_CONTEXT and not {'manifest', 'tier'} <= set(params):
                raise ValueError(f'{name}: natural long context requires manifest/tier')
            if kind == 'lambada' and 'data' not in params:
                raise ValueError(f'{name}: lambada requires data')
            if kind == 'generation' and 'prompt_suite' not in params:
                raise ValueError(f'{name}: generation requires prompt_suite')
            if kind == 'reference_continuation' and 'references' not in params:
                raise ValueError(f'{name}: reference_continuation requires references')
            if kind in ('python_code', 'cpp_code', 'math', 'logic', 'terminal', 'narrative', 'long_retrieval', 'reasoning_v2_pilot', 'reasoning_v2') and 'tasks' not in params:
                raise ValueError(f'{name}: {kind} requires tasks')
            if token_interval is not None:
                self.next_due[name] = {'unit': 'supervised_tokens',
                    'value': (int(initial_tokens) // amount + 1) * amount}
            else:
                self.next_due[name] = {'unit': 'optimizer_steps', 'value': amount}

        required = suite.get('required', [])
        if not isinstance(required, list) or any(not isinstance(v, str) for v in required) or len(set(required)) != len(required):
            raise ValueError('required must be a unique list of benchmark IDs')
        if set(required) - set(self.next_due):
            raise ValueError(f'Missing or disabled required benchmarks: {sorted(set(required)-set(self.next_due))}')
        self._restore_state()
        self._startup_manifest()

    @staticmethod
    def _reasoning_parameters():
        from benchmarks.reasoning_v2.evaluate import PARAMETERS
        # Artifact placement is owned by the scheduler, never by suite parameters.
        return set(PARAMETERS) - {'output_dir'}

    @property
    def state_path(self):
        return self.output_root / f'scheduler_{self.config_hash}.json'

    def _restore_state(self):
        path, expected = self.state_path, self.config_hash
        if not path.is_file() and self.previous_hash:
            expected = self.previous_hash
            path = self.output_root / f'scheduler_{expected}.json'
        if path.is_file():
            state = json.loads(path.read_text(encoding='utf-8'))
            if expected != self.config_hash and state['pending']:
                raise ValueError('Finish pending benchmarks with the previous suite revision before upgrading')
            if state['suite_hash'] != expected or set(state['next_due']) != set(self.next_due):
                raise ValueError('Scheduler state identity mismatch')
            self.next_due = state['next_due']
            self.pending = state['pending']
            self.required_events = state.get('required_events', [])

    def _save_state(self):
        _atomic_json(self.state_path, {'suite_hash': self.config_hash,
                     'next_due': self.next_due, 'pending': self.pending,
                                          'required_events': self.required_events})

    def _startup_manifest(self):
        rows = []
        for b in self.suite['benchmarks']:
            params = b.get('parameters', {})
            resolved = self.resolved.get(b['id'], {})
            if b['type'] == NATURAL_LONG_CONTEXT and b.get('enabled', True):
                from benchmarks.natural_long_context import get_manifest, digest
                corpus = get_manifest(params['manifest'])
                resolved = {'tasks_sha256': corpus['corpus_hash'],
                            'protocol_identity_sha256': digest({'parameters': params,
                                'source': _sha256(Path(__file__).with_name('natural_long_context.py'))})}
            rows.append({'benchmark_id': b['id'], 'enabled': b.get('enabled', True),
                         'type': b['type'], 'tier': params.get('tier'), 'population': None,
                         'modes': None, 'tasks_sha256': None, 'protocol_identity_sha256': None,
                         **resolved, 'interval': b.get('every_supervised_tokens', b.get('every_optimizer_steps')),
                         'next_due': self.next_due.get(b['id'])})
        self.startup_manifest = {'suite_hash': self.config_hash, 'required': self.suite.get('required', []),
                                 'benchmarks': rows}
        print('[benchmarks] resolved startup manifest: ' + json.dumps(self.startup_manifest, sort_keys=True), flush=True)

    def _model_identity(self, model, step, total, checkpoint_id=None):
        h = hashlib.sha256()
        parameters = list(model.parameters()) if callable(getattr(model, 'parameters', None)) else []
        for param in parameters:
            data = np.ascontiguousarray(asnumpy(param.data))
            h.update(str((data.shape, str(data.dtype))).encode())
            h.update(data.tobytes())
        return {'optimizer_step': step, 'supervised_tokens_total': total,
                'checkpoint_id': checkpoint_id, 'weights_hash_status': 'complete' if parameters else 'unavailable',
                'weights_sha256': h.hexdigest() if parameters else None,
                'unhashed_session': None if parameters or checkpoint_id is not None else self.session_id}

    @classmethod
    def from_file(cls, path, tokenizer, trainer, *, output_root=None):
        path = Path(path)
        suite = json.loads(path.read_text(encoding='utf-8'))
        if output_root is not None:
            # Placement is independent of the suite bytes and scoring protocol.
            suite['output_root'] = str(output_root)
        scheduler = cls(suite, tokenizer, trainer.supervised_tokens_total, suite_path=path)
        for item in suite['benchmarks']:
            name = item['id']
            if not scheduler.state_path.exists() and name in scheduler.next_due and scheduler.next_due[name]['unit'] == 'optimizer_steps':
                amount = int(item['every_optimizer_steps'])
                scheduler.next_due[name]['value'] = (int(trainer.step) // amount + 1) * amount
        scheduler._startup_manifest()
        return scheduler

    def checkpoint_due(self, trainer):
        """Pin the original threshold before saving a crossing update.

        Even an interruption between the first checkpoint and maybe_run must
        not recalculate the first threshold from the post-crossing counter.
        """
        for due in self.next_due.values():
            current = trainer.step if due['unit'] == 'optimizer_steps' else trainer.supervised_tokens_total
            if current >= due['value']:
                if not self.state_path.exists():
                    self._save_state()
                return True
        return False

    def resume_before_training(self, trainer):
        """Never advance past a pending live evaluation or replay a rolled-back step."""
        if not self.state_path.exists():
            if not self.previous_hash or not (self.output_root / f'scheduler_{self.previous_hash}.json').is_file():
                return
            # Pin the inherited schedule under the new identity without changing old state.
            self._save_state()
        for name, event in self.pending.items():
            expected = event['model_identity']
            if (expected['optimizer_step'] != trainer.step or
                    expected['supervised_tokens_total'] != trainer.supervised_tokens_total):
                raise ValueError(
                    f'Pending benchmark {name} in {self.output_root} requires original '
                    f'step={expected["optimizer_step"]}, tokens={expected["supervised_tokens_total"]:,.0f}; '
                    f'loaded step={trainer.step}, tokens={trainer.supervised_tokens_total:,.0f}. '
                    'Restore the exact checkpoint or explicitly select a fresh '
                    '--benchmark-output-root for a new evaluation history.'
                )
        # maybe_run also verifies the actual weights and existing attempt identity.
        if self.pending or self.checkpoint_due(trainer):
            self.maybe_run(trainer)

    def run_selected(self, model, *, step, supervised_tokens_total, provenance,
                     benchmark_ids=None, checkpoint_id=None, checkpoint_path=None):
        """Evaluate a suite immediately (no scheduling), e.g. saved checkpoints.

        Never writes model weights. A checkpoint-specific directory avoids
        collisions with existing live training steps and other checkpoints.
        """
        selected = set(benchmark_ids) if benchmark_ids else None
        available = {b['id'] for b in self.suite['benchmarks']}
        if selected and selected - available:
            raise ValueError(f'Unknown benchmark IDs: {sorted(selected - available)}')
        rows = []
        for benchmark in self.suite['benchmarks']:
            if selected is not None and benchmark['id'] not in selected:
                continue
            if selected is None and not benchmark.get('enabled', True):
                continue
            subdir = f'step_{int(step):08d}'
            if checkpoint_id is not None:
                subdir += '_checkpoint_' + str(checkpoint_id) + '_suite_' + self.config_hash[:12]
            dest = self.output_root / subdir / benchmark['id']
            rows.append(self._evaluate_one(
                benchmark, model, dest, step=int(step),
                total=float(supervised_tokens_total), provenance=provenance,
                checkpoint_id=checkpoint_id, checkpoint_path=checkpoint_path,
                crossed=None, unit='manual_checkpoint' if checkpoint_id else 'manual_live',
            ))
        return rows

    def _evaluate_one(self, benchmark, model, dest, *, step, total, provenance,
                      crossed, unit, checkpoint_id=None, checkpoint_path=None):
        name = benchmark['id']
        identity = self._model_identity(model, step, total, checkpoint_id)
        resolved = _reasoning_identity(benchmark.get('parameters', {}), self.tokenizer) if benchmark['type'] in ('reasoning_v2', 'reasoning_v2_pilot') else {}
        evaluation_identity = {'model': identity, 'resolved': resolved}
        if (dest/'attempt.json').exists():
            attempt = json.loads((dest/'attempt.json').read_text(encoding='utf-8'))
            if attempt['evaluation_identity'] != evaluation_identity:
                raise ValueError(f'Retry identity mismatch; original weights/task/protocol required: {dest}')
        if (dest/'result.json').exists():
            from benchmarks.reasoning_v2.archive import validate_event_directory
            validated = validate_event_directory(dest)
            if validated.get('evaluation_identity') != evaluation_identity:
                raise ValueError(f'Existing result has different model/task/protocol identity: {dest}')
            existing = json.loads((dest/'result.json').read_text(encoding='utf-8'))
            if existing.get('suite_hash') != self.config_hash or existing.get('configuration') != benchmark:
                raise ValueError(f'Existing benchmark result has different configuration: {dest}')
            if benchmark['type'] == NATURAL_LONG_CONTEXT:
                from benchmarks.natural_long_context import get_manifest, _runtime_config, digest
                result = existing['results']
                corpus = get_manifest(benchmark['parameters']['manifest'])
                if (result['corpus_hash'] != corpus['corpus_hash'] or existing['checkpoint_id'] != checkpoint_id
                        or digest(result['runtime_config']) != digest(_runtime_config(model))):
                    raise ValueError(f'Existing natural context result has different identity: {dest}')
                if not all((dest / f).is_file() for f in result['report_paths'].values()):
                    raise ValueError(f'Existing natural context result has missing report files: {dest}')
            if benchmark['type'] == 'reasoning_v2_pilot':
                from benchmarks.reasoning_v2.bank import load, digest
                from benchmarks.reasoning_v2.evaluate import protocol, tokenizer_identity
                params = benchmark['parameters']; result = existing['results']
                bank = load(params['tasks'])
                expected = protocol(bank['cases_sha256'], int(params.get('max_context',1024)),
                    int(params.get('max_new_tokens',32)), int(params.get('top_k_predictions',10)))
                recorded = result['protocol']
                expected.update(selected_case_ids=[c['id'] for c in bank['cases'] if params.get('task_ids') is None or c['id'] in params['task_ids']],
                    native_graph_required=bool(params.get('require_native_cuda_graph_decode',False)),
                    native_graph_preferred=bool(params.get('prefer_native_cuda_graph_decode',False)))
                if (existing.get('status') != 'complete' or existing.get('checkpoint_id') != checkpoint_id
                        or existing.get('optimizer_step') != step or existing.get('supervised_tokens_total') != total
                        or result['protocol_sha256'] != digest(expected) or recorded != expected
                        or result.get('tokenizer_identity') != tokenizer_identity(self.tokenizer)
                        or result['count'] != len(expected['selected_case_ids']) or not (dest/'report.html').is_file()):
                    raise ValueError(f'Existing reasoning pilot result has different identity or missing report: {dest}')
            if benchmark['type'] == 'generation':
                _print_generation_speed(name, existing.get('results', {}))
            return existing
        event = {
            'benchmark_id': name, 'benchmark_type': benchmark['type'],
            'optimizer_step': step, 'supervised_tokens_total': total,
            'supervised_tokens_provenance': provenance,
            'threshold_crossed': crossed, 'threshold_unit': unit,
            'suite_hash': self.config_hash, 'configuration': benchmark,
            'checkpoint_id': checkpoint_id, 'checkpoint_path': checkpoint_path,
        }
        event['evaluation_identity'] = evaluation_identity
        event['status'] = 'running'
        _atomic_json(dest / 'attempt.json', event)
        print(f'[0093] Benchmark {name} at step={step} tokens={total:,.0f}', flush=True)
        before = time.perf_counter()
        try:
            _release_benchmark_device_memory()
            kind = benchmark['type']
            if kind in ('math', 'logic', 'python_code', 'cpp_code', 'terminal', 'narrative'):
                from benchmarks.capability_suite import (
                    run_choices, run_code, run_terminal, run_narrative)
                fn = {'math': lambda m,t,**kw: run_choices(m,t,family='math',**kw),
                      'logic': lambda m,t,**kw: run_choices(m,t,family='logic',**kw),
                      'python_code': lambda m,t,**kw: run_code(m,t,language='python',**kw),
                      'cpp_code': lambda m,t,**kw: run_code(m,t,language='cpp',**kw),
                      'terminal': run_terminal, 'narrative': run_narrative}[kind]
            elif kind in ('reasoning_v2', 'reasoning_v2_pilot'):
                from benchmarks.reasoning_v2.evaluate import run_reasoning_pilot
                fn = run_reasoning_pilot
            elif kind == NATURAL_LONG_CONTEXT:
                from functools import partial
                from benchmarks.natural_long_context import run_natural_long_context
                fn = partial(run_natural_long_context, dest=dest, checkpoint_id=checkpoint_id)
            else:
                if kind == 'long_retrieval':
                    from benchmarks.long_retrieval_0097 import run_long_retrieval
                    fn = run_long_retrieval
                else:
                    fn = {'wikitext': run_wikitext, 'corpus': run_corpus,
                          'lambada': run_lambada, 'generation': run_generation,
                          'reference_continuation': run_reference}[kind]
            with _preserve_global_rng(), _preserve_parameter_gradients(model):
                result = fn(model, self.tokenizer, **benchmark.get('parameters', {}))
            from benchmarks.live_report import (summary_metrics, reference_html,
                                                rebuild_summary_csv, capability_html)
            event.update(status='complete', results=result,
                         summary_metrics=summary_metrics('reasoning_v2_pilot' if kind == 'reasoning_v2' else kind, result),
                         elapsed_seconds=time.perf_counter() - before)
            if kind in ('reasoning_v2', 'reasoning_v2_pilot'):
                from benchmarks.reasoning_v2.evaluate import report_html
                dest.mkdir(parents=True, exist_ok=True)
                temp_report = dest/'report.html.tmp'
                temp_report.write_text(report_html(result), encoding='utf-8')
                temp_report.replace(dest/'report.html')
                if kind == 'reasoning_v2':
                    from benchmarks.live_report import write_reasoning_reports
                    result['artifacts'] = write_reasoning_reports(result, dest)
                _atomic_json(dest/'token_diagnostics.json', {'cases': [
                    {'id': c['id'], 'diagnostics': {k: v for k, v in c.items()
                        if isinstance(v, dict) and ('scores' in v or 'actual_prefix_reference_forward' in v)}}
                    for c in result['cases']]})
                _atomic_json(dest/'generated.json', {'cases': [
                    {'id': c['id'], 'generation': {k: v for k, v in c.items()
                        if isinstance(v, dict) and 'generated_token_ids' in v}}
                    for c in result['cases']]})
            _atomic_json(dest / 'result.json', event)
            if kind == 'generation':
                _print_generation_speed(name, result)
            if kind == 'reference_continuation':
                from benchmarks.live_report import reference_per_case_csv
                (dest/'report.html').write_text(reference_html(result), encoding='utf-8')
                reference_per_case_csv(result, dest/'reference_per_case.csv')
            elif kind in ('python_code', 'cpp_code', 'math', 'logic', 'terminal', 'narrative'):
                (dest/'report.html').write_text(capability_html(kind, result), encoding='utf-8')
                from benchmarks.live_report import progression_detail_csv
                progression_detail_csv(result, dest)
                if kind == 'narrative':
                    from benchmarks.live_report import narrative_detail_csv
                    narrative_detail_csv(result, dest)
            elif kind == 'long_retrieval':
                from benchmarks.live_report import long_retrieval_html, long_retrieval_case_csv
                (dest/'report.html').write_text(long_retrieval_html(result), encoding='utf-8')
                long_retrieval_case_csv(result, dest/'retrieval_by_case.csv')
            rebuild_summary_csv(self.output_root, self.config_hash, previous_hash=self.previous_hash)
            from benchmarks.reasoning_v2.archive import seal_event_directory
            seal_event_directory(dest)
        except Exception as exc:
            event.update(status='error', error=f'{type(exc).__name__}: {exc}',
                         elapsed_seconds=time.perf_counter() - before)
            (dest/'result.json').unlink(missing_ok=True)
            (dest/'completion.json').unlink(missing_ok=True)
            _atomic_json(dest/'error.json', event)
            print(f'[0093] Benchmark {name} failed: {exc}', flush=True)
            if self.suite.get('on_error', 'raise') == 'raise' or isinstance(exc, _BenchmarkGradientMutationError):
                raise
        finally:
            _release_benchmark_device_memory()
        return event

    def maybe_run(self, trainer):
        total = float(trainer.supervised_tokens_total)
        rows = []
        identity = None
        # Persist the entire due inventory before the first evaluator can fail.
        for b in self.suite['benchmarks']:
            name = b['id']
            if name not in self.next_due:
                continue
            due = self.next_due[name]
            current = int(trainer.step) if due['unit'] == 'optimizer_steps' else total
            if current < due['value'] and name not in self.pending:
                continue
            if identity is None:
                identity = self._model_identity(trainer.model, int(trainer.step), total)
            if name in self.pending:
                if self.pending[name]['model_identity'] != identity:
                    raise ValueError(f'Pending benchmark {name} requires original weights/step/token identity; never relabel later weights')
                continue
            relative = f'step_{trainer.step:08d}/{name}'
            resolved = _reasoning_identity(b.get('parameters', {}), self.tokenizer) if b['type'] in ('reasoning_v2', 'reasoning_v2_pilot') else {}
            self.pending[name] = {'model_identity': identity, 'threshold': due['value'],
                                  'status': 'running', 'path': relative}
            self.required_events.append({'path': relative, 'benchmark_id': name,
                                         'evaluation_identity': {'model': identity, 'resolved': resolved}})
        if identity is not None:
            self._save_state()
        for benchmark in self.suite['benchmarks']:
            name = benchmark['id']
            if name not in self.next_due:
                continue
            due = self.next_due[name]
            current = int(trainer.step) if due['unit'] == 'optimizer_steps' else total
            if current < due['value'] and name not in self.pending:
                continue
            amount = int(benchmark['every_optimizer_steps'] if due['unit']=='optimizer_steps'
                         else benchmark['every_supervised_tokens'])
            identity = self._model_identity(trainer.model, int(trainer.step), total)
            if name in self.pending:
                if self.pending[name]['model_identity'] != identity:
                    raise ValueError(f'Pending benchmark {name} requires original weights/step/token identity; never relabel later weights')
            else:
                self.pending[name] = {'model_identity': identity, 'threshold': due['value'],
                                      'status': 'running', 'path': f'step_{trainer.step:08d}/{name}'}
                self._save_state()
            pending = self.pending[name]
            dest = self.output_root / pending['path']
            try:
                event = self._evaluate_one(benchmark, trainer.model, dest, step=int(trainer.step),
                    total=total, provenance=trainer.supervised_tokens_provenance,
                    crossed=pending['threshold'], unit=due['unit'])
            except BaseException:
                pending['status'] = 'error' if (dest/'error.json').exists() else 'interrupted'
                self._save_state()
                raise
            rows.append(event)
            if event['status'] == 'complete':
                due['value'] = (int(current)//amount + 1) * amount
                del self.pending[name]
            else:
                pending['status'] = event['status']
            self._save_state()
        return rows
