"""CPU-only frozen decoder measurements for model_health."""
from contextlib import ExitStack, nullcontext
from dataclasses import replace
import hashlib
import json
import os
from unittest.mock import patch

import numpy as np

from .model_lab import ablate, instrument, spectrum
from .lab_points import native_points, patch_trial, feature_spectrum, circuit_trial


def ratio(x, y):
    return float(x / y) if y else None


def energy(x):
    return float(np.einsum('i,i->', x.ravel(), x.ravel(), dtype=np.float64))


def stats(x):
    finite = np.isfinite(x)
    count = int(x.size - finite.sum())
    if count:
        return dict(nonfinite=count)
    return dict(nonfinite=0, rms=(energy(x)/x.size)**.5, maximum=float(np.max(np.abs(x))),
                zero_share=float(np.mean(x == 0)))


def geometry(x):
    x = x.astype(np.float64)
    norms = np.linalg.norm(x, axis=1)
    mu = x.mean(0)
    length = float(np.linalg.norm(mu))
    centered = x - mu
    eig = np.linalg.eigvalsh(centered.T @ centered).clip(min=0)[::-1]
    spectrum = eig[eig > 0] / eig.sum() if eig.sum() else np.array([])
    v = x / np.where(norms > 0, norms, 1)[:, None]
    directional = v.T @ v
    return dict(centroid_norm=length, centered_rms_norm=(energy(centered)/len(x))**.5,
                common_energy=ratio(len(x)*length**2, energy(x)), mean_norm=float(norms.mean()),
                norm_p05=float(np.percentile(norms, 5)), norm_p95=float(np.percentile(norms, 95)),
                zero_rows=int((norms == 0).sum()),
                axis_cosine_ge_09=int((v @ mu >= .9*length).sum()) if length else None,
                directional_pr=ratio(float(np.trace(directional))**2, energy(directional)),
                centered_pr=ratio(1, energy(spectrum)),
                effective_rank=float(np.exp(-spectrum @ np.log(spectrum))) if spectrum.size else 0,
                top_share=float(spectrum[0]) if spectrum.size else None,
                dimensions_90=int(np.searchsorted(spectrum.cumsum(), .9)+1) if spectrum.size else 0)


def movement(x, old):
    a, b = energy(x), energy(old)
    diff = energy(x-old)
    radial = ratio(a-b-diff, 2*b)
    orthogonal = max(0., diff/b - radial**2)**.5 if b else None
    return dict(relative_change=ratio(diff**.5, b**.5), norm_ratio=ratio(a**.5, b**.5),
                cosine=ratio(a+b-diff, 2*(a*b)**.5), radial=radial, orthogonal=orthogonal)


def lens_rows(model, ids, positions, states, logits):
    def log_probs(values):
        shifted = values.astype(np.float64) - values.max()
        return shifted - np.log(np.exp(shifted).sum())

    for component, state in states:
        normalized, _ = model.final_norm.forward(state)
        projected, _ = model.output_proj.forward(normalized)
        if not np.isfinite(projected).all():
            raise FloatingPointError(f'nonfinite lens logits at {component}')
        for j, pos in enumerate(positions):
            target = int(ids[0, pos+1])
            lp = log_probs(projected[0, j])
            final = log_probs(logits[0, pos])
            yield dict(component=component, position=int(pos), input_id=int(ids[0, pos]),
                       target_id=target, top_id=int(lp.argmax()),
                       residual_rms=float(np.sqrt(np.mean(state[0, j].astype(float)**2))),
                       target_probability=float(np.exp(lp[target])),
                       target_rank=1 + int(np.count_nonzero(lp > lp[target])),
                       ce_nats=float(-lp[target]), entropy_nats=float(-np.exp(lp) @ lp),
                       kl_final_to_lens_nats=float(np.exp(final) @ (final-lp)))


def probe(model, ids, gradients=False, *, details=False, ablations=(), lens=(),
          patch_ids=None, patch_point=None, patch_position=None, circuit=None):
    """Observe actual residual boundaries on a private FP32 model, with optional reference verification."""
    if (ids.ndim != 2 or not np.issubdtype(ids.dtype, np.integer) or not ids.size
            or not 2 <= ids.shape[1] <= min(model.config.context_length+1, 513)
            or ids.size > 2048 or ids.min() < 0 or ids.max() >= model.config.tokenizer_vocab_size):
        raise ValueError('expected valid unpadded integer token IDs [B, 2..513], at most 2048 IDs')
    ids = np.ascontiguousarray(ids, dtype=np.int64)
    lens = tuple(lens)
    if lens and (len(ids) != 1 or len(lens) > 8 or any(
            isinstance(t, bool) or not isinstance(t, (int, np.integer)) or not 0 <= t < ids.shape[1]-1
            for t in lens) or len(set(lens)) != len(lens)):
        raise ValueError('lens requires one sequence and 1..8 distinct positions with a next token')
    points = native_points(model, ids.shape[0], ids.shape[1]-1, lens)
    taps = [(p.component, p.module) for p in points if p.tensor == 'residual_in']
    patching = any(v is not None for v in (patch_ids, patch_point, patch_position))
    states = []
    if lens or ablations or patching or circuit is not None:
        reference = model.forward(ids[:, :-1].copy(), return_cache=False)
    branches = []
    previous = None
    last_delta = None

    def observe(name, forward):
        def capture(x, *args, **kwargs):
            nonlocal previous, last_delta
            if not np.isfinite(x).all():
                raise FloatingPointError(f'nonfinite residual entering {name}')
            if lens:
                states.append((name, np.take(x, lens, axis=1)))
            output = forward(x, *args, **kwargs)
            if previous is not None:
                label, before, norm_rms = previous
                delta = x - before
                a, b, c = energy(before), energy(delta), energy(x)
                branches.append(dict(component=label, input_rms=(a/x.size)**.5, normalized_rms=norm_rms,
                                     delta_rms=(b/x.size)**.5, output_rms=(c/x.size)**.5,
                                     delta_input_ratio=ratio(b**.5, a**.5),
                                     residual_cosine=ratio(c-a-b, 2*(a*b)**.5),
                                     preceding_delta_cosine=None if last_delta is None else
                                     ratio(cross(delta, last_delta), (b*energy(last_delta))**.5),
                                     token_rms_p99=float(np.percentile(np.sqrt(np.mean(x*x, axis=-1)), 99))))
                if details:
                    # Accumulate like energy(), without FP32 squares or cosine cancellation.
                    input_energy = np.einsum('...i,...i->...', before, before, dtype=np.float64)
                    delta_energy = np.einsum('...i,...i->...', delta, delta, dtype=np.float64)
                    output_energy = np.einsum('...i,...i->...', x, x, dtype=np.float64)
                    alignment = np.einsum('...i,...i->...', before, delta, dtype=np.float64)
                    for batch, position in np.ndindex(x.shape[:2]):
                        ea = float(input_energy[batch, position])
                        eb = float(delta_energy[batch, position])
                        ec = float(output_energy[batch, position])
                        report['branch_tokens'].append(dict(
                            component=label, batch=batch, position=position,
                            input_id=int(ids[batch, position]), target_id=int(ids[batch, position+1]),
                            input_rms=(ea/x.shape[-1])**.5, output_rms=(ec/x.shape[-1])**.5,
                            delta_rms=(eb/x.shape[-1])**.5, delta_input_ratio=ratio(eb**.5, ea**.5),
                            residual_cosine=ratio(float(alignment[batch, position]), (ea*eb)**.5)))
                last_delta = delta
            previous = name, x.copy(), stats(output[0]).get('rms')
            return output
        return capture

    report = dict(instrumentation=[p.metadata() for p in points])
    if details:
        report['branch_tokens'] = []
    with ExitStack() as stack:
        if details or ablations:
            instrument(stack, model, report)
        for name, norm in taps:
            stack.enter_context(patch.object(norm, 'forward', observe(name, norm.forward)))
        result = model.forward(ids[:, :-1].copy(), return_cache=gradients)
    if [b['component'] for b in branches] != [name for name, _ in taps[:-1]]:
        raise RuntimeError('incomplete residual trace; unsupported execution path')
    logits, cache = result if gradients else (result, None)
    if not np.isfinite(logits).all():
        raise FloatingPointError('nonfinite logits')
    if lens or ablations or patching or circuit is not None:
        if not np.array_equal(reference, logits):
            raise RuntimeError('instrumentation changed reference logits')
        del reference
        report['reference_verified'] = True
    if lens:
        report['lens'] = list(lens_rows(model, ids, lens, states, logits))
        if len(lens) >= 2:
            report['features'] = feature_spectrum(states)
        states.clear()
    targets = ids[:, 1:].copy()
    ce, loss_cache = model.compute_loss(logits, targets)
    shifted = logits - logits.max(-1, keepdims=True)
    logp = shifted - np.log(np.exp(shifted).sum(-1, keepdims=True))
    prediction = dict(tokens=int(targets.size), ce=float(ce), accuracy=float(np.mean(logits.argmax(-1)==targets)),
                      entropy=float(-(np.exp(logp)*logp).sum(-1).mean()),
                      logit_rms=stats(logits)['rms'], final_norm_rms=previous[2],
                      token_sha256=hashlib.sha256(ids.tobytes()).hexdigest(), shape=list(ids.shape))
    report.update(branches=branches, prediction=prediction)
    if gradients:
        model.zero_grad()
        model.backward(model.backward_loss(loss_cache), cache)
        records = []
        for p in model.parameters():
            row = dict(name=p.name, **stats(p.grad))
            if not row['nonfinite']:
                g, w = energy(p.grad), energy(p.data)
                row.update(grad_weight_ratio=ratio(g**.5, w**.5), grad_weight_cosine=ratio(cross(p.grad,p.data), (g*w)**.5))
            records.append(row)
        report['gradients'] = records
    if circuit is not None:
        report['circuit'] = circuit_trial(model, points, ids, logits, circuit)
    if patching:
        report['patching'] = [patch_trial(model, points, ids, logits, patch_ids, patch_point, patch_position)]
    if ablations:
        report['ablations'] = ablate(model, ids, logits, ablations, report['heads'])
    return report


def cross(x, y):
    return float(np.einsum('i,i->', x.ravel(), y.ravel(), dtype=np.float64))


def inspect(root, baseline=None, tokens=None, gradients=False, *, text=None, details=False,
            ablations=(), spectra=False, lens=(), patch_source=None, patch_point=None,
            patch_position=None, semantic=False, circuit=None, study=None, options=None, comparison=None, example_text=None):
    if os.environ.get('MINI_LLM_BACKEND') != 'numpy':
        raise ValueError('set MINI_LLM_BACKEND=numpy before snapshot inspection')
    from mini_llm.backend import BACKEND_NAME
    from mini_llm.checkpoint import _load_parameter_array, initialize_matching_parameters
    from mini_llm.model.decoder_lm import DecoderLanguageModel
    from mini_llm.model_loading import read_native_config
    from mini_llm.parameter import no_parameter_grad_allocation
    if BACKEND_NAME != 'numpy':
        raise RuntimeError('snapshot inspection requires NumPy')
    config = read_native_config(root)
    if config.progressive_depth or not (config.is_model_d or (
            config.dual_resolution.enabled and config.dual_resolution.compression_mode == 'matrix_pool'
            and config.ffn_mode == 'dense' and not config.is_model_c)):
        raise ValueError('expected fixed-depth Model D or dense matrix-pool Model B')
    state = json.loads((root/'training_state.json').read_text())
    tokenizer = (root/'tokenizer.json').read_bytes()
    paths = {p.name: p for p in (root/'model_params').glob('*.npy')}
    if 'embedding.W.npy' not in paths:
        raise ValueError('missing native vocabulary')
    flags, tensors = [], []
    report = dict(kind='snapshot', checkpoint=str(root), step=state.get('step'),
                  supervised_tokens=state.get('supervised_tokens_total'), flags=flags,
                  tokenizer_sha256=hashlib.sha256(tokenizer).hexdigest(),
                  architecture=dict(family='D' if config.is_model_d else 'B', layers=config.n_layers,
                                    width=config.d_model, context=config.context_length,
                                    query_heads=config.n_q_heads, kv_heads=config.n_kv_heads,
                                    ffn=config.d_ff, tied=config.tie_embeddings))
    if baseline:
        if (read_native_config(baseline) != config or (baseline/'tokenizer.json').read_bytes()!=tokenizer
                or set(paths) != {p.name for p in (baseline/'model_params').glob('*.npy')}):
            raise ValueError('baseline must match config, tokenizer and tensor inventory')
        report.update(baseline=str(baseline), baseline_step=json.loads((baseline/'training_state.json').read_text()).get('step'))
    for name, path in sorted(paths.items()):
        x = _load_parameter_array(path).astype(np.float32, copy=False)
        row = dict(name=path.stem, shape=list(x.shape), elements=x.size, **stats(x))
        tensors.append(row)
        if row['nonfinite']:
            flags.append(f'{name}: nonfinite weights')
            continue
        if name == 'embedding.W.npy':
            report['vocabulary'] = geometry(x)
        elif spectra and x.ndim == 2:
            row.update(spectrum(x))
        if baseline:
            old = _load_parameter_array(baseline/'model_params'/name).astype(np.float32, copy=False)
            if x.shape != old.shape or not np.isfinite(old).all():
                raise ValueError(f'incompatible or nonfinite baseline: {name}')
            row.update(movement(x, old))
            if name == 'embedding.W.npy':
                report['baseline_vocabulary'] = geometry(old)
                report['centroid_movement'] = movement(x.mean(0, dtype=float), old.mean(0, dtype=float))
                lengths = np.linalg.norm(x, axis=1)*np.linalg.norm(old, axis=1)
                valid = lengths > 0
                if valid.any():
                    cos = np.einsum('ij,ij->i', x, old)[valid]/lengths[valid]
                    report['median_row_rotation_deg'] = float(np.median(np.degrees(np.arccos(cos.clip(-1,1)))))
            del old
        del x
    report.update(tensors=tensors, elements=sum(r['elements'] for r in tensors))
    if report['elements'] != config.estimated_parameter_count():
        flags.append('parameter count differs from config estimate; verify tensor inventory')
    has_input = bool(tokens or text or example_text is not None)
    if any(v is not None for v in (patch_source, patch_point, patch_position, circuit)) and not has_input:
        raise ValueError('patching requires recipient IDs or text')
    if study and flags:
        raise ValueError('cannot run research study with weight warnings')
    if (has_input or semantic) and flags:
        flags.append('probe skipped due to weight warnings')
    elif has_input or semantic or study:
        ids = encoder = None
        if text or example_text is not None or semantic or study == 'meaning':
            from mini_llm.model_loading import _load_native_tokenizer
            encoder, _ = _load_native_tokenizer(root)
        if text or example_text is not None:
            content = text.read_text(encoding='utf-8') if text else example_text
            ids = np.asarray([encoder.encode(content)], dtype=np.int64)
        elif tokens:
            ids = np.load(tokens, allow_pickle=False, mmap_mode='r')
        automatic = None
        if example_text is not None:
            paired = study in ('causal', 'mechanisms') and not comparison
            patch = not study and patch_point is not None and patch_source is None
            limit = min(config.context_length, 128 if study == 'mechanisms' else 512)
            if paired or patch:
                from .lab_samples import aligned_example
                ids, automatic, info = aligned_example(example_text, encoder, ids, limit)
                info['role'] = 'validation' if study == 'mechanisms' else 'patch donor'
                report['comparison_sample'] = info
            elif not comparison and not patch_source and ids.shape[1] > limit + 1:
                report['sample_prefix'] = dict(tokens=limit + 1, original_tokens=ids.shape[1])
                ids = ids[:, :limit+1]
        if ids is not None and (ids.ndim != 2 or not 2 <= ids.shape[1] <= 513 or ids.size > 2048):
            raise ValueError('Use a shorter analysis sample: 2–513 token IDs per row and at most 2048 total')
        if ids is not None:
            report['input_tokens'] = dict(shape=list(ids.shape),
                sha256=hashlib.sha256(np.ascontiguousarray(ids, dtype=np.int64).tobytes()).hexdigest(),
                prediction_positions=ids.shape[1]-1)
        def load_private(source, with_gradients=False):
            with nullcontext() if with_gradients else no_parameter_grad_allocation():
                decoder = DecoderLanguageModel(replace(config, dtype='float32'), rng_seed=42, dtype='float32')
            if set(paths) != {p.name+'.npy' for p in decoder.parameters()}:
                raise ValueError('unexpected parameter inventory')
            _, missing, _ = initialize_matching_parameters(source, decoder.parameters())
            if missing:
                raise ValueError(f'missing parameters: {missing}')
            decoder.refresh_compute_buffers()
            return decoder

        model = load_private(root, gradients)
        if study:
            from .lab_studies import run
            if ids is not None:
                if (not np.issubdtype(ids.dtype, np.integer) or not ids.size or ids.min() < 0
                        or ids.max() >= config.tokenizer_vocab_size or ids.shape[1]-1 > config.context_length):
                    raise ValueError('invalid study token IDs or context length')
                ids = np.ascontiguousarray(ids, dtype=np.int64)
            base = load_private(baseline) if study == 'geometry' and baseline else None
            report.update(study=study, study_options=options)
            report.update(run(study, options, model, ids, comparison=comparison, baseline_model=base,
                              root=root, tokenizer=encoder, automatic=automatic))
        elif ids is not None:
            donor = np.load(patch_source, allow_pickle=False, mmap_mode='r') if patch_source else automatic
            report.update(probe(model, ids, gradients, details=details, ablations=ablations, lens=lens,
                                patch_ids=donor, patch_point=patch_point, patch_position=patch_position, circuit=circuit))
        if semantic:
            from types import SimpleNamespace
            from .lab_semantic import semantic_probe
            report['arithmetic'] = semantic_probe(SimpleNamespace(model=model, tokenizer=encoder))
        flags.extend(f'{r["name"]}: nonfinite gradient' for r in report.get('gradients', []) if r['nonfinite'])
    return report
