"""Read-only NumPy/CuPy study of frozen native JEPA snapshots or a lexical control."""
import argparse
from contextlib import nullcontext
from dataclasses import replace
import hashlib
import json
from pathlib import Path

import numpy as np

from mini_llm.backend import BACKEND_NAME, asnumpy, xp
from mini_llm.checkpoint import load_checkpoint
from mini_llm.data.jepa import Pair, _digest, _tokenizer
from mini_llm.jepa import JepaConfig, _rows
from mini_llm.model.decoder_lm import DecoderLanguageModel
from mini_llm.model.semantic_head import SemanticHead, _project
from mini_llm.model_loading import read_native_config
from mini_llm.parameter import no_parameter_grad_allocation
from .jepa_metrics import analyze, discrimination, distribution, geometry, spectrum
from .jepa_probes import gradient_report, isolation_report


def active_paths():
    # Best effort on Linux, not a substitute for explicit snapshot publication.
    for proc in Path('/proc').glob('[0-9]*'):
        try:
            args = (proc / 'cmdline').read_bytes().decode(errors='replace').split('\0')
            if not any(Path(arg).name in ('train_model.py', 'train_heterogeneous.py') for arg in args):
                continue
            for i, arg in enumerate(args):
                flag, sep, val = arg.partition('=')
                if flag in ('--checkpoint-dir', '--resume-from'):
                    root = ((proc / 'cwd').readlink() / (val if sep else args[i+1])).resolve()
                    yield root
                    yield root.with_name(root.name + '.previous')
        except (OSError, IndexError):
            continue


def bank_data(path):
    bank = json.loads(path.read_text())
    rows = bank['rows']
    if (bank['version'] != 1 or _digest(rows) != bank['records_sha256'] or len(rows) < 2
            or len({r['index'] for r in rows}) != len(rows)):
        raise ValueError('invalid bank version, identity or pair indices')
    for r in rows:
        if (not r['grounding'] or bool(r['negative']) != bool(r['classification'])
                or bool(r['negative']) != bool(r['mutation'])):
            raise ValueError('inconsistent grounding or negative')
    return bank


def load_snapshot(path, bank, probes):
    config = read_native_config(path)
    if not config.is_model_d or config.progressive_depth:
        raise ValueError('expected a fixed-depth Model D snapshot')
    tokenizer = _tokenizer(path / 'tokenizer.json', bank['tokenizer_sha256'])
    eos = tokenizer.token_to_id('<|eos|>')
    if eos is None or tokenizer.get_vocab_size() != config.tokenizer_vocab_size:
        raise ValueError('incompatible vocabulary or EOS')
    weights, _, state = load_checkpoint(path, skip_optimizer=True)
    info = (state or {}).get('jepa', {})
    if not info.get('enabled') or state['data_provenance']['tokenizer_sha256'] != bank['tokenizer_sha256']:
        raise ValueError('expected JEPA state and matching tokenizer')
    cfg = JepaConfig.from_dict(**info['config'])
    dtype = config.dtype if BACKEND_NAME == 'cupy' else 'float32'
    with nullcontext() if probes else no_parameter_grad_allocation():
        model = DecoderLanguageModel(replace(config, dtype=dtype), rng_seed=42, dtype=dtype)
        head = SemanticHead(cfg.semantic_head, dtype=dtype)

    def restore(params, tensors, prefix):
        names = {prefix + p.name for p in params}
        if names != {k for k in tensors if k.startswith(prefix)}:
            raise ValueError('incomplete or unexpected compute weights')
        for p in params:
            x = tensors[prefix + p.name]
            if x.shape != p.shape or not bool(xp.isfinite(xp.asarray(x)).all()):
                raise ValueError(f'invalid weight: {p.name}')
            p.data[...] = xp.asarray(x)

    restore(model.parameters(), weights, '')
    model.refresh_compute_buffers()
    with np.load(path / 'optimizer_state' / 'auxiliary.npz', allow_pickle=False) as archive:
        restore(head.parameters(), archive, 'weight.')
    return model, head, cfg, eos, state, config.dtype


def readouts(head, h, mask):
    z, tape, _ = head.forward(h, mask)
    lengths = mask.sum(axis=1)
    if head.config.pooling == 'mean':
        state = xp.where(mask[..., None], h.astype(xp.float32), 0.).sum(axis=1) / lengths[:, None].astype(xp.float32)
    else:
        state = h[xp.arange(len(h)), lengths - 1].astype(xp.float32)
    states, stats = [state], []
    last_p = None
    for _, _, _, p, _, branch in tape['steps']:
        previous = state
        state = branch if head.alpha is None else previous + head.alpha.data * branch
        states.append(state)
        entropy = -(p * xp.log(xp.maximum(p, 1e-30))).sum(axis=1)
        change = xp.linalg.norm(state - previous, axis=1)
        old_norm = xp.linalg.norm(previous, axis=1)
        new_norm = xp.linalg.norm(state, axis=1)
        item = dict(entropy=entropy, max_weight=p.max(axis=1), change=change,
                    normalized_entropy=entropy / xp.log(xp.maximum(2, lengths)),
                    relative_change=change / xp.maximum(old_norm, 1e-12),
                    consecutive_cosine=(previous * state).sum(axis=1) / xp.maximum(old_norm * new_norm, 1e-30))
        if last_p is not None:
            item['attention_tv'] = .5 * abs(p - last_p).sum(axis=1)
        stats.append(item)
        last_p = p
    projected = [_project(head.proj, head.final_norm.forward(s)[0])[0] for s in states]
    np.testing.assert_array_equal(asnumpy(projected[-1]), asnumpy(z))
    return asnumpy(xp.stack(states)), asnumpy(xp.stack(projected)), [
        {name: asnumpy(value) for name, value in item.items()} for item in stats]


def encode(model, head, views, n, eos, batch_size, arrays):
    steps = head.config.iterations + 1
    states = np.empty((steps, 2*n, head.config.state_dim), np.float32)
    backbone = np.empty((len(views), head.config.state_dim), np.float32)
    projected = np.empty((steps, len(views), head.config.embedding_dim), np.float32)
    stats = [{} for _ in range(steps)]
    ce_sum = tokens = 0
    extra = int(not head.config.exclude_eos)
    for start, stop in ((0, 2*n), (2*n, len(views))):
        order = np.array(sorted(range(start, stop), key=lambda i: len(views[i])))
        for offset in range(0, len(order), batch_size):
            idx = order[offset:offset+batch_size]
            ids, lengths = _rows([views[i] for i in idx], eos, model.config.context_length, extra)
            h = model.forward_body(xp.asarray(ids[:, :-1].copy()), return_cache=False)
            pos = np.arange(h.shape[1])
            mask = xp.asarray(pos < (lengths + extra)[:, None])
            s, z, diagnostics = readouts(head, h, mask)
            if head.config.pooling == 'mean':
                backbone[idx] = s[0]
            else:
                hidden = xp.where(mask[..., None], h.astype(xp.float32), 0.)
                backbone[idx] = asnumpy(hidden.sum(axis=1) / mask.sum(axis=1, keepdims=True, dtype=xp.float32))
            projected[:, idx] = z
            if start:
                continue
            states[:, idx] = s
            for k, item in enumerate(diagnostics, 1):
                for name, values in item.items():
                    if name not in stats[k]:
                        stats[k][name] = np.empty(2*n)
                    stats[k][name][idx] = values
            ce, _ = model.chunked_lm_head_loss_forward(h, ids[:, 1:], loss_mask=pos < lengths[:, None])
            tokens += int(lengths.sum())
            ce_sum += ce * int(lengths.sum())
    arrays.update(states=states, projected=projected, backbone=backbone)
    return dict(ce=ce_sum / tokens, supervised_tokens=tokens), stats


def diagnostics(z, rows):
    z = np.asarray(z, np.float64)
    pooled = z[:2*len(rows)]
    if (z.ndim != 2 or len(z) != 2*len(rows) + sum(r['negative'] is not None for r in rows)
            or not np.isfinite(z).all()):
        raise ValueError('invalid embedding bank')
    return dict(geometry=geometry(pooled), raw=discrimination(z, rows),
                centered=discrimination(z - pooled.mean(axis=0), rows))


def backbone_report(z, rows):
    missing = len(z) == 2*len(rows) and any(r['negative'] is not None for r in rows)
    if missing:
        rows = [dict(r, negative=None, mutation=None, classification=None) for r in rows]
    return dict(missing_negative_states=missing, **diagnostics(z, rows))


def saved_report(path, bank):
    rows = bank['rows']
    with np.load(path, allow_pickle=False) as archive:
        if (not np.array_equal(archive['indices'], [r['index'] for r in rows]) or
                not np.array_equal(archive['negative_indices'], [r['index'] for r in rows if r['negative'] is not None]) or
                ('records_sha256' in archive and archive['records_sha256'].item() != bank['records_sha256'])):
            raise ValueError('array/bank identity or order mismatch')
        report = dict(mode='arrays', source=str(path), pairs=len(rows), records_sha256=bank['records_sha256'])
        if 'backbone' in archive:
            report['backbone'] = backbone_report(archive['backbone'], rows)
        elif 'states' in archive:
            # Legacy states[0] is the configured pool, normally mean for Model D.
            metadata = path.with_name('report.json')
            config = json.loads(metadata.read_text()).get('config', {}) if metadata.exists() else {}
            pooling = config.get('semantic_head', {}).get('pooling')
            if pooling in (None, 'mean'):
                report['backbone'] = backbone_report(archive['states'][0], rows)
                report['backbone']['pooling'] = pooling or 'assumed_mean'
        if 'projected' in archive:
            report['iterations'] = [dict(iteration=k, **diagnostics(z, rows))
                                    for k, z in enumerate(archive['projected'])]
            last = report['iterations'][-1]
            report.update({key: last[key] for key in ('geometry', 'raw', 'centered')})
        else:
            report.update(diagnostics(archive['embeddings'], rows))
    return report


def trajectory(arrays, stats, rows):
    results = []
    for k, (s, z, item) in enumerate(zip(arrays['states'], arrays['projected'], stats, strict=True)):
        x = s.astype(np.float64)
        z = z.astype(np.float64)
        eigen = np.linalg.eigvalsh(np.atleast_2d(np.cov(x.T)))[::-1]
        arrays[f'state_{k}_eigenvalues'] = eigen
        results.append(dict(iteration=k, norm=distribution(np.linalg.norm(x, axis=1)), **spectrum(eigen),
                            **{name: distribution(value) for name, value in item.items()},
                            **diagnostics(z, rows)))
    return results


def evaluate(bank, path, output, batch_size, probes):
    rows = bank['rows']
    n = len(rows)
    views = [r[side] for side in ('a', 'b', 'negative') for r in rows if r[side] is not None]
    arrays = dict(records_sha256=np.array(bank['records_sha256']), indices=np.array([r['index'] for r in rows]),
                  negative_indices=np.array([r['index'] for r in rows if r['negative'] is not None], np.int64))
    report = dict(records_sha256=bank['records_sha256'], screened=bank['screened'], pairs=n,
                  tokenizer_sha256=bank['tokenizer_sha256'], numpy=np.__version__)
    settings = {}
    if path is None:
        report['mode'] = 'token_counts_mod_512'
        z = np.stack([np.bincount(np.asarray(v) % 512, minlength=512) for v in views]).astype(np.float32)
    else:
        model, head, cfg, eos, state, dtype = load_snapshot(path, bank, probes)
        info = state['jepa']
        screen, cursor = bank['screened'], info['train_cursor']
        covered = (info['processed_pairs'] <= screen['pairs'] and
                   all(cursor[k] == screen[k] for k in ('campaign', 'seed')))
        if not covered:
            print('WARNING: training prefix not fully screened for', path, flush=True)
        report.update(mode=f'{BACKEND_NAME}_{model.config.dtype}', checkpoint=str(path), stored_dtype=dtype, batch_size=batch_size,
                      step=state['step'], phase_step=info['steps'], processed_pairs=info['processed_pairs'],
                      training_tokens=info['supervised_tokens_a'] + info['supervised_tokens_b'],
                      screened_prefix_covers_checkpoint=covered, config=info['config'])
        if any(not v or min(v) < 0 or max(v) >= model.config.tokenizer_vocab_size for v in views):
            raise ValueError('invalid bank content IDs')
        ce, stats = encode(model, head, views, n, eos, batch_size, arrays)
        report.update(ce, iterations=trajectory(arrays, stats, rows),
                      backbone=backbone_report(arrays['backbone'], rows))
        z = arrays['projected'][-1]
        settings.update(size=cfg.pairs_per_batch, target=cfg.loss.variance_target, epsilon=cfg.loss.epsilon)
        if probes:
            scale = cfg.jepa_cost_ratio
            if cfg.semantic_warmup_steps:
                scale *= min(1., max(1, info['steps']) / cfg.semantic_warmup_steps)
            pairs = [Pair(r['index'], tuple(r['a']), tuple(r['b']), tuple(r['negative']) if r['negative'] else None,
                          r['classification']) for r in rows[:cfg.pairs_per_batch]]
            report['gradients'] = gradient_report(model, head, cfg, pairs, eos, scale=scale)
            report['isolation'] = isolation_report(model, head, cfg, pairs, eos)
    arrays['embeddings'] = z
    report.update(analyze(z, rows, arrays, **settings))
    output.mkdir()
    with (output / 'arrays.npz').open('xb') as f:
        np.savez(f, **arrays)
    with (output / 'report.json').open('x') as f:
        json.dump(report, f, allow_nan=False, indent=2)
    raw, centered = report['raw'], report['centered']
    return dict(directory=output.name, mode=report['mode'], step=report.get('step'), ce=report.get('ce'),
                screened=report.get('screened_prefix_covers_checkpoint'), positive=raw['positive']['mean'],
                unrelated=raw['unrelated']['mean'], accuracy=raw['accuracy'], centered_accuracy=centered['accuracy'],
                local=report['local'], pooled=report['populations']['pooled'],
                gradients=report.get('gradients', {}).get('groups'))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bank', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--batch-size', type=int, default=8)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--arrays', type=Path, help='CPU-only offline analysis of an existing arrays.npz')
    mode.add_argument('--lexical', action='store_true')
    mode.add_argument('--snapshot', type=Path, action='append')
    parser.add_argument('--confirm-inactive', action='store_true')
    parser.add_argument('--probes', action='store_true')
    args = parser.parse_args(argv)
    if BACKEND_NAME not in ('numpy', 'cupy') or args.batch_size < 1:
        parser.error('use NumPy or CuPy and a positive batch size')
    if BACKEND_NAME == 'cupy' and (args.probes or args.lexical):
        parser.error('CuPy mode supports forward-only snapshot evaluation')
    if args.arrays and (BACKEND_NAME != 'numpy' or args.probes):
        parser.error('--arrays requires NumPy without probes')
    if args.snapshot and not args.confirm_inactive:
        parser.error('only independently frozen snapshots: --confirm-inactive required')
    if args.lexical and args.probes:
        parser.error('probes require model weights')
    paths = [p.resolve() for p in args.snapshot or []]
    output = args.output.resolve()
    inputs = [args.bank.resolve()] + ([args.arrays.resolve()] if args.arrays else [])
    for root in active_paths():
        if any(p.is_relative_to(root) for p in paths + [output] + inputs):
            parser.error('refusing active training path')
    if output.exists() or any(output.is_relative_to(p) or not p.is_dir() for p in paths):
        parser.error('require existing independent snapshots and fresh external output')
    bank = bank_data(args.bank)
    if args.arrays:
        report = saved_report(args.arrays, bank)
        output.mkdir()
        with (output / 'report.json').open('x') as f:
            json.dump(report, f, indent=2, allow_nan=False)
        return
    output.mkdir()
    history = []
    for i, path in enumerate(paths or [None]):
        result = evaluate(bank, path, output / f'{i:03d}', args.batch_size, args.probes)
        history.append(result)
        print(result['directory'], result['mode'], result['step'], result['positive'], result['accuracy'], flush=True)
    with (output / 'history.json').open('x') as f:
        json.dump(dict(records_sha256=bank['records_sha256'], bank_sha256=hashlib.sha256(args.bank.read_bytes()).hexdigest(),
                       history=history), f, indent=2, allow_nan=False)


if __name__ == '__main__':
    main()
