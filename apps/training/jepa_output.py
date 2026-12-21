"""Owner-side CSV history and console reports for paired training."""
from contextlib import contextmanager
import csv
import json


_TRAIN = '''step loss ce semantic_loss lr grad_norm positive_cosine alignment variance covariance
    weighted_alignment weighted_variance weighted_covariance jepa_cost_ratio jepa_effective_scale
    ce_final_norm_grad semantic_final_norm_grad supervised_tokens supervised_total tokens_a tokens_b
    pairs pairs_total tokens_per_second pairs_per_second sampling_s elapsed_s shard offset
    owner_microbatches peer_microbatches peer_pairs peer_tokens peer_drain_s physical_rows
    packed_batches replay_batches ffn_rows capacity_tokens'''.split()
_VALIDATION = '''ce supervised_tokens positive_cosine unrelated_cosine cosine_gap embedding_norm
    effective_rank negative_count discrimination_accuracy positive_negative_margin'''.split()
_TAIL = ['evaluation_json', 'checkpoint_dir', 'start_step']
_LEGACY = _TRAIN + ['val_' + k for k in _VALIDATION] + _TAIL
_VALIDATION += '''common_energy directional_concentration centered_positive_cosine centered_unrelated_cosine
    centered_cosine_gap centered_discrimination_accuracy centered_positive_negative_margin'''.split()
_PRE_DIRECTIONAL = _TRAIN + ['alignment_mode', 'alignment_cosine', 'semantic_to_ce_grad'] + [
    'val_' + k for k in _VALIDATION] + _TAIL
_GEOMETRY = '''centered_positive_cosine mean_norm rms_norm min_norm max_norm coordinate_variance
    common_energy unrelated_cosine centered_unrelated_cosine ce_semantic_cosine'''.split()
_COLUMNS = _TRAIN + '''alignment_mode alignment_cosine semantic_to_ce_grad regularization
    directional_first directional_second weighted_directional_first weighted_directional_second'''.split() + (
    _GEOMETRY + ['val_' + k for k in _VALIDATION] + _TAIL)


@contextmanager
def history(path, destination, start, resume):
    """Retain earlier observations even when recovering an older checkpoint."""
    if any(path.is_relative_to(p) for p in (destination, destination.with_name(destination.name + '.previous'))):
        raise ValueError('paired CSV must be outside the rotating checkpoint directories')
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a+' if resume else 'x+', encoding='utf-8', newline='') as stream:
        stream.seek(0)
        reader = csv.reader(stream)
        header = next(reader, None)
        # Preserve existing headers on resume. Full diagnostics still go in evaluation_json.
        columns = header if header in (_LEGACY, _PRE_DIRECTIONAL) else _COLUMNS
        writer = csv.DictWriter(stream, fieldnames=columns)
        if header is None:
            writer.writeheader()
            stream.flush()
        else:
            if header != columns:
                raise ValueError(f'unrecognized paired CSV columns at {path}')
            first = next(reader, None)
            if first is not None and first[-2] != str(destination):
                raise ValueError(f'paired CSV belongs to a different checkpoint: {path}')
            stream.seek(0, 2)

        def record(metrics):
            row = dict(metrics, checkpoint_dir=str(destination), start_step=start)
            evaluation = row.pop('evaluation', None)
            if evaluation is not None:
                row.update({'val_' + k: evaluation.get(k) for k in _VALIDATION})
                row['evaluation_json'] = json.dumps(evaluation, allow_nan=False, separators=(',', ':'))
            if columns is not _COLUMNS:
                row = {k: row.get(k) for k in columns}
            writer.writerow(row)
            stream.flush()

        yield record


def sampling(step, role, draw, count, pairs):
    if draw == count or draw % 64 == 0:
        print(f'{role} sampling step={step} draw={draw}/{count} pairs={draw*pairs:,}', flush=True)


def report_step(m, *, total_steps, ratio, source):
    step, seconds = m['step'], m['elapsed_s']
    if m['peer_microbatches']:
        print(f"HETEROGENEOUS step={step} owner_microbatches={m['owner_microbatches']} "
              f"peer_microbatches={m['peer_microbatches']} peer_tokens={m['peer_tokens']} "
              f"updated=True elapsed_s={seconds:.3f} peer_pairs={m['peer_pairs']} "
              f"peer_drain_s={m['peer_drain_s']:.3f}")
    tokens, rows, capacity = m['supervised_tokens'], m['physical_rows'], m['capacity_tokens']
    pairs = m['pairs']
    print(f"Step {step}/{total_steps}: loss={m['loss']:.4f}, lr={m['lr']:.6g}, "
          f"unembedding_lr={m['lr']*ratio:.9g} (ratio={ratio:g}), grad_norm={m['grad_norm']:.4f}, "
          f"grad_weighting=supervised_tokens, target_fill={tokens/capacity:.1%}, "
          f"supervised_total={m['supervised_total']:,}, {1/seconds:.2f} steps/sec, "
          f"step_time={seconds*1000:.1f} ms, supervised_tok/s={m['tokens_per_second']:,.0f}, "
          f"executed_tok/s={rows/seconds:,.0f}, capacity_tok/s={capacity/seconds:,.0f}")
    print(f"  JEPA: CE={m['ce']:.4f}, semantic={m['semantic_loss']:.4f}, "
          f"jepa_cost_ratio={m['jepa_cost_ratio']:g}, effective_scale={m['jepa_effective_scale']:g}, "
          f"positive_cosine={m['positive_cosine']:.4f}, {m['alignment_mode']}={m['alignment_cosine']:.4f}, "
          f"pairs/s={m['pairs_per_second']:,.1f}, "
          f"pairs_total={m['pairs_total']:,}")
    terms = (('alignment', 'directional_first', 'directional_second')
             if 'directional_first' in m else ('alignment', 'variance', 'covariance'))
    print('  JEPA losses (raw / weighted): ' + ', '.join(
        f"{k}={m[k]:.5g} / {m['weighted_'+k]:.5g}" for k in terms))
    geometry = [f'{k}={m[k]:.5g}' for k in _GEOMETRY if m.get(k) is not None]
    if geometry:
        print('  JEPA diagnostics: ' + ', '.join(geometry))
    print(f"  Sampling {source}/train: pairs={pairs:,}, supervised={tokens:,}, "
          f"A={m['tokens_a']:,}, B={m['tokens_b']:,}, mean_view={tokens/(2*pairs):.1f}, "
          f"next_shard={m['shard']}, offset={m['offset']}, sampling_s={m['sampling_s']:.3f}")
    print(f"  Execution: packed={m['packed_batches']}/{m['owner_microbatches']+m['peer_microbatches']}, "
          f"replayed={m['replay_batches']}, rows={rows:,}, FFN_rows={m['ffn_rows']:,}, "
          f"physical_fill={tokens/rows:.1%}", flush=True)
    if 'ce_final_norm_grad' in m:
        print(f"  Final RMSNorm gradients: CE={m['ce_final_norm_grad']:.5g}, "
              f"semantic={m['semantic_final_norm_grad']:.5g}, semantic/CE={m['semantic_to_ce_grad']}", flush=True)


def report_eval(step, metrics):
    line = (f"Validation step={step} JEPA: positive_cosine={metrics['positive_cosine']:.4f}, "
            f"unrelated_cosine={metrics['unrelated_cosine']:.4f}, norm={metrics['embedding_norm']:.3f}, "
            f"effective_rank={metrics['effective_rank']:.2f}, negatives={metrics['negative_count']}")
    if metrics['negative_count']:
        line += (f", discrimination={metrics['discrimination_accuracy']:.1%}, "
                 f"margin={metrics['positive_negative_margin']:.4f}")
    print(line + f" CE={metrics['ce']:.4f}, cosine_gap={metrics['cosine_gap']:.4f}", flush=True)
    centered = (f"  Centered: positive={metrics['centered_positive_cosine']:.4f}, "
                f"unrelated={metrics['centered_unrelated_cosine']:.4f}, gap={metrics['centered_cosine_gap']:.4f}")
    if metrics['negative_count']:
        centered += (f", discrimination={metrics['centered_discrimination_accuracy']:.1%}, "
                     f"margin={metrics['centered_positive_negative_margin']:.5g}")
    print(centered, flush=True)
    print(f"  Raw geometry: common_energy={metrics['common_energy']:.2%}, "
          f"directional_concentration={metrics['directional_concentration']:.5f}", flush=True)
    for label, stats in metrics.get('by_classification', {}).items():
        print(f"  {label}: n={stats['count']}, discrimination={stats['discrimination_accuracy']:.1%}, "
              f"margin={stats['positive_negative_margin']:.4f}", flush=True)
    for key in metrics:
        if key.endswith('.attention_entropy'):
            prefix = key.split('.')[0]
            print(f"  {prefix}: entropy={metrics[key]:.3f}, change={metrics[prefix+'.state_change']:.3f}, "
                  f"cosine={metrics[prefix+'.state_cosine']:.4f}, norm={metrics[prefix+'.state_norm']:.3f}", flush=True)
