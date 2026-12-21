"""Compare health reports from one declared lineage without opening weights."""
import json
from pathlib import Path


# Only compare measurements whose identity is stable across reports.
FIELDS = {
    'branches': ('component', ('delta_input_ratio', 'residual_cosine', 'token_rms_p99', 'output_rms')),
    'heads': ('component', ('entropy', 'effective_keys', 'mean_distance', 'first_eligible_mass', 'context_rms')),
    'feed_forward': ('component', ('activation_rms', 'neuron_pr', 'top_1pct_energy', 'below_1pct_layer_rms')),
    'convolution': ('component', ('gate_rms', 'saturated')),
    'ablations': ('component', ('delta_ce', 'top1_changed', 'interaction_ce')),
    'gradients': ('name', ('rms', 'grad_weight_ratio', 'grad_weight_cosine')),
    'tensors': ('name', ('rms', 'maximum', 'spectral_pr')),
}


def _measurements(report):
    values = {}
    for group, (identifier, fields) in FIELDS.items():
        for row in report.get(group, []):
            name = row[identifier]
            if group == 'convolution':
                name += f'.lag_{row["lag"]}'
            for field in fields:
                if row.get(field) is not None:
                    values[group, name, field] = row[field]
    return values


def timeline(paths):
    if len(paths) < 2:
        raise ValueError('provide at least two snapshot reports, oldest first')
    flags, series, changes = [], [], []
    previous = None
    for path in paths:
        r = json.loads(Path(path).read_text(encoding='utf-8'))
        if r.get('schema') != 1 or r.get('kind') != 'snapshot' or not isinstance(r.get('step'), int):
            raise ValueError('expected schema 1 snapshot reports with integer steps')
        step = r['step']
        pred = r.get('prediction', {})
        identity = (r['architecture'], r['tokenizer_sha256'], pred.get('token_sha256'), pred.get('shape'),
                    {row['name']: row['shape'] for row in r['tensors']})
        values = _measurements(r)
        if previous is not None:
            if step <= previous:
                raise ValueError('steps must increase; do not cross a reset or fork')
            if reference != identity:
                raise ValueError('architecture, tensor inventory, tokenizer or probe mismatch')
            if values.keys() != earlier.keys():
                flags.append(f'{step}: metric coverage changed; only shared measurements compared')
            for group, name, metric in sorted(values.keys() & earlier.keys()):
                key = group, name, metric
                a, b = earlier[key], values[key]
                changes.append(dict(start=previous, end=step, section=group, component=name,
                                    metric=metric, before=a, after=b, delta=b-a))
        else:
            reference = identity
        flags.extend(f'{step}: {msg}' for msg in r['flags'])
        series.append(dict(step=step, tokens=r.get('supervised_tokens'),
                           **r.get('vocabulary', {}),
                           **{k: pred[k] for k in ('ce', 'accuracy', 'entropy', 'logit_rms') if k in pred},
                           report=str(Path(path).resolve())))
        previous, earlier = step, values
    # Rank changes only within like units and windows, never across unrelated quantities.
    changes.sort(key=lambda row: (-row['end'], row['section'], row['metric'], -abs(row['delta'])))
    return dict(kind='timeline', architecture=reference[0], tokenizer_sha256=reference[1],
                token_sha256=reference[2], flags=flags, snapshots=series, changes=changes)
