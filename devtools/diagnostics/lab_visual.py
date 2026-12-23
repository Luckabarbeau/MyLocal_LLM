"""Offline presentation of saved diagnostics. No model or artifact access."""
from html import escape
from math import isfinite


_STYLE = '''
*{box-sizing:border-box}body{margin:auto;padding:3vw;max-width:1150px;color:#183349;
font:16px/1.5 system-ui,sans-serif;font-variant-numeric:tabular-nums;overflow-wrap:anywhere}
h1,h2,h3{line-height:1.2}h2{margin-top:2em;color:#165963}small,figcaption{color:#425b70}
.plots{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,430px),1fr));gap:1rem}
figure{margin:0;padding:1rem;border:1px solid #bfd3d8;border-radius:10px;min-width:0}
figure h3{margin:0 0 .5rem}svg{display:block;width:100%;fill:#087871}text{fill:#183349;font:13px system-ui}
line{stroke:#a2b7bf}line.ci{stroke:#a64d12;stroke-width:3}article{display:grid;align-items:center;
grid-template-columns:34% 1fr 27%;gap:.4em;border-bottom:1px solid #dae5e7;font-size:.87rem}
article svg{height:26px}article strong{text-align:right}aside{padding:1rem;border-left:4px solid #087871;background:#edf6f6}
section div{overflow:auto;max-height:34em}table{border-collapse:collapse}th,td{padding:.4em;text-align:right;white-space:nowrap}
th{position:sticky;top:0;background:#165963;color:white}tr:nth-child(even){background:#edf5f6}li{color:#943813}
@media print{body{padding:0;font-size:10pt}.plots{display:block}figure,article,tr{break-inside:avoid}h2,h3{break-after:avoid}
figure{margin-bottom:1em}figure>svg{max-height:55mm}section div{overflow:visible;max-height:none}
table{table-layout:fixed;width:100%;font-size:7pt}th,td{white-space:normal;padding:2px}th{position:static;color:black;background:white}}
'''

# Section, category identity (empty for a numeric axis), metrics.
_GROUPS = {
    'history': ('', 'train_loss grad_norm lr steps_per_sec'),
    'validation': ('', 'ce'), 'windows': ('', 'ce tokens_per_second grad_max'),
    'snapshots': ('', 'centroid_norm common_energy centered_pr effective_rank ce accuracy entropy logit_rms'),
    'branches': ('component', 'input_rms delta_rms output_rms delta_input_ratio residual_cosine'),
    'patching': ('component position', 'delta_ce restoration'),
    'ablations': ('component', 'delta_ce interaction_ce'), 'circuit': ('component', 'delta_ce'),
    'gradients': ('name', 'rms grad_weight_ratio'),
    'causal_summaries': ('layer position component partner arm contrast n', 'mean'),
    'causal_trials': ('component partner arm row', 'delta_ce'),
    'convolution_interventions': ('component intervention lag group', 'delta_nll logit_l2'),
    'convolution_receptive_field': ('', 'delta_nll logit_l2'),
    'convolution_frequency_response': ('', 'rms_gain'),
    'geometry_cross_layer': ('layer_a layer_b', 'cka mean_angle_deg'),
    'geometry_checkpoint': ('layer_a layer_b', 'cka rmse'),
    'geometry_channels': ('layer channel', 'energy_share'),
    'geometry_principal_angles': ('comparison layer_a layer_b index', 'angle_deg'),
    'meaning_scores': ('task source layer comparisons', 'accuracy mean_margin'),
    'mechanisms_sae': ('steps width', 'objective'),
    'mechanisms_interventions': ('intervention', 'delta_ce'),
    'mechanisms_attribution': ('family component', 'discovery_estimate exact_delta_ce absolute_error'),
    'mechanisms_circuit': ('family components', 'joint_delta_ce complement_delta_ce interaction_ce'),
    'sensitivity_step_sweep': ('direction step', 'relative_error absolute_error'),
    'sensitivity_directional_derivatives': ('direction', 'analytical projected_jvp jvp_norm'),
    'sensitivity_propagation': ('direction token', 'gain linearization_error'),
    'sensitivity_jacobian': ('', 'sigma residual'),
    'tensors': ('name', 'rms maximum nonfinite relative_change spectral_pr'),
    'trajectory': ('', 'rms mean std'),
}
_AXIS = {'trajectory': 'token', 'windows': 'last', 'sensitivity_jacobian': 'iteration',
         'convolution_frequency_response': 'cycles_per_token', 'convolution_receptive_field': 'lag'}


def _text(value):
    return escape(str(value))


def _number(value):
    return type(value) in (float, int) and isfinite(value)


def _fmt(value):
    if not _number(value):
        return 'missing'
    return str(value) if isinstance(value, int) else f'{value:.6g}'


def _label(key):
    return _text(key.replace('_', ' '))


def _scale(value, low, high):
    return (value-low)/(high-low) if high != low else .5


def _scatter(rows, axis, metric, title):
    points = [(r.get(axis), r.get(metric)) for r in rows if r.get('supported') is not False
              and _number(r.get(axis)) and _number(r.get(metric))]
    if not points:
        return '<p>No usable measurements (missing or unsupported).</p>'
    xs, ys = zip(*points)
    a, b, lo, hi = min(xs), max(xs), min(ys), max(ys)
    parts = [f'<svg role="img" viewBox="0 0 460 205"><title>{title} by {_label(axis)}</title>']
    for value in sorted({lo, hi}):
        y = 155 - 135*_scale(value, lo, hi)
        parts.append(f'<line x1="100" x2="445" y1="{y}" y2="{y}"/>'
                     f'<text x="96" y="{y+4}" text-anchor="end">{_fmt(value)}</text>')
    for value in sorted({a, b}):
        x = 110 + 324*_scale(value, a, b)
        anchor = 'end' if value == b and a != b else 'middle'
        parts.append(f'<text x="{x}" y="178" text-anchor="{anchor}">{_fmt(value)}</text>')
    parts.append(f'<text x="270" y="199" text-anchor="middle">{_label(axis)}</text>')
    for x, y in points:
        parts.append(f'<circle cx="{110+324*_scale(x,a,b):.2f}" cy="{155-135*_scale(y,lo,hi):.2f}" r="2.6">'
                     f'<title>{_label(axis)} {_fmt(x)}: {_fmt(y)}</title></circle>')
    parts.append(f'</svg><small>{len(points)} observations · {len(rows)-len(points)} missing or unsupported</small>')
    return ''.join(parts)


def _categories(rows, keys, metric, title, intervals, limit=16):
    shown = rows if limit is None else rows[:limit]
    fields = [metric, 'ci_low', 'ci_high'] if intervals else [metric]
    values = [r.get(k) for r in shown for k in fields if _number(r.get(k))]
    low, high = min([0, *values]), max([0, *values])

    def x(v):
        return 6 + 188*_scale(v, low, high)

    parts = [f'<small>Scale {_fmt(low)} to {_fmt(high)} · first {len(shown)} of {len(rows)} in report order</small>']
    if intervals:
        parts.append('<p>Orange: 95% bootstrap CI over recipient rows, not independent runs. No CI for n=1.</p>')
    for i, row in enumerate(shown, 1):
        label = ' · '.join(f'{_label(k)}: {_text(row[k])}' for k in keys.split() if row.get(k) is not None) or f'Row {i}'
        v = row.get(metric)
        parts.append(f'<article><span>{label}</span><svg role="img" viewBox="0 0 200 24">'
                     f'<title>{title} · {label}: {_fmt(v)}</title><line x1="6" x2="194" y1="12" y2="12"/>'
                     f'<line x1="{x(0)}" x2="{x(0)}" y1="2" y2="22"/>')
        ci = ''
        if intervals:
            a, b = row.get('ci_low'), row.get('ci_high')
            ci = '<br>CI unavailable'
            if _number(v) and _number(a) and _number(b) and a <= b:
                parts.append(f'<line class="ci" x1="{x(a)}" x2="{x(b)}" y1="12" y2="12"/>')
                ci = f'<br>CI [{_fmt(a)}, {_fmt(b)}]'
        if _number(v):
            parts.append(f'<circle cx="{x(v)}" cy="12" r="5"/>')
        parts.append(f'</svg><strong>{_fmt(v)}{ci}</strong></article>')
    return ''.join(parts)


def render(report: dict) -> str:
    from .lab_notes import note

    kind = report.get('kind', 'snapshot')
    stream = kind == 'lab_stream'
    title = 'Model health · ' + _label(kind)
    page = [f'<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" '
            f'content="width=device-width, initial-scale=1"><title>{title}</title><style>{_STYLE}</style></head>'
            f'<body><h1>{title}</h1>']
    for key in ('study', 'checkpoint', 'step', 'point', 'shape', 'dtype', 'chunks'):
        if key in report:
            page.append(f'<p><b>{_label(key)}</b>: {_text(report[key])}</p>')
    page.append('<aside>Dots are recorded observations. Missing or unsupported values are not zero. '
                'Scales vary by panel. Positive Δ CE (delta ce) means higher cross-entropy versus the stated '
                'reference. Probe effects are input-specific; descriptive differences are not significance tests.</aside>')
    if stream:
        stats = report.get('stats') or {}
        page.append('<h2>Stream statistics</h2><p>Across scalar activations, not per-token estimates. '
                    'Standard deviation measures spread, not a confidence interval.</p>')
        page.append(' · '.join(f'<b>{k}</b>: {_fmt(stats.get(k))}' for k in ('count','min','mean','max','std','rms')))
        page.append(f'<p>{_text(note("statistics"))}</p>')
        if report.get('sample'):
            page.append('<h2>Input sample</h2><p>Hidden states do not measure retrieval accuracy.</p>')
            for key, value in report['sample'].items():
                page.append(f'<p><b>{_text(_label(key))}</b>: {_text(value)}</p>')
        if not report.get('trajectory'):
            page.append('<p>No token trajectory recorded. Aggregate statistics cannot recover token order.</p>')
    elif kind == 'snapshot' and not report.get('prediction') and not report.get('study') and not report.get('branches'):
        page.append('<p>Weights only: parameter scale and vocabulary geometry do not measure predictive quality.</p>')
    for row in report.get('meaning_jepa') or []:
        page.append(f'<p>JEPA: {_text(row.get("status"))} {_text(row.get("reason", ""))}</p>')
    groups = dict(_GROUPS)
    for scope in ('token', 'group'):
        name = f'convolution_{scope}_lag_heatmap'
        if report.get(name):
            groups[name] = ('component', ' '.join(k for k in report[name][0] if k.startswith('lag_')))
    for section, (keys, metrics) in groups.items():
        if stream != (section == 'trajectory') or section not in report:
            continue
        rows = report[section] or []
        page.append(f'<h2>{_label(section)}</h2>')
        if not rows:
            page.append('<p>No samples</p>')
            continue
        page.append('<div class="plots">')
        for metric in metrics.split():
            if not any(metric in row for row in rows):
                continue
            label = _label(metric)
            heading = f'{_label(section)} · {label}'
            plot = (_categories(rows, keys, metric, heading, section == 'causal_summaries',
                                limit=None if section == 'convolution_token_lag_heatmap' else 16) if keys else
                    _scatter(rows, _AXIS.get(section, 'step'), metric, heading))
            page.append(f'<figure><h3>{label}</h3>{plot}<figcaption>{_text(note(section, metric))}</figcaption></figure>')
        page.append('</div>')
    if not stream:
        from .model_health import detail_tables
        page.append(f'<section><h2>Detailed measurements</h2>{detail_tables(report)}</section>')
    return '\n'.join(page + ['</body></html>'])
