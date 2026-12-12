#!/usr/bin/python3
"""Plot the Model B attention-evolution JSON artifacts (CPU only).

Run with /usr/bin/python3 and a directory containing the six study JSON files.
SVGs default to STUDY/plots; use --output-dir to choose another location.
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import colors, ticker


PROJECTIONS = 'QKVO'
COMPRESSED = (*[f'global_{p}' for p in PROJECTIONS], 'pool_score', 'pool_position')
OTHER = (*[f'token_{p}' for p in PROJECTIONS], 'ffn_gate', 'ffn_up', 'ffn_down',
         'norm_attn', 'norm_ffn', 'norm_final', 'embedding_tied')
POPULATIONS = COMPRESSED + OTHER
PALETTE = ('#0072b2', '#d55e00', '#00845f', '#a54b88', '#7461ac', '#94632b',
           '#427f95', '#a33d43', '#626a20', '#525c67')
MARKERS = ('o', 's', '^', 'D', 'v', 'P', 'X', '<', '>', 'h')
BILLION = 1_000_000_000
RELATIVE = 'Relative change (%)'
RATE = 'Relative change (% per billion supervised tokens)'
NO_DATA = 'No available observations'


def number(value, scale=1):
    if value is None or not np.isfinite(value):
        return np.nan
    return scale * value


def group(records, *fields):
    result = defaultdict(list)
    for record in records:
        result[tuple(record.get(field) for field in fields)].append(record)
    return result


def values(records, field, scale=1):
    result = np.array([number(record.get(field), scale) for record in records])
    return result[np.isfinite(result)]


def median(sample):
    return np.median(sample) if len(sample) else np.nan


def upper_bound(samples, fallback=1):
    return max((np.max(s) for s in samples if len(s)), default=0) or fallback


def style(index):
    return dict(color=PALETTE[index % len(PALETTE)], marker=MARKERS[index % len(MARKERS)])


def legend(ax, **kwargs):
    if ax.get_legend_handles_labels()[0]:
        ax.legend(**kwargs)


def no_data(ax):
    ax.text(.5, .5, NO_DATA, transform=ax.transAxes, ha='center', va='center', color='0.4')


def title(fig, heading, detail):
    fig.suptitle(f'{heading}\n{detail}', linespacing=1.55)


def interval_label(interval, *, tokens=False):
    label = f"{interval['from']} → {interval['to']}"
    added = number(interval.get('added_supervised_tokens'), 1 / BILLION)
    if tokens and np.isfinite(added):
        label += f' ({added:.3g}B)'
    return label


def interval_legend(ax, intervals):
    handles = [plt.Line2D([], [], **style(i), ls='none', label=interval_label(r, tokens=True))
               for i, r in enumerate(intervals.values())]
    if handles:
        ax.legend(handles=handles, loc='best', ncol=min(3, len(handles)))


def trajectory(intervals):
    anchored = [r for r in intervals.values() if r['from'] == 'A'
                and np.isfinite(number(r.get('added_supervised_tokens')))]
    anchored.sort(key=lambda r: r['added_supervised_tokens'])
    x = [r['added_supervised_tokens'] / BILLION for r in anchored]
    fig, axes = plt.subplots(2, 2, figsize=(12, 7), sharex=True, sharey=True, layout='constrained')
    title(fig, 'Model B | Pooled tensor displacement from A',
          'Points are saved checkpoints; lines guide the eye between observations.')
    families = (('Compressed history and pooling', COMPRESSED), ('Token attention', OTHER[:4]),
                ('Feed-forward', OTHER[4:7]), ('Normalization and embedding', OTHER[7:]))
    for ax, (name, populations) in zip(axes.flat, families):
        ax.set_title(name)
        for i, pop in enumerate(populations):
            y = [number((r['populations'].get(pop) or {}).get('pooled_relative'), 100) for r in anchored]
            if np.any(np.isfinite(y)):
                ax.plot(x, y, label=pop, **style(i))
        if not ax.lines:
            no_data(ax)
        legend(ax, ncol=2)
    axes[0, 0].set_ylim(bottom=0)
    fig.supxlabel('Added supervised tokens since A (billions)')
    fig.supylabel('Pooled relative change (%)')
    return fig


def population_comparison(intervals):
    metrics = (('Pooled relative change (%)', 'pooled_relative', False),
               ('Median tensor relative change (%)', 'median', True),
               ('Pooled change (% per billion tokens)', 'pooled_relative_per_billion', False))
    fig, axes = plt.subplots(1, 3, figsize=(15, 8), sharey=True, layout='constrained')
    title(fig, 'Model B | Population displacement across intervals',
          'Points use the reported population statistics; legend gives interval exposure.')
    y = np.arange(len(POPULATIONS))
    offsets = np.linspace(-.32, .32, len(intervals)) if len(intervals) > 1 else [0]
    for ax, (label, field, nested) in zip(axes, metrics):
        any_data = False
        for i, (offset, interval) in enumerate(zip(offsets, intervals.values())):
            stats = [(interval['populations'].get(p) or {}) for p in POPULATIONS]
            if nested:
                stats = [(s.get('relative_change') or {}) for s in stats]
            x = np.array([number(s.get(field), 100) for s in stats])
            if np.any(np.isfinite(x)):
                ax.plot(x, y + offset, ls='none', **style(i))
                any_data = True
        if not any_data:
            no_data(ax)
        ax.set_yticks(y, POPULATIONS)
        ax.set_xlabel(label)
        ax.set_xlim(left=0)
        ax.grid(axis='y', alpha=.2)
    axes[0].invert_yaxis()
    interval_legend(axes[-1], intervals)
    return fig


def depth_matrix(records, rows, row_key, layers, field, scale):
    cells = defaultdict(list)
    for record in records:
        layer = record.get('layer')
        value = number(record.get(field), scale)
        if layer is not None and np.isfinite(value):
            cells[row_key(record), layer].append(value)
    return np.array([[median(cells[row, layer]) for layer in layers] for row in rows])


def heatmap(ax, matrix, rows, layers, norm, cmap):
    # pcolormesh leaves cells as SVG geometry rather than embedding a raster image.
    ax.pcolormesh(np.arange(layers[0] - .5, layers[-1] + 1.5), np.arange(len(rows) + 1) - .5,
                  np.ma.masked_invalid(matrix), norm=norm, cmap=cmap, edgecolors='none')
    ax.set_yticks(range(len(rows)), rows)
    ax.invert_yaxis()
    ax.xaxis.set_major_locator(ticker.MaxNLocator(nbins=10, integer=True))
    ax.set_facecolor('#e1e4e8')
    ax.grid(False)
    if not np.any(np.isfinite(matrix)):
        no_data(ax)


def vector_colorbar(fig, axes, norm, cmap, label):
    bar = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=axes, label=label)
    bar.solids.set_rasterized(False)


def weight_heatmaps(tensors, intervals, layers):
    by_interval = group(tensors, 'interval')
    interval_keys = list(intervals) or [None]
    rows = [p for p in POPULATIONS if any(r.get('population') == p and r.get('layer') is not None
                                          for r in tensors)] or list(POPULATIONS)
    fig, axes = plt.subplots(2, len(interval_keys), figsize=(max(7, 3.65 * len(interval_keys)), 8.3),
                             squeeze=False, layout='constrained')
    title(fig, 'Model B | Tensor displacement by layer',
          'Cells show within-layer population medians; gray = missing or not layer-indexed.')
    for ax_row, (field, unit) in enumerate((('relative_change', RELATIVE), ('relative_per_billion', RATE))):
        matrices = [depth_matrix(by_interval[key,], rows, lambda r: r.get('population'), layers, field, 100)
                    for key in interval_keys]
        norm = colors.Normalize(0, upper_bound(m[np.isfinite(m)] for m in matrices))
        for col, (ax, key, matrix) in enumerate(zip(axes[ax_row], interval_keys, matrices)):
            heatmap(ax, matrix, rows, layers, norm, 'viridis')
            if col:
                ax.tick_params(labelleft=False)
            if not ax_row and key is not None:
                ax.set_title(interval_label(intervals[key], tokens=True))
        vector_colorbar(fig, axes[ax_row], norm, 'viridis', unit)
    fig.supxlabel('Layer index (as recorded)')
    return fig


def direction_heatmaps(tensors, heads, late_key, late_label, layers):
    tr = [r for r in tensors if late_key is not None and r['interval'] == late_key]
    hr = [r for r in heads if late_key is not None and r['interval'] == late_key]
    populations = [p for p in POPULATIONS if any(r.get('population') == p and r.get('layer') is not None
                                                for r in tr)] or list(POPULATIONS)
    head_rows = sorted({(r['pattern'], r['projection']) for r in hr if r.get('pattern') is not None})
    fig, axes = plt.subplots(2, 1, figsize=(11, max(7, .23 * (len(populations) + len(head_rows)) + 3)),
                             layout='constrained')
    title(fig, f'Model B | Update direction · {late_label}',
          'Recorded direction cosine; cells show medians, gray = undefined or missing.')
    norm = colors.TwoSlopeNorm(vmin=-1, vcenter=0, vmax=1)
    for ax, heading, records, rows, row_key, labels in (
        (axes[0], 'By tensor population', tr, populations, lambda r: r.get('population'), populations),
        (axes[1], 'By head pattern and projection', hr, head_rows or [None],
         lambda r: (r.get('pattern'), r.get('projection')), [f'{p} / {q}' for p, q in head_rows] or ['Heads']),
    ):
        ax.set_title(heading)
        matrix = depth_matrix(records, rows, row_key, layers, 'direction_cosine', 1)
        heatmap(ax, matrix, labels, layers, norm, 'RdBu_r')
    vector_colorbar(fig, axes, norm, 'RdBu_r', 'Update direction cosine')
    fig.supxlabel('Layer index (as recorded)')
    return fig


def histograms(tensors, intervals, populations, heading, bins):
    by_population = group(tensors, 'population', 'interval')
    nrows = (len(populations) + 2) // 3
    fig, axes = plt.subplots(nrows, 3, figsize=(12, 2.45 * nrows + 1), sharex=True, sharey=True,
                             layout='constrained')
    title(fig, heading, 'One observation per tensor record; common bins and fraction scale across both figures.')
    for ax, pop in zip(axes.flat, populations):
        ax.set_title(pop)
        for i, (key, interval) in enumerate(intervals.items()):
            sample = values(by_population[pop, key], 'relative_change', 100)
            if len(sample):
                counts, _ = np.histogram(sample, bins=bins)
                label = f'{interval_label(interval)} · n={len(sample)}'
                ax.stairs(counts / len(sample), bins, label=label, color=style(i)['color'], linewidth=1.4)
        if not ax.patches:
            no_data(ax)
        legend(ax, fontsize=7)
        ax.set(xlim=(bins[0], bins[-1]), ylim=(0, 1.05))
    fig.supxlabel(RELATIVE)
    fig.supylabel('Fraction of tensors in bin')
    return fig


def quartiles(ax, x, sample, index):
    if len(sample):
        lo, mid, hi = np.percentile(sample, [25, 50, 75])
        ax.errorbar(x, mid, yerr=[[mid - lo], [hi - mid]], ls='none', capsize=2.5, **style(index))


def offsets_for(patterns):
    return np.linspace(-.32, .32, len(patterns)) if len(patterns) > 1 else [0]


def pattern_legend(ax, patterns):
    handles = [plt.Line2D([], [], ls='none', **style(i), label=str(p)) for i, p in enumerate(patterns)]
    if handles:
        ax.legend(handles=handles, loc='best', fontsize=8)


def head_comparison(heads, intervals, late_key, late_label):
    by_pattern = group(heads, 'projection', 'interval', 'pattern')
    patterns = sorted({r['pattern'] for r in heads if r.get('pattern') is not None})
    offsets = offsets_for(patterns)
    metrics = (('relative_change', RELATIVE, 100), ('relative_per_billion', RATE, 100),
               ('boot_reversal', f'Boot reversal · {late_label}', 1))
    fig, axes = plt.subplots(3, 4, figsize=(15, 9), sharey='row', layout='constrained')
    title(fig, 'Model B | Per-head projection changes by attention pattern',
          'Points = median; bars = interquartile range across layer/head records. Undefined values omitted.')
    interval_keys = list(intervals)
    for row, (field, label, scale) in enumerate(metrics):
        for col, proj in enumerate(PROJECTIONS):
            ax = axes[row, col]
            if row == 0:
                ax.set_title(proj)
            if col == 0:
                ax.set_ylabel('Relative change\n(% per billion tokens)' if field == 'relative_per_billion' else label)
            if field == 'boot_reversal':
                for i, pattern in enumerate(patterns):
                    quartiles(ax, i, values(by_pattern[proj, late_key, pattern], field, scale), i)
                ax.set_xticks([])
                ax.set_xlabel('Patterns (see legend)')
                if not ax.containers:
                    no_data(ax)
                ax.axhline(0, color='0.45', lw=.8, ls=':')
            else:
                for j, key in enumerate(interval_keys):
                    for i, (pattern, offset) in enumerate(zip(patterns, offsets)):
                        quartiles(ax, j + offset, values(by_pattern[proj, key, pattern], field, scale), i)
                ax.set_xticks(range(len(interval_keys)), [interval_label(r) for r in intervals.values()],
                              rotation=30, ha='right')
                ax.set_xlim(-.5, max(len(interval_keys) - .5, .5))
                if not ax.containers:
                    no_data(ax)
        if field != 'boot_reversal':
            axes[row, 0].set_ylim(bottom=0)
    pattern_legend(axes[0, -1], patterns)
    return fig


def operator_comparison(operators, intervals, late_key, late_label):
    kinds = ('token_qk', 'token_vo', 'global_qk', 'global_vo')
    fields = ('relative_change', 'left_only_relative', 'right_only_relative', 'interaction_relative')
    by_pattern = group(operators, 'operator', 'interval', 'pattern')
    patterns = sorted({r['pattern'] for r in operators if r.get('pattern') is not None})
    offsets = offsets_for(patterns)
    keys = list(intervals)
    fig, axes = plt.subplots(len(keys) + 1, 4, figsize=(15, 2.05 * (len(keys) + 1) + 1),
                             squeeze=False, layout='constrained')
    title(fig, 'Model B | QK and VO weight-space operators',
          'Median and interquartile range by pattern; component norms are not additive.')
    decomposition_axes = list(axes[:-1].flat)
    for ax in decomposition_axes[1:]:
        ax.sharey(decomposition_axes[0])
        if ax not in axes[:, 0]:
            ax.tick_params(labelleft=False)
    for col, kind in enumerate(kinds):
        axes[0, col].set_title(kind)
        terms = ('Total', 'Q only', 'K only', 'Interaction') if kind.endswith('qk') else (
            'Total', 'V only', 'O only', 'Interaction')
        for row, key in enumerate(keys):
            ax = axes[row, col]
            for i, (pattern, offset) in enumerate(zip(patterns, offsets)):
                records = by_pattern[kind, key, pattern]
                for j, field in enumerate(fields):
                    quartiles(ax, j + offset, values(records, field, 100), i)
            ax.set_xticks(range(len(terms)), terms if row == len(keys) - 1 else [])
            ax.set_xlim(-.5, len(terms) - .5)
            if col == 0:
                ax.set_ylabel(f'{interval_label(intervals[key])}\nRelative change (%)')
            if not ax.containers:
                no_data(ax)
        ax = axes[-1, col]
        if col:
            ax.sharey(axes[-1, 0])
            ax.tick_params(labelleft=False)
        for i, pattern in enumerate(patterns):
            quartiles(ax, i, values(by_pattern[kind, late_key, pattern], 'boot_reversal'), i)
        ax.set_xticks([])
        ax.set_xlabel('Patterns (see legend)')
        if col == 0:
            ax.set_ylabel(f'{late_label}\nBoot reversal')
        if not ax.containers:
            no_data(ax)
        ax.axhline(0, color='0.45', lw=.8, ls=':')
    if decomposition_axes:
        decomposition_axes[0].set_ylim(bottom=0)
    pattern_legend(axes[0, -1], patterns)
    return fig


def kv_specialization(checkpoints, kv):
    kv_checkpoints = kv['checkpoints']
    baseline = number((checkpoints.get('A') or {}).get('supervised_tokens'))
    timeline = sorted((meta['supervised_tokens'], label) for label, meta in checkpoints.items()
                      if meta and np.isfinite(number(meta.get('supervised_tokens'))))
    # Keep gaps in a series if a known checkpoint has no KV measurements.
    x = [(tokens - baseline) / BILLION for tokens, _ in timeline]
    measurements = defaultdict(list)
    for _, label in timeline:
        for record in kv_checkpoints.get(label) or []:
            proj = record['projection']
            for pair in record['sibling_pairs']:
                measurements[label, proj, 'divergence', 'all'].append(pair.get('divergence'))
                full = (pair.get('subspaces') or {}).get('full') or {}
                measurements[label, proj, 'overlap', 'all'].append(full.get('overlap'))
            for collective in record['collective']:
                cohort = 'group 0' if collective['legacy_group'] == 0 else 'groups 1–3'
                current = collective['current'] or {}
                for field in ('effective_rank', 'energy_outside_leading_64'):
                    measurements[label, proj, field, cohort].append(current.get(field))
            independence = record.get('independence') or {}
            for field in ('full_energy', 'leading64_energy'):
                measurements[label, proj, field, 'all'].append(independence.get(field))
    specs = (('divergence', 'Sibling divergence (%)', 100, False),
             ('overlap', 'Full sibling subspace overlap', 1, False),
             ('effective_rank', 'Collective effective rank', 1, True),
             ('energy_outside_leading_64', 'Collective energy outside leading 64 (%)', 100, True),
             ('full_energy', 'Sparse independence · full energy (%)', 100, False),
             ('leading64_energy', 'Sparse independence · leading-64 energy (%)', 100, False))
    fig, axes = plt.subplots(2, 3, figsize=(14, 7), sharex=True, layout='constrained')
    title(fig, 'Model B | KV specialization in weight space',
          'Medians over available sibling pairs, layer/groups, or sparse layers, as applicable.')
    axes[1, 2].sharey(axes[1, 1])
    for ax, (field, label, scale, split) in zip(axes.flat, specs):
        ax.set_title(label)
        for i, proj in enumerate('KV'):
            for j, cohort in enumerate(('group 0', 'groups 1–3') if split else ('all',)):
                y = [median(values([{field: v} for v in measurements[cp, proj, field, cohort]], field, scale))
                     for _, cp in timeline]
                if np.any(np.isfinite(x) & np.isfinite(y)):
                    ax.plot(x, y, ls='--' if j else '-', label=f'{proj} · {cohort}' if split else proj, **style(i))
        if not ax.lines:
            no_data(ax)
        legend(ax, ncol=2)
    for ax, (field, *_) in zip(axes.flat, specs):
        if field not in ('overlap', 'leading64_energy'):
            ax.set_ylim(bottom=0)
    fig.supxlabel('Added supervised tokens since A (billions)')
    return fig


def learning_telemetry(telemetry, checkpoints, kv):
    windows = sorted((r for r in telemetry.get('windows',[]) if r['window_steps']==50),
                     key=lambda r: r['end_step'])
    baseline = number(checkpoints.get('C',{}).get('supervised_tokens'))
    def xpos(row):
        return (number(row.get('supervised_tokens'))-baseline)/BILLION
    fig, axes = plt.subplots(3, 1, figsize=(11, 8), sharex=True, layout='constrained')
    title(fig, 'Model B | Recovery and structure', '50-update training windows; structural points only at measured checkpoints.')
    for i, (field, label) in enumerate((('source_adjusted_ce', 'Fixed-source CE'),
                                        ('source_adjusted_ce_without_algorithmic', 'Without algorithmic sources'),
                                        ('train_ce', 'Raw training CE'))):
        axes[0].plot([xpos(r) for r in windows],[number(r.get(field)) for r in windows],
                     label=label,markersize=3,**style(i))
    heldout = telemetry.get('fixed_population_ce',{}).get('series',{}).get('mixed',{}).get('points',[])
    axes[1].plot([xpos(r) for r in heldout],[number(r.get('ce')) for r in heldout],**style(3),label='Held-out fixed mixed CE')
    for i,proj in enumerate('KV'):
        structural = [label for label in ('C','D','E') if label in checkpoints and label in kv.get('summary',{})]
        axes[2].plot([xpos(checkpoints[label]) for label in structural],
            [number(kv['summary'][label][proj]['all']['sibling_divergence']['median'],100) for label in structural],
            linestyle='none',**style(i),label=proj+' sibling divergence')
    for ax, label in zip(axes,('Train CE (nats/target)','Held-out CE (nats/target)','Sibling divergence (%)')):
        ax.set_ylabel(label)
        legend(ax)
    axes[-1].set_xlabel('Added supervised tokens since bootcamp handoff (billions)')
    return fig


def head_trajectory(intervals, checkpoints):
    anchored = sorted([v for v in intervals.values() if v['from']=='A'],key=lambda v:v['added_supervised_tokens'])
    x = [v['added_supervised_tokens']/BILLION for v in anchored]
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.5),sharex=True,layout='constrained')
    title(fig, 'Model B | Token-head and operator trajectories',
          'Relative to A (duplicated legacy K/V); points are checkpoint measurements.')
    for col, pattern in enumerate(('sparse_history','extended_local','short_local')):
        axes[0,col].set_title(pattern.replace('_',' '))
        for row,pop,keys in ((0,'head_populations',('token_Q','token_K','token_V','token_O')),
                             (1,'operator_populations',('token_qk','token_vo'))):
            ax = axes[row,col]
            for i,k in enumerate(keys):
                vals = [number(v.get(pop,{}).get(k+'/'+pattern,{}).get('relative_change',{}).get('median'),100) for v in anchored]
                ax.plot(x,vals,markersize=3,label=k.removeprefix('token_').upper(),**style(i))
            for label in ('B','C','E'):
                if label in checkpoints and 'A' in checkpoints:
                    ax.axvline((checkpoints[label]['supervised_tokens']-checkpoints['A']['supervised_tokens'])/BILLION,
                               color='0.65',lw=.65,ls=':')
            ax.set_ylim(bottom=0)
            legend(ax)
    for row, name in enumerate(('Head drift (%)','Operator drift (%)')):
        axes[row,0].set_ylabel(name)
        for other in axes[row,1:]:
            other.sharey(axes[row,0])
    fig.supxlabel('Added supervised tokens since A (billions)')
    return fig


def sparse_layers(kv):
    fig, axes = plt.subplots(2, 2,figsize=(11, 6.5),sharex=True,sharey=True,layout='constrained')
    title(fig,'Model B | Sparse-head independence by layer',
          'Energy outside the span of Q1’s three former siblings; no sparse measurement in layers 0–1 or 18–19.')
    for row,proj in enumerate('KV'):
        for col,(field,label) in enumerate((('full_energy','Full numerical rank'),('leading64_energy','Leading 64 directions'))):
            ax=axes[row,col]
            for i,stage in enumerate(('A','B','C','E')):
                records=[r for r in kv['checkpoints'].get(stage,[]) if r['projection']==proj and r['independence']]
                if records:
                    ax.plot([r['layer'] for r in records],[number(r['independence'][field],100) for r in records],
                            lw=1,markersize=3,label=stage,**style(i))
            if row==0:
                ax.set_title(label)
            if col==0:
                ax.set_ylabel(f'{proj} independent energy (%)')
            ax.set_xticks(range(0,20,2)); ax.set_ylim(0,100); legend(ax,ncol=2)
    fig.supxlabel('Zero-based layer')
    return fig


def save(fig, out, filename):
    try:
        fig.savefig(out / filename, metadata={'Date': None})
    finally:
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('study', type=Path, help='directory containing the study JSON artifacts')
    parser.add_argument('--output-dir', type=Path, help='destination (default: STUDY/plots)')
    args = parser.parse_args()
    inputs = ('summary', 'tensors', 'heads', 'operators', 'kv_specialization', 'telemetry')
    try:
        summary, tensors, heads, operators, kv, telemetry = (
            json.loads((args.study / f'{name}.json').read_text(encoding='utf-8')) for name in inputs)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    checkpoints = {label: meta for label, meta in summary['checkpoints'].items()
                   if meta and np.isfinite(number(meta.get('step')))}
    intervals = dict(sorted(((key, r) for key, r in summary['intervals'].items()
                             if r and r['from'] in checkpoints and r['to'] in checkpoints),
                            key=lambda item: (checkpoints[item[1]['to']]['step'],
                                              -checkpoints[item[1]['from']]['step'], item[0])))
    late_key = next((k for k, r in intervals.items() if (r['from'], r['to']) == ('C', 'E')), None)
    late_label = interval_label(intervals[late_key]) if late_key is not None else 'C → E unavailable'
    tensors, heads, operators = ([r for r in records if r['interval'] in intervals]
                                 for records in (tensors, heads, operators))
    layer_ids = [r['layer'] for r in (*tensors, *heads) if r.get('layer') is not None and r['layer'] >= 0]
    layers = range(min(layer_ids), max(layer_ids) + 1) if layer_ids else range(1)
    hist_samples = values([r for r in tensors if r['population'] in POPULATIONS], 'relative_change', 100)
    bins = np.linspace(min(0, np.min(hist_samples)) if len(hist_samples) else 0,
                       max(0, np.max(hist_samples)) or 1 if len(hist_samples) else 1, 31)
    primary = {k:intervals[k] for k in ('A_B','B_C','C_D','C_E','D_E','A_E','B_E') if k in intervals}
    primary = primary or intervals
    ordinary_recovery = {k:intervals[k] for k in ('A_B','C_E') if k in intervals} or primary

    out = args.output_dir or args.study / 'plots'
    out.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({'svg.fonttype': 'none', 'svg.hashsalt': 'model-b-attention-evolution',
                         'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True,
                         'axes.axisbelow': True, 'grid.alpha': .22, 'font.size': 9, 'legend.frameon': False}):
        save(trajectory(intervals), out, '01-population-trajectory.svg')
        save(population_comparison(ordinary_recovery), out, '02-population-intervals.svg')
        save(weight_heatmaps(tensors, ordinary_recovery, layers), out, '03-layer-weight-change.svg')
        save(direction_heatmaps(tensors, heads, late_key, late_label, layers), out, '04-layer-update-direction.svg')
        save(histograms(tensors, ordinary_recovery, COMPRESSED, 'Model B | Compressed-history tensor change', bins),
             out, '05-compressed-history-histograms.svg')
        save(histograms(tensors, ordinary_recovery, OTHER, 'Model B | Other tensor change', bins),
             out, '06-other-tensor-histograms.svg')
        save(head_comparison(heads, primary, late_key, late_label), out, '07-head-patterns.svg')
        save(operator_comparison(operators, primary, late_key, late_label), out, '08-operator-decomposition.svg')
        save(kv_specialization(checkpoints, kv), out, '09-kv-specialization.svg')
        save(learning_telemetry(telemetry, checkpoints, kv), out, '10-learning-telemetry.svg')
        save(head_trajectory(intervals, checkpoints), out, '11-token-head-operator-trajectory.svg')
        save(sparse_layers(kv), out, '12-sparse-independence-by-layer.svg')
    print(f'Wrote 12 SVGs to {out}')


if __name__ == '__main__':
    main()
