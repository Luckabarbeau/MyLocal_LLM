"""Render dependency-free SVG summaries of the measured Model B KV probes."""

import argparse
from html import escape
import json
import math
from pathlib import Path
from statistics import median


COLORS = ('#3e76b5', '#cc592d', '#27826a', '#8154a4')


def text(x, y, value, *, anchor='start', weight='normal'):
    return (f'<text x="{x}" y="{y}" fill="#252936" font-size="13" '
            f'text-anchor="{anchor}" font-weight="{weight}">{escape(str(value))}</text>')


def write(path, title, body, height=360):
    with path.open('x') as f:
        f.write(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 780 {height}" font-family="sans-serif">'
                f'<rect width="100%" height="100%" fill="#fafbfe"/>{text(30, 25, title, weight="bold")}'
                + ''.join(body) + '</svg>\n')


def lines(path, title, x_labels, series, *, include_zero=False):
    values = [y for _, curve in series for y in curve if y is not None and math.isfinite(y)]
    lo, hi = min(values), max(values)
    if include_zero:
        lo = min(lo, 0)
    hi = lo + 1 if lo == hi else hi
    xs = [75 + i * 665 / max(1, len(x_labels) - 1) for i in range(len(x_labels))]
    y = lambda value: 250 - 173 * (value - lo) / (hi - lo)
    body = []
    for i in range(5):
        val = lo + i * (hi - lo) / 4
        body += [f'<path d="M75 {y(val)}H740" stroke="#d8dce9"/>', text(68, y(val) + 5, f'{val:.3g}', anchor='end')]
    body += [text(x, 270, name, anchor='middle') for x, name in zip(xs, x_labels)]
    for i, (label, curve) in enumerate(series):
        points = [(x, y(v)) for x, v in zip(xs, curve) if v is not None]
        color = COLORS[i % len(COLORS)]
        coords = ' '.join(f'{x:.2f},{v:.2f}' for x, v in points)
        body.append(f'<polyline points="{coords}" fill="none" stroke="{color}" stroke-width="2"/>')
        body.extend(f'<circle cx="{x}" cy="{v}" r="3" fill="{color}"/>' for x, v in points)
        legend_x, legend_y = 65 + (i % 2) * 355, 303 + 25 * (i // 2)
        body += [f'<circle cx="{legend_x}" cy="{legend_y-4}" r="4" fill="{color}"/>',
                 text(legend_x + 10, legend_y, label)]
    write(path, title, body)


def heatmap(path, records):
    body = []
    labels = ('sparse/ext.', 'sparse/short (mean)', 'ext./short (mean)', 'short/short')
    for row, label in enumerate(labels):
        body += [text(170, 86 + row*31, 'K ' + label, anchor='end'),
                 text(170, 237 + row*31, 'V ' + label, anchor='end')]
    for r in records:
        if r['patterns'][1] != 'sparse_history':
            continue
        c = r['cosine']
        values = (c[1][0], median((c[1][2], c[1][3])), median((c[0][2], c[0][3])), c[2][3])
        x = 180 + (r['layer'] - 2) * 36
        start = 63 if r['projection'] == 'K' else 214
        if start == 63:
            body.append(text(x+17, 56, r['layer'], anchor='middle'))
        for i, val in enumerate(values):
            rgb = (205, 229, 250) if val > 0 else (253, 224, 210)
            opacity = min(1, 0.25 + abs(val) * 2)
            yy = start + i*31
            body.append(f'<rect x="{x}" y="{yy}" width="35" height="29" fill="rgb{rgb}" opacity="{opacity}"/>')
            body.append(text(x+17, yy+20, f'{val:+.2f}', anchor='middle'))
    write(path, '65K: raw gradient cosine, group 0 by zero-based sparse layer', body)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--gradient', type=Path, required=True)
    p.add_argument('--muon', type=Path, required=True)
    p.add_argument('--performance', type=Path, nargs=2, required=True)
    p.add_argument('--evaluation', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    read = lambda path: json.loads(path.read_text())
    target = args.output
    records = read(args.gradient)['cases'][-1]['variants'][1]['steps'][0]['interference']
    heatmap(target / 'gradient-cosine.svg', records)
    sparse = [r for r in records if r['patterns'][1] == 'sparse_history']
    lines(target / 'sparse-dominance.svg', '65K: sparse head share of group-0 gradient norms (%)',
          [r['layer'] for r in sparse if r['projection'] == 'K'],
          [(kind, [100*r['dominance'][1] for r in sparse if r['projection'] == kind]) for kind in ('K', 'V')],
          include_zero=True)
    probes = [read(path) for path in args.performance]
    valid = [16384, 32768, 65536]
    speed, memory = [], []
    for probe in probes:
        for branch, kv in enumerate((4, 16)):
            key = f'{probe["gpu"].split("RTX ")[-1]} / {kv} KV'
            rows = [c['variants'][branch]['steps'][0] for c in probe['cases'] if c['length'] in valid]
            speed.append((key, [r['body_head_supervised_tokens_per_s'] for r in rows]))
            memory.append((key, [max(v for k, v in r.items() if k.endswith('_reserved_bytes'))/2**30 for r in rows]))
    lines(target / 'throughput.svg', 'Single-GPU BF16 training-path supervised tokens/s (no optimizer)', valid, speed)
    lines(target / 'reserved-vram.svg', 'CuPy reserved VRAM at observed stage boundaries (GiB)', valid, memory)
    a, b = read(args.evaluation)
    distances = a['synthetic']['requested_distances']
    lines(target / 'synthetic-zero-token.svg', 'Synthetic correct-answer log probability at zero added training tokens', distances,
          [(label, [ev['synthetic']['by_distance'][str(d)]['mean_correct_logprob'] for d in distances])
           for label, ev in (('4 KV', a), ('16 KV', b))])
    contexts = list(a['natural']['quality'])
    lines(target / 'natural-zero-token.svg', 'Natural V2 compact CE at zero added training tokens', contexts,
          [(label, [ev['natural']['quality'][c]['ce'] for c in contexts]) for label, ev in (('4 KV', a), ('16 KV', b))])
    updates = read(args.muon)['cases'][0]['variants'][1:]
    for kind in ('K', 'V'):
        curves = []
        for name, variant in zip(('duplicate', 'reset'), updates):
            rows = [r for r in variant['steps'][-1]['specialization']
                    if r['projection'] == kind and r['patterns'][1] == 'sparse_history']
            curves += [(name, [100*r['relative_to_baseline'][1] for r in rows])]
        lines(target / f'{kind.lower()}-sparse-divergence.svg',
              f'{kind}: sparse weight drift from baseline after three diagnostic updates (%)',
              [r['layer'] for r in rows], curves, include_zero=True)


if __name__ == '__main__':
    main()
