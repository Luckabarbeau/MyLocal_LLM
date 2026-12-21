"""Append-only lab agent records and self-contained HTML reports."""
import json
import math
from html import escape
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import time_ns


def _write(directory, kind, suffix, text):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode='w', encoding='utf-8', dir=directory, delete=False,
                            prefix=f'{kind}-{time_ns():020d}-', suffix=suffix) as file:
        file.write(text)
        return Path(file.name)


def save_entry(directory, entry) -> Path:
    """Save one JSON object without adding fields to the caller's record."""
    text = json.dumps(entry, ensure_ascii=False, indent=2, allow_nan=False)
    return _write(directory, 'entry', '.json', text + '\n')


def read_entries(directory) -> list[dict]:
    """Read saved records by descending save time, skipping incomplete files."""
    entries = []
    for path in sorted(Path(directory).glob('entry-*.json'), reverse=True):
        if path.is_symlink() or not path.is_file():
            continue
        try:
            entry = json.loads(path.read_text(encoding='utf-8'))
        except (OSError, ValueError):
            continue
        if isinstance(entry, dict):
            entries.append(entry)
    return entries


def _text(value):
    if value is None or value == '':
        return 'Not recorded'
    if not isinstance(value, str):
        value = json.dumps(value, ensure_ascii=False, indent=2)
    return escape(value)


def _fraction(value, low, high):
    if low == high:
        return 0.5
    if not math.isfinite(high - low):
        # Opposite extremes can overflow even when both endpoints are finite.
        return (value / 2 - low / 2) / (high / 2 - low / 2)
    return (value - low) / (high - low)


def _figure(plot):
    points = []
    for pair in plot.get('points') or []:
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            continue
        if not all(type(v) in (int, float) for v in pair):
            continue
        try:
            x, y = map(float, pair)
        except OverflowError:
            continue
        if math.isfinite(x) and math.isfinite(y):
            points.append((x, y))
    if not points:
        return '<p>No finite points to plot.</p>'
    xs, ys = zip(*points)
    xmin, xmax = min(xs), max(xs)
    ymin, ymax = min(ys), max(ys)
    marks = []
    for x, y in points:
        cx = 100 + 480 * _fraction(x, xmin, xmax)
        cy = 220 - 200 * _fraction(y, ymin, ymax)
        marks.append(f'<circle cx="{cx:.3f}" cy="{cy:.3f}" r="3"><title>{x}, {y}</title></circle>')
    xlabel, ylabel = _text(plot.get('x')), _text(plot.get('y'))
    total = _text(plot.get('total'))
    return f'''<figure><svg viewBox="0 0 660 270" role="img">
<title>{ylabel} versus {xlabel}</title>
<path d="M100 20V220H580" fill="none" stroke="#42566a"/>
<g text-anchor="end"><text x="92" y="25">{ymax:.5g}</text>
<text x="92" y="225">{ymin:.5g}</text></g>
<g text-anchor="middle"><text x="100" y="244">{xmin:.5g}</text>
<text x="580" y="244">{xmax:.5g}</text></g>
<g fill="#006e77">{''.join(marks)}</g></svg>
<figcaption>X: {xlabel} · Y: {ylabel} · {len(points)} points shown · Total: {total}</figcaption></figure>'''


def _article(entry):
    parts = ['<article>']
    for key in ('question', 'hypothesis', 'controls'):
        parts.append(f'<h2>{key.title()}</h2><p>{_text(entry.get(key))}</p>')
    parts.append('<section><h2>Measurement evidence</h2><h3>Source reports</h3>')
    parts.append(f"<pre>{_text(entry.get('reports') or None)}</pre>")
    steps = entry.get('steps') or []
    if not steps:
        parts.append('<p>No steps recorded.</p>')
    for index, step in enumerate(steps, 1):
        if not isinstance(step, dict):
            continue
        parts.append(f"<h3>Step {index}</h3><pre>{_text(step.get('action'))}</pre>")
        result = step.get('result')
        if not isinstance(result, dict) or not result:
            parts.append('<p>No result recorded.</p>')
            continue
        if isinstance(result.get('plot'), dict):
            parts.append(_figure(result['plot']))
        parts.append(f'<h4>Result</h4><pre>{_text(result)}</pre>')
    parts.append(f'''</section><section class="interpretation"><h2>Assistant interpretation</h2>
<p>{_text(entry.get('answer'))}</p></section>
<h2>Unresolved questions</h2><p>{_text(entry.get('unresolved'))}</p></article>''')
    return ''.join(parts)


def publish(directory, entries) -> Path:
    """Publish only the supplied records, in caller order, without saving them."""
    body = ''.join(_article(entry) for entry in entries or []) or '<p>No entries recorded.</p>'
    page = '''<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'">
<title>Lab measurements</title><style>
body {max-width: 54rem; margin: auto; padding: 2rem; font: 16px/1.5 system-ui; color: #183044}
article {border-top: 2px solid #006e77; margin-bottom: 3rem}
p, pre, figcaption {white-space: pre-wrap; overflow-wrap: anywhere}
pre, .interpretation {background: #f1f6f8; padding: 1rem}
.interpretation {border-left: 4px solid #735397}
figure {break-inside: avoid} svg {width: 100%; font-size: 13px}
</style></head><body><h1>Lab measurements</h1>''' + body + '</body></html>'
    return _write(directory, 'publication', '.html', page)
