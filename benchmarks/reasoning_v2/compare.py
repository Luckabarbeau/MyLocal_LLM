"""Offline comparison of scheduler Reasoning V2 envelopes (native and HF)."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import hashlib
import html
import itertools
import json
from pathlib import Path
import zipfile

from .statistics import MODES, outcome, paired_checkpoint_ci

NOTICE = (
    'Observational comparison, not a causal parameter-scaling or training-exposure effect. '
    'Parameter count and training exposure are distinct axes; neither controls architecture, '
    'data, compute, or contamination. Unknown metadata remains unknown. '
    'Prioritize free-answer accuracy and semantic candidate ranks across tokenizers. '
    'Native token mean logprob and token ranks are diagnostics, not comparable token units. '
    'Intervals describe this bank, resampling whole families, not a target population.'
)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                     ensure_ascii=False).encode()).hexdigest()


def read_json(source):
    """Read an ordinary JSON file or an explicit ZIP member without extraction."""
    archive, separator, member = str(source).partition('::')
    if separator:
        with zipfile.ZipFile(archive) as z:
            return json.loads(z.read(member))
    return json.loads(Path(source).read_text(encoding='utf-8'))


def load_result(source, label):
    event = read_json(source)
    if not isinstance(event, dict) or event.get('status') != 'complete':
        raise ValueError('need a complete scheduler result envelope: ' + str(source))
    result = event.get('results', {})
    if result.get('family') != 'reasoning_v2' or not result.get('cases'):
        raise ValueError('need case-level reasoning_v2 results; summaries are not results')
    protocol = result.get('protocol', {})
    if not protocol or digest(protocol) != result.get('protocol_sha256'):
        raise ValueError('result protocol hash mismatch')
    cases = result['cases']
    ids = [c['id'] for c in cases]
    if len(ids) != len(set(ids)) or result.get('count') != len(ids):
        raise ValueError('duplicate or incomplete case coverage')
    if set(protocol.get('selected_case_ids', ids)) != set(ids):
        raise ValueError('incomplete selected case coverage')
    modes = [next((m for m, name in MODES.items() if name == v), v)
             for v in protocol['modes']]
    if not modes or any(m not in MODES for m in modes):
        raise ValueError('unknown or empty mode coverage')
    for mode, name in MODES.items():
        expected = (set(protocol.get('fewshot_case_ids', [])) if mode == 'E' else
                    set(protocol.get('explanation_case_ids', [])) if mode == 'F' else
                    set(ids)) if mode in modes else set()
        actual = {c['id'] for c in cases if c.get(name) is not None}
        if actual != expected:
            raise ValueError('incomplete mode coverage: ' + mode)
        for case in cases:
            if case['id'] not in actual:
                continue
            value = case[name]
            if mode in 'AC':
                key = 'mean_logprob' if mode == 'A' else 'sum_logprob'
                if not value.get('scores') or type(value.get(key, {}).get('correct')) is not bool:
                    raise ValueError('incomplete candidate result')
            elif (type(value.get('verification', {}).get('correct')) is not bool
                  or 'raw_text' not in value or 'generated_token_ids' not in value):
                raise ValueError('incomplete generation result')
    return {'label': label, 'source': str(source), 'event': event, 'result': result}


def metadata(run, supplied=None):
    """Only explicit measured/documented exposure counts; never infer it from step."""
    event = run['event']
    model = event.get('evaluation_identity', {}).get('model', {})
    data = supplied or {}
    entry = data.get('manifest_entry') or {}
    if 'models' in data:
        matches = [e for e in data['models'] if e.get('commit') == event.get('checkpoint_id')]
        if len(matches) != 1:
            raise ValueError('manifest must identify exactly this checkpoint')
        entry = matches[0]
    local = data.get('local_path', data.get('checkpoint'))
    if local and str(Path(local).resolve()) != str(Path(event.get('checkpoint_path', '')).resolve()):
        raise ValueError('metadata checkpoint path mismatch')
    if entry.get('commit') and entry['commit'] != event.get('checkpoint_id'):
        raise ValueError('metadata checkpoint identity mismatch')
    exposure = entry.get('training_exposure', data.get('training_exposure', {}))
    confidence = exposure.get('confidence', event.get('supervised_tokens_provenance', 'unknown'))
    tokens = exposure.get('actual_tokens')
    if tokens is None and confidence == 'measured':
        tokens = event.get('supervised_tokens_total')
    if 'unknown' in str(confidence).lower():
        tokens = None
    return {'checkpoint_id': event.get('checkpoint_id'),
            'checkpoint_path': event.get('checkpoint_path'),
            'weights_sha256': model.get('weights_sha256'),
            'optimizer_step': event.get('optimizer_step'),
            'parameter_count': data.get('parameters_actual_loaded', data.get('parameter_count',
                                      entry.get('parameter_count'))),
            'training_tokens': tokens, 'exposure_provenance': confidence,
            'exposure_source': exposure.get('source'),
            'tokenizer_identity': run['result'].get('tokenizer_identity'),
            'supplied_metadata': data}


def require_matched(left, right):
    a, b = left['result'], right['result']
    if a['protocol_sha256'] != b['protocol_sha256'] or a['protocol'] != b['protocol']:
        raise ValueError('protocol mismatch (tasks, sources, modes or budgets); no pooling')
    aa, bb = ({c['id']: c for c in r['cases']} for r in (a, b))
    if aa.keys() != bb.keys():
        raise ValueError('task coverage mismatch')
    for key in aa:
        # Compare all semantic inputs, excluding only evaluator-produced evidence.
        def semantics(c):
            return {k: v for k, v in c.items() if k not in
                    set(MODES.values()) | {'accepted_reference_variants', 'completion_prompt',
                                          'mcq_prompt', 'fewshot_example_ids'}}
        if semantics(aa[key]) != semantics(bb[key]):
            raise ValueError('case semantics mismatch: ' + key)
        for mode, name in MODES.items():
            x, y = aa[key].get(name), bb[key].get(name)
            if (x is None) != (y is None):
                raise ValueError('mode coverage mismatch')
            if mode not in 'AC' and x is not None:
                if x.get('prompt') != y.get('prompt') or x.get('budget') != y.get('budget'):
                    raise ValueError('generation prompt/budget mismatch')
        for field in ('completion_prompt', 'mcq_prompt', 'fewshot_example_ids'):
            if aa[key].get(field) != bb[key].get(field):
                raise ValueError('prompt semantics mismatch')


def reference_diagnostics(case):
    candidates = case.get('completion_candidates')
    if candidates is None:
        return None
    score = candidates['scores'][case['correct_choice']]
    text = ' ' + case['choices'][case['correct_choice']]
    size = len(text.encode('utf-8'))
    return {'reference_text': text, 'reference_utf8_bytes': size,
            'sequence_nll': -score['sum_logprob'],
            'nll_per_reference_utf8_byte': -score['sum_logprob'] / size if size else None,
            'native_score': score,
            'note': 'Native-tokenized candidate continuation including leading space; boundary policy retained. '
                    'Byte normalization is diagnostic, not tokenizer-invariant likelihood.'}


def build_report(runs, *, samples=2000, seed=42, manifests=None, examples=3):
    if not runs:
        raise ValueError('no results')
    groups = defaultdict(dict)
    inventory = {}
    for run in runs:
        label = run['label']; domain = run['result']['domain']
        if domain in groups[label]:
            raise ValueError('duplicate label/domain; do not pool checkpoints or budgets')
        groups[label][domain] = run
        info = metadata(run, (manifests or {}).get(label))
        if label in inventory and inventory[label] != info:
            raise ValueError('one label must identify one model/exposure across domains')
        inventory[label] = info
    baseline = next(iter(groups.values()))
    for domains in groups.values():
        if domains.keys() != baseline.keys():
            raise ValueError('domain/task coverage mismatch across labels')
        for domain in baseline:
            require_matched(baseline[domain], domains[domain])
    rows, evidence, coverage, paired = [], [], [], []
    for run in runs:
        r = run['result']; label = run['label']; domain = r['domain']
        coverage.append({'label': label, 'domain': domain, 'source': run['source'],
                         'case_ids': sorted(c['id'] for c in r['cases']),
                         'tasks_sha256': r.get('tasks_sha256'),
                         'result_protocol': r['protocol'], 'protocol_sha256': r['protocol_sha256']})
        for mode, name in MODES.items():
            selected = [c for c in r['cases'] if c.get(name) is not None]
            if not selected:
                continue
            partitions = [('overall', 'all', selected)]
            for field in ('category', 'difficulty'):
                values = defaultdict(list)
                for c in selected:
                    values[str(c.get(field, 'unknown'))].append(c)
                partitions.extend((field, k, v) for k, v in sorted(values.items()))
            for grouping, value, cases in partitions:
                ranks = [c[name]['mean_logprob' if mode == 'A' else 'sum_logprob']['correct_rank']
                         for c in cases] if mode in 'AC' else []
                rows.append({'label': label, 'domain': domain, 'mode': mode,
                             'grouping': grouping, 'group': value, 'count': len(cases),
                             'accuracy': sum(outcome(c, mode) for c in cases) / len(cases),
                             'mean_semantic_candidate_rank': sum(ranks) / len(ranks) if ranks else None,
                             'parameter_count': inventory[label]['parameter_count'],
                             'training_tokens': inventory[label]['training_tokens']})
            for c in sorted(selected, key=lambda c: c['id'])[:examples]:
                evidence.append({'label': label, 'domain': domain, 'mode': mode,
                                 'case_id': c['id'], 'category': c.get('category'),
                                 'difficulty': c.get('difficulty'), 'expected': c['expected'],
                                 'evidence': c[name], 'reference': reference_diagnostics(c)})
    for before, after in itertools.combinations(groups, 2):
        for domain in baseline:
            a, b = groups[before][domain]['result'], groups[after][domain]['result']
            for mode, name in MODES.items():
                if any(c.get(name) is not None for c in a['cases']):
                    paired.append({'before': before, 'after': after, 'domain': domain,
                                   **paired_checkpoint_ci(a, b, mode, samples=samples, seed=seed)})
    return {'format': 'reasoning_v2_comparison_v1', 'notice': NOTICE,
            'inventory': inventory, 'model_count': len(inventory), 'coverage': coverage,
            'rows': rows, 'paired': paired, 'examples': evidence,
            'reference_diagnostics': [
                {'label': run['label'], 'domain': run['result']['domain'], 'case_id': c['id'],
                 **reference_diagnostics(c)} for run in runs for c in run['result']['cases']
                if c.get('completion_candidates') is not None]}


def table(report):
    columns = ('label', 'domain', 'mode', 'count', 'accuracy', 'mean_semantic_candidate_rank',
               'parameter_count', 'training_tokens')
    lines = ['\t'.join(columns)]
    for row in report['rows']:
        if row['grouping'] == 'overall':
            lines.append('\t'.join('unknown' if row[k] is None else
                                   str(row[k]).replace('\t', '\\t').replace('\n', '\\n')
                                   for k in columns))
    return '\n'.join(lines)


def report_html(report):
    def dump(value):
        return html.escape(json.dumps(value, indent=2, ensure_ascii=False))
    columns = list(report['rows'][0]) if report['rows'] else []
    parts = ['<!doctype html><html><head><meta charset="utf-8"><title>Reasoning V2 comparison</title>',
             '</head><body><h1>Reasoning V2 comparison</h1><p>', html.escape(NOTICE),
             '</p><h2>Model and exposure inventory</h2><pre>', dump(report['inventory']),
             '</pre><h2>Accuracy and semantic ranks</h2><table><thead><tr>']
    parts.extend('<th>' + html.escape(k) + '</th>' for k in columns)
    parts.append('</tr></thead><tbody>')
    for row in report['rows']:
        parts.append('<tr>' + ''.join('<td>' + html.escape('unknown' if row[k] is None else str(row[k]))
                                     + '</td>' for k in columns) + '</tr>')
    parts.extend(['</tbody></table><h2>Paired family bootstrap</h2><pre>', dump(report['paired']),
                  '</pre><h2>Actual examples (ID-sorted, not representative)</h2><pre>',
                  dump(report['examples']), '</pre><h2>Coverage and result protocol</h2><pre>',
                  dump(report['coverage']), '</pre></body></html>'])
    return ''.join(parts)


def write_report(report, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    (output / 'comparison.json').write_text(json.dumps(report, indent=2, ensure_ascii=False,
                                                       allow_nan=False) + '\n', encoding='utf-8')
    (output / 'comparison.html').write_text(report_html(report), encoding='utf-8')
    with (output / 'comparison.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(report['rows'][0]))
        writer.writeheader()
        for row in report['rows']:
            # Keep CSV spreadsheet readers from interpreting user-controlled strings as formulas.
            writer.writerow({k: ("'" + v if isinstance(v, str) and v.startswith(('=', '+', '-', '@'))
                                 else 'unknown' if v is None else v) for k, v in row.items()})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    compare = sub.add_parser('compare')
    compare.add_argument('--result', action='append', required=True)
    compare.add_argument('--label', action='append', required=True,
                         help='one per result, in order; reuse for distinct domains of one checkpoint')
    compare.add_argument('--manifest', action='append', default=[], metavar='LABEL=PATH',
                         help='optional HF inventory, hf_model.json, acceptance.json or explicit metadata')
    compare.add_argument('--output-dir', type=Path, required=True)
    compare.add_argument('--samples', type=int, default=2000)
    compare.add_argument('--seed', type=int, default=42)
    compare.add_argument('--examples', type=int, default=3)
    inspect = sub.add_parser('inspect')
    inspect.add_argument('--result', required=True)
    inspect.add_argument('--case-id', required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == 'inspect':
            run = load_result(args.result, 'inspect')
            case = next((c for c in run['result']['cases'] if c['id'] == args.case_id), None)
            if case is None:
                raise ValueError('case ID not present')
            print(json.dumps({'source': args.result, 'metadata': metadata(run),
                              'result_protocol': run['result']['protocol'], 'case': case,
                              'reference': reference_diagnostics(case)}, indent=2, ensure_ascii=False))
            return 0
        if len(args.result) != len(args.label) or args.examples < 0 or args.samples < 1:
            raise ValueError('need one label per result and valid examples/samples')
        manifests = {}
        for spec in args.manifest:
            label, sep, path = spec.partition('=')
            if not sep or label not in args.label or label in manifests:
                raise ValueError('manifest requires unique known LABEL=PATH')
            manifests[label] = read_json(path)
        runs = [load_result(p, label) for p, label in zip(args.result, args.label)]
        report = build_report(runs, samples=args.samples, seed=args.seed,
                              manifests=manifests, examples=args.examples)
        write_report(report, args.output_dir)
        print(NOTICE + '\n' + table(report))
        return 0
    except (ValueError, KeyError, TypeError, OSError, zipfile.BadZipFile) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    raise SystemExit(main())
