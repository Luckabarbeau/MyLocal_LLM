import csv
import json
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

from mini_llm_eval.reporting.natural_long_context_report import (
    _bootstrap_weights, _cluster_ids, _groups, _load_event, compare_results, summarize, write_report,
)


def _doc(name, short, long, *, status='unverified', domain='books', subcategory='fiction',
         target_bytes=None, controls=None, ranks=None):
    n = len(short)
    return {
        'document_id': name, 'domain': domain, 'subcategory': subcategory,
        'contamination_status': status, 'positions': np.arange(128, 128 + n),
        'target_ids': np.arange(n) + 20, 'target_bytes': target_bytes,
        'nll': {8: np.asarray(short), 32: np.asarray(long)},
        'counterfactuals': controls or {}, 'ranks': ranks or {},
    }


def _status(result, table, context=32, status='unverified', **fields):
    return next(row for row in result[table] if row['scope'] == 'status'
                and row['contamination_status'] == status and row['context'] == context
                and all(row.get(key) == value for key, value in fields.items()))


def _csv(path):
    with Path(path).open(newline='', encoding='utf-8') as handle:
        return list(csv.DictReader(handle))


def test_domain_ce_table_keeps_statuses_separate_and_shows_degradation(tmp_path):
    a = _doc('a', [4, 2], [2, 3], domain='LongCode', status='unknown')
    b = _doc('b', [1], [2], domain='LongCode', status='verified_holdout')
    for doc in (a, b):
        doc['nll'] = {8192: doc['nll'][8], 65536: doc['nll'][32]}
    result = summarize([a, b], [8192, 65536], bootstrap_samples=0)
    paths = write_report(tmp_path, result, [a, b], token_csv=False)
    rows = {row['Contamination status']: row for row in _csv(paths['domain_ce_csv'])}
    assert set(rows) == {'unknown', 'verified_holdout'}
    row = rows['unknown']
    assert row['Domain'] == 'LongCode' and row['CE@4K'] == ''
    assert float(row['CE@8K']) == 3.0 and float(row['CE@65K']) == 2.5
    assert [float(row[k]) for k in ('Historical gain', 'Positive gain', 'Negative gain')] == [0.5, 1.0, 0.5]
    assert float(rows['verified_holdout']['Historical gain']) == -1.0
    assert 'Domain cross-entropy and historical gain' in Path(paths['html']).read_text()


def test_metrics_keep_statuses_separate_and_use_matched_control_coverage():
    a = _doc('a', [4, 2, 2], [3, 2, 2.5], target_bytes=np.int64(6),
             controls={32: {'shuffled': np.array([4, 2, 2.75]), 'unrelated': np.array([6, 2, 3])}},
             ranks={32: [1, 5, 100]}, subcategory='nonfiction')
    b = _doc('b', [3], [1])
    c = _doc('c', [9], [8], status='verified', target_bytes=4, domain='code', subcategory='python')
    result = summarize([b, c, a], [32, 8], bootstrap_samples=200, seed=123)
    assert result['contexts'] == [8, 32]
    assert result['baseline_context'] == 8
    json.dumps(result, allow_nan=False)
    assert result == summarize([a, b, c], [8, 32], bootstrap_samples=200, seed=123)

    score = _status(result, 'context_metrics')
    assert score['scored_tokens'] == 4 and score['scored_documents'] == 2
    assert score['mean_nll'] == pytest.approx(8.5 / 4)
    assert score['macro_mean_nll'] == pytest.approx((7.5 / 3 + 1) / 2)
    assert score['perplexity'] == pytest.approx(np.exp(8.5 / 4))
    assert score['bits_per_byte'] == pytest.approx(7.5 / (6 * np.log(2)))
    assert score['bpb_scored_tokens'] == 3 and score['bpb_scored_documents'] == 1
    assert score['ranked_tokens'] == 3
    assert score['top1_accuracy'] == pytest.approx(1 / 3)
    assert score['top5_accuracy'] == pytest.approx(2 / 3)
    assert score['mean_reciprocal_rank'] == pytest.approx((1 + 1 / 5 + 1 / 100) / 3)
    assert _status(result, 'context_metrics', status='verified')['mean_nll'] == 8
    assert any(row['scope'] == 'subcategory' and row['subcategory'] == 'nonfiction'
               for row in result['context_metrics'])

    delta = _status(result, 'context_deltas')
    assert delta['mean_delta_nll'] == pytest.approx(2.5 / 4)
    assert delta['macro_mean_delta_nll'] == pytest.approx((0.5 / 3 + 2) / 2)
    assert delta['token_quantiles']['p50'] == pytest.approx(0.5)
    assert delta['fraction_improved'] == 0.5
    assert delta['fraction_unchanged'] == delta['fraction_worsened'] == 0.25
    assert delta['perplexity_ratio'] == pytest.approx(np.exp(-2.5 / 4))
    control = _status(result, 'counterfactual_metrics', control='shuffled')
    assert control['scored_documents'] == 1 and control['scored_tokens'] == 3
    assert control['mean_delta_nll'] == pytest.approx(1.25 / 3)
    assert control['mean_factual_nll'] == pytest.approx(7.5 / 3)
    assert control['mean_delta_nll_ci95'] == pytest.approx([1.25 / 3] * 2)
    assert _status(result, 'counterfactual_metrics', control='unrelated')['mean_delta_nll'] == pytest.approx(3.5 / 3)


def test_bootstrap_is_paired_stratified_and_uses_whole_documents():
    docs = [_doc('a', [3, 3], [2, 2]), _doc('b', [103], [102]),
            _doc('c', [8], [5], domain='code', subcategory='python')]
    result = summarize(docs, [8, 32], bootstrap_samples=1000, seed=8)
    delta = _status(result, 'context_deltas')
    # The code stratum always contributes exactly one token (gain 3). In books,
    # the two document draws contribute four, three, or two tokens (gain 1).
    assert delta['mean_delta_nll'] == 1.5
    assert delta['mean_delta_nll_ci95'] == pytest.approx([7 / 5, 5 / 3])
    # Each draw retains two books documents and one code document, irrespective
    # of the dramatic between-document variation in the absolute NLLs.
    assert delta['macro_mean_delta_nll_ci95'] == pytest.approx([5 / 3] * 2)
    assert _status(result, 'context_metrics')['mean_nll_ci95'][1] > 60
    no_ci = summarize(docs, [8, 32], bootstrap_samples=0)
    assert _status(no_ci, 'context_deltas')['mean_delta_nll_ci95'] is None
    assert all(row['contamination_status'] == 'unverified' for row in no_ci['context_metrics'])


def test_report_exports_strict_json_token_tables_and_svg(tmp_path):
    doc = _doc('<book>', [2.5, 2.25, 2], [2.25, 2.5, 2], target_bytes=0,
               controls={32: {'shuffled': [2.5, 2.5, 2]}}, ranks={32: [3, 1, 5]},
               status='unverified<script>')
    doc['reference'] = {'source': 'held-out excerpt'}
    result = summarize([doc], [8, 32], bootstrap_samples=10, unchanged_tolerance=0.25)
    assert _status(result, 'context_deltas', status=doc['contamination_status'])['fraction_unchanged'] == 1
    assert _status(result, 'context_metrics', status=doc['contamination_status'])['bits_per_byte'] is None
    paths = write_report(tmp_path / 'report', result, [doc])
    assert json.loads(Path(paths['json']).read_text()) == result
    assert [row['metric'] for row in _csv(paths['documents_csv'])] == [
        'context_metrics', 'context_metrics', 'context_deltas', 'counterfactual_metrics', 'curve_monotonicity',
    ]
    assert all(row['scope'] != 'document' for row in _csv(paths['csv']))
    tokens = _csv(paths['tokens_csv'])
    assert len(tokens) == 6
    row = tokens[3]
    assert row['position'] == '128' and row['target_id'] == '20'
    assert row['target_rank'] == '3' and row['effect_vs_shortest'] == 'unchanged'
    assert float(row['target_probability']) == pytest.approx(np.exp(-2.25))
    assert float(row['gain_vs_shortest']) == float(row['shuffled_penalty']) == 0.25
    assert row['unrelated_nll'] == ''
    page = Path(paths['html']).read_text()
    assert 'unverified&lt;script&gt;' in page and 'unverified<script>' not in page
    for key in ('context_nll', 'context_gain', 'counterfactual', 'token_gain_quantiles'):
        assert ET.parse(paths[key]).getroot().tag.endswith('svg')
    with np.load(paths['token_metrics'], allow_pickle=False) as archive:
        assert archive['document_ids'].tolist() == ['<book>']
        assert archive['offsets'].tolist() == [0, 3]
        np.testing.assert_array_equal(archive['ranks'], [[0, 0, 0], [3, 1, 5]])
        assert np.isnan(archive['shuffled_nll'][0]).all()


def _event(dest, docs, *, step, protocol='protocol', corpus='corpus', compact=False):
    contexts = sorted(docs[0]['nll'], reverse=True)
    summary = summarize(docs, contexts, bootstrap_samples=0)
    dest.mkdir()
    if compact:
        # External producer: different document/context order, no optional NPZ
        # matrices. Context and document identity determine pairing, not offsets.
        np.savez_compressed(dest / 'token_metrics.npz',
                            document_ids=np.array([d['document_id'] for d in docs]),
                            offsets=np.cumsum([0, *(len(d['positions']) for d in docs)]),
                            positions=np.concatenate([d['positions'] for d in docs]),
                            target_ids=np.concatenate([d['target_ids'] for d in docs]),
                            contexts=contexts,
                            nll=[np.concatenate([d['nll'][c] for d in docs]) for c in contexts])
        results = dict(protocol_hash=protocol, corpus_hash=corpus, summary=summary,
                       counterfactuals={d['document_id']: d['counterfactuals'] for d in docs})
    else:
        paths = write_report(dest / 'natural_report', summary, docs)
        results = dict(summary, protocol_hash=protocol, corpus_hash=corpus,
                       report_paths={key: str(Path(p).relative_to(dest)) for key, p in paths.items()})
    event = dict(status='complete', benchmark_type='natural_long_context', checkpoint_id=f'ckpt-{step}',
                 optimizer_step=step, supervised_tokens_total=step * 100, results=results)
    (dest / 'result.json').write_text(json.dumps(event), encoding='utf-8')
    return dest / 'result.json'


def test_comparison_cli_pairs_checkpoints_and_plots_controls(tmp_path):
    a = _doc('a', [4, 4], [3, 3], target_bytes=4,
             controls={32: {'shuffled': [4, 4], 'unrelated': [5, 5]}})
    b = _doc('b', [9], [8], status='verified')
    before = _event(tmp_path / 'first', [a, b], step=10)
    a = _doc('a', [3.5, 3.5], [1, 1], target_bytes=4, controls={32: {'shuffled': [4, 4]}})
    b = _doc('b', [9], [8], status='verified')
    after = _event(tmp_path / 'second', [b, a], step=20, compact=True)
    output = tmp_path / 'comparison'
    process = subprocess.run([sys.executable, '-m', 'mini_llm_eval.reporting.natural_long_context_report',
                              str(after), str(before.parent), '-o', str(output), '--bootstrap-samples', '30'],
                             capture_output=True, text=True, check=True)
    assert 'checkpoint_nll.svg' in process.stdout
    result = json.loads((output / 'comparison.json').read_text())
    assert [c['optimizer_step'] for c in result['checkpoints']] == [10, 20]
    gain = _status(result, 'checkpoint_deltas', checkpoint_index=1)
    assert gain['mean_delta_nll'] == 2 and gain['mean_delta_nll_ci95'] == [2, 2]
    gain = _status(result, 'checkpoint_context_gain_deltas', checkpoint_index=1)
    assert gain['mean_delta_nll'] == 1.5
    assert _status(result, 'checkpoint_deltas', status='verified', checkpoint_index=1)['mean_delta_nll'] == 0
    cf = _status(result, 'counterfactual_metrics', checkpoint_index=1, control='shuffled')
    assert cf['mean_delta_nll'] == 3
    assert ET.parse(output / 'checkpoint_counterfactual.svg').getroot().tag.endswith('svg')
    assert any(float(row['gain_vs_first_checkpoint']) == 2 for row in _csv(output / 'token_metrics.csv'))


@pytest.mark.parametrize('change,error', [
    ('protocol', 'protocol_hash'), ('corpus', 'corpus_hash'), ('id', 'document IDs'),
    ('positions', 'positions'), ('targets', 'target_ids'), ('status', 'contamination_status'),
    ('incomplete', 'completed scheduler result'),
])
def test_comparison_rejects_unpaired_or_incomplete_events(tmp_path, change, error):
    first = _event(tmp_path / 'first', [_doc('a', [3, 4], [2, 3])], step=10)
    doc = _doc('b' if change == 'id' else 'a', [3, 4], [2, 3],
               status='verified' if change == 'status' else 'unverified')
    if change == 'positions':
        doc['positions'] += 1
    if change == 'targets':
        doc['target_ids'][0] += 1
    second = _event(tmp_path / 'second', [doc], step=20, compact=True,
                    protocol='incompatible' if change == 'protocol' else 'protocol',
                    corpus='incompatible' if change == 'corpus' else 'corpus')
    if change == 'incomplete':
        event = json.loads(second.read_text())
        event['status'] = 'error'
        second.write_text(json.dumps(event))
    with pytest.raises(ValueError, match=error):
        compare_results([second, first], tmp_path / 'comparison', bootstrap_samples=0)
    assert not (tmp_path / 'comparison').exists()


def test_summary_rejects_inconsistent_token_axis():
    doc = _doc('a', [3, 4], [2])
    with pytest.raises(ValueError, match='expected 2 finite NLL values'):
        summarize([doc], [8, 32])


def test_relative_reductions_and_domain_balanced_stratified_intervals():
    docs = [_doc('a', [4, 4], [3, 3]), _doc('b', [12], [9]),
            _doc('c', [10], [6], domain='code', subcategory='python'),
            _doc('d', [100], [1], status='verified')]
    result = summarize(docs, [8, 32], bootstrap_samples=1000, seed=8)
    gain = _status(result, 'context_deltas')
    assert gain['scored_domains'] == 2
    assert gain['mean_delta_nll'] == pytest.approx(9 / 4)
    assert gain['macro_mean_delta_nll'] == pytest.approx(8 / 3)
    assert gain['domain_balanced_macro_mean_delta_nll'] == 3
    assert gain['relative_delta_nll_percent'] == pytest.approx(30)
    assert gain['macro_relative_delta_nll_percent'] == pytest.approx(100 * 8 / 26)
    assert gain['domain_balanced_macro_relative_delta_nll_percent'] == pytest.approx(100 / 3)
    # The code stratum is fixed; resampling two books documents changes their
    # document mean without ever changing the equal weighting of the domains.
    assert gain['domain_balanced_macro_mean_delta_nll_ci95'] == pytest.approx([2.5, 3.5])
    assert gain['domain_balanced_macro_relative_delta_nll_percent_ci95'] == pytest.approx(
        [100 * 3.5 / 11, 100 * 2.5 / 7])
    score = _status(result, 'context_metrics')
    assert score['domain_balanced_macro_mean_nll'] == 6
    assert score['domain_balanced_macro_mean_nll_ci95'] == pytest.approx([4.5, 7.5])
    assert _status(result, 'context_deltas', status='verified')['domain_balanced_macro_mean_delta_nll'] == 99
    assert all('domain_balanced_macro_mean_delta_nll' not in row for row in result['context_deltas']
               if row['scope'] != 'status')
    undefined = _status(summarize([_doc('zero', [0], [1])], [8, 32]), 'context_deltas')
    assert undefined['relative_delta_nll_percent'] is None
    assert undefined['macro_relative_delta_nll_percent_ci95'] is None


def test_nonadjacent_reference_and_exact_half_pairs_in_reports_and_comparison(tmp_path):
    grid = [1024, 4096, 6000, 8192, 12000, 14000, 16000, 16384, 16385]
    doc = _doc('a', [1], [1])
    doc['nll'] = {c: np.array([12 - i]) for i, c in enumerate(grid)}
    result = summarize([doc], grid, bootstrap_samples=10)
    rows = {(r['baseline_context'], r['context']): r for r in result['context_deltas']
            if r['scope'] == 'status'}
    assert rows[4096, 16385]['mean_delta_nll'] == 7
    assert rows[4096, 16385]['is_4096_baseline']
    assert rows[8192, 16385]['mean_delta_nll'] == 5
    assert rows[8192, 16385]['is_historical_baseline']
    assert not rows[8192, 16385]['is_c_over_2_increment']
    assert rows[6000, 12000]['is_c_over_2_increment']
    assert rows[8192, 16384]['is_c_over_2_increment']
    assert not rows[14000, 16000]['is_c_over_2_increment']
    assert all(a < c or a == 8192 for a, c in rows)
    assert {c for a, c in rows if a == 8192} == set(grid) - {8192}
    assert rows[8192, 1024]['mean_delta_nll'] == -3
    assert not rows[8192, 4096]['is_c_over_2_increment']
    assert rows[4096, 8192]['is_c_over_2_increment']
    assert sum(r['scope'] == 'status' for r in result['context_deltas']) == len(rows)

    paths = write_report(tmp_path / 'standalone', result, [doc])
    headlines = _csv(paths['headlines_csv'])
    assert any(r['baseline_context'] == '8192' and r['context'] == '16385' for r in headlines)
    assert 'Headline context gains' in Path(paths['html']).read_text()
    assert 'vs 8192' in Path(paths['context_gain']).read_text()
    assert 'C/2 → C' in Path(paths['relative_context_gain']).read_text()
    tokens = {int(row['context']): row for row in _csv(paths['tokens_csv'])}
    assert float(tokens[16385]['gain_vs_4096']) == 7
    assert float(tokens[16385]['gain_vs_8192']) == 5
    assert float(tokens[1024]['gain_vs_8192']) == -3
    assert tokens[16385]['gain_vs_half_context'] == ''
    assert float(tokens[12000]['gain_vs_half_context']) == 2

    first = _event(tmp_path / 'first', [doc], step=10)
    doc['nll'][16384] = doc['nll'][16384] - 2
    second = _event(tmp_path / 'second', [doc], step=20, compact=True)
    comparison, paths = compare_results([second, first], tmp_path / 'comparison', bootstrap_samples=10)
    paired = {(r['baseline_context'], r['context']): r for r in comparison['checkpoint_context_gain_deltas']
              if r['scope'] == 'status'}
    assert set(paired) == set(rows)
    for anchor in (4096, 8192):
        assert paired[anchor, 16384]['mean_delta_nll'] == 2
        assert paired[anchor, 16384]['domain_balanced_macro_mean_delta_nll_ci95'] == [2, 2]
    assert _status(comparison, 'checkpoint_deltas', context=16384)['relative_delta_nll_percent'] == 40
    cp_gain = _status(comparison, 'context_deltas', context=16384,
                      checkpoint_index=1, baseline_context=8192)
    assert cp_gain['relative_delta_nll_percent'] == pytest.approx(100 * 6 / 9)
    assert '8192 → 16384' in Path(paths['checkpoint_context_gain']).read_text()
    assert ET.parse(paths['checkpoint_context_gain_change']).getroot().tag.endswith('svg')
    assert any(row['metric'] == 'curve_monotonicity' for row in _csv(paths['documents_csv']))


def test_signed_parts_preserve_net_gain_for_all_weights_and_exact_doubling():
    docs = [_doc('a', [6, 12], [10, 10]), _doc('b', [13], [10]),
            _doc('c', [8], [10], domain='code', subcategory='python')]
    for d in docs:
        lower, anchor = d['nll'].values()
        d['nll'] = {4096: lower, 8192: anchor, 16384: 2 * anchor - lower}
    result = summarize(docs, [4096, 8192, 16384], bootstrap_samples=100)
    lower = _status(result, 'context_deltas', context=4096, baseline_context=8192)
    doubling = _status(result, 'context_deltas', context=16384, baseline_context=8192)
    for prefix, positive, negative in (('', 6 / 4, -5 / 4), ('macro_', 4 / 3, -4 / 3),
                                       ('domain_balanced_macro_', 1.5, -1)):
        assert lower[prefix + 'mean_positive_delta_nll'] == pytest.approx(positive)
        assert lower[prefix + 'mean_negative_delta_nll'] == pytest.approx(negative)
        assert lower[prefix + 'mean_degradation_nll'] == pytest.approx(-negative)
        assert lower[prefix + 'mean_delta_nll'] == pytest.approx(positive - lower[prefix + 'mean_degradation_nll'])
        assert doubling[prefix + 'mean_positive_delta_nll'] == pytest.approx(-negative)
        assert doubling[prefix + 'mean_negative_delta_nll'] == pytest.approx(-positive)
        assert doubling[prefix + 'mean_delta_nll'] == pytest.approx(-positive - negative)
    assert lower['document_mean_variance'] == pytest.approx(14 / 3)
    assert doubling['is_c_over_2_increment']
    row = next(r for r in result['context_deltas'] if r['scope'] == 'subcategory'
               and r['domain'] == 'books' and r['baseline_context'] == 8192 and r['context'] == 4096)
    assert row['macro_mean_positive_delta_nll'] == 1
    assert row['macro_mean_negative_delta_nll'] == -2


def test_curve_diagnostics_use_weighted_curves_not_pooled_document_violations(tmp_path):
    docs = [_doc('a', [1, 1], [1, 1]), _doc('b', [1], [1], domain='code', subcategory='python')]
    grid = [512, 1024, 2048, 8192, 16384]
    for doc, curve in zip(docs, ([10, 6, 7, 2, 3], [10, 4, 3, 4, 2])):
        doc['nll'] = {c: np.full(len(doc['positions']), nll) for c, nll in zip(grid, curve)}
    result = summarize(docs, grid, bootstrap_samples=0, unchanged_tolerance=0.25)
    curve = next(r for r in result['curve_monotonicity'] if r['scope'] == 'status')
    assert curve['adjacent_steps'] == 4
    assert curve['document_step_violations'] == 3
    assert curve['documents_with_violations'] == 2
    assert curve['largest_document_increase_nll'] == 1
    assert curve['largest_document_increase_id'] == 'a'
    assert curve['largest_document_increase_from'] == 1024
    assert curve['largest_document_increase_to'] == 2048
    assert curve['aggregate_step_violations'] == 1
    assert curve['largest_aggregate_increase_nll'] == pytest.approx(1 / 3)
    assert curve['largest_aggregate_increase_from'] == 1024
    assert curve['largest_aggregate_increase_to'] == 2048
    assert curve['aggregate_violation_nll'] == pytest.approx(1 / 3)
    assert curve['weighted_document_violation_nll'] == pytest.approx(5 / 3)
    assert curve['domain_balanced_macro_weighted_document_violation_nll'] == pytest.approx(1.5)
    assert curve['doublings_with_increased_nll'] == 1
    assert curve['macro_aggregate_step_violations'] == curve['domain_balanced_macro_aggregate_step_violations'] == 0
    effective = {r['baseline_context']: r for r in result['effective_context'] if r['scope'] == 'status'}
    assert [effective[512][f'effective_context_{p}'] for p in (50, 90, 95)] == [1024, 8192, 8192]
    assert effective[512]['macro_effective_context_90'] == 8192
    assert effective[512]['macro_effective_context_95'] == 16384
    assert effective[8192]['effective_context_50'] is None
    assert effective[8192]['max_gain_nll'] == 0
    assert effective[8192]['macro_effective_context_50'] == 16384
    paths = write_report(tmp_path / 'report', result, docs)
    assert ET.parse(paths['effective_context']).getroot().tag.endswith('svg')
    assert any(row['metric'] == 'effective_context' and row['baseline_context'] == '512'
               for row in _csv(paths['csv']))
    flat = summarize([dict(docs[0], nll={512: [10, 10]})], [512])
    assert flat['curve_monotonicity'][0]['adjacent_steps'] == 0
    assert flat['effective_context'][0]['effective_context_95'] is None


def test_cluster_draws_keep_linked_documents_together_across_strata():
    docs = [_doc(str(i), [4], [3], subcategory='fiction' if i % 2 == 0 else 'other') for i in range(7)]
    docs[0].update(independence_group='first', work_id='work')
    docs[1].update(independence_group='first', repository_url='https://example.com/one')
    docs[2].update(repository_url='https://example.com/one')
    docs[3].update(work_id='work')
    for i in (4, 5, 6):
        docs[i]['independence_group'] = 'second'
    docs[6]['contamination_status'] = 'verified'
    clusters = _cluster_ids(docs)
    assert len(set(clusters[:4])) == 1 and len(set(clusters)) == 3
    draws = _bootstrap_weights(_groups(docs), len(docs), 100, 7, clusters)
    np.testing.assert_array_equal(draws[:, :4], np.repeat(draws[:, :1], 4, axis=1))
    np.testing.assert_array_equal(draws[:, 4], draws[:, 5])
    assert set(draws[:, 0]) == {0, 1, 2}
    assert np.all(draws[:, 0] + draws[:, 4] == 2)
    assert np.all(draws[:, 6] == 1)


def test_v1_bootstrap_and_clustered_comparison_with_saved_events(tmp_path):
    docs = [_doc('a', [10], [10]), _doc('b', [10], [6]), _doc('c', [10], [8])]
    for doc in docs:
        baseline, longer = doc['nll'].values()
        doc['nll'] = {512: baseline, 8192: baseline, 16384: longer}
    first = _event(tmp_path / 'old', docs, step=10, compact=True)
    event = json.loads(first.read_text())
    old = event['results']['summary']
    # Model the legacy on-disk schema: no dependency metadata or new summary tables.
    event['results']['summary'] = {k: old[k] for k in ('schema_version', 'contexts', 'documents')}
    first.write_text(json.dumps(event))
    v1 = summarize(docs, [512, 8192, 16384], seed=8)
    assert v1['schema_version'] == 1 and v1['bootstrap']['unit'] == 'document'
    v1_row = _status(v1, 'context_deltas', context=16384, baseline_context=8192)
    assert v1_row['mean_delta_nll_ci95'] == [0, 4]
    assert v1_row['scored_independent_groups'] == 3 and v1_row['scored_works'] == 0
    for doc in docs[:2]:
        doc.update(work_id='book', repository_url='https://example.com/project')
    clustered = summarize(docs, [512, 8192, 16384], seed=8)
    cluster_row = _status(clustered, 'context_deltas', context=16384, baseline_context=8192)
    assert clustered['schema_version'] == 2 and clustered['bootstrap']['unit'] == 'cluster'
    assert cluster_row['mean_delta_nll'] == v1_row['mean_delta_nll'] == 2
    assert cluster_row['mean_delta_nll_ci95'] == [2, 2]
    assert cluster_row['scored_independent_groups'] == 2
    assert cluster_row['scored_works'] == cluster_row['scored_projects'] == 1
    for doc in docs:
        doc['nll'][8192] = 11 - (doc['nll'][512] - doc['nll'][16384])
    second = _event(tmp_path / 'new', docs, step=20)
    # Keep the new metadata only in the report JSON to check the sidecar fallback.
    event = json.loads(second.read_text())
    for row in event['results']['documents']:
        row.pop('work_id', None)
        row.pop('repository_url', None)
    second.write_text(json.dumps(event))
    assert _load_event(second)[3][0]['work_id'] == 'book'
    assert 'work_id' not in _load_event(first)[3][0]
    output = tmp_path / 'compare'
    subprocess.run([sys.executable, '-m', 'mini_llm_eval.reporting.natural_long_context_report', str(first), str(second),
                    '-o', str(output), '--no-token-csv', '--seed', '8'], check=True, capture_output=True)
    comparison = json.loads((output / 'comparison.json').read_text())
    assert comparison['bootstrap']['unit'] == 'cluster'
    assert comparison['documents'][0]['repository_url'] == 'https://example.com/project'
    assert not (output / 'token_metrics.csv').exists()
    assert ET.parse(output / 'checkpoint_effective_context.svg').getroot().tag.endswith('svg')
    row = _status(comparison, 'context_deltas', context=16384, baseline_context=8192, checkpoint_index=0)
    assert row['mean_delta_nll_ci95'] == [2, 2]
    row = _status(comparison, 'checkpoint_context_gain_deltas', context=512, baseline_context=8192)
    assert row['mean_delta_nll'] == -1 and row['mean_delta_nll_ci95'] == [-1, -1]
    assert row['mean_positive_delta_nll'] == pytest.approx(1 / 3)
    assert row['mean_negative_delta_nll'] == pytest.approx(-4 / 3)
    docs[0]['work_id'] = 'different'
    third = _event(tmp_path / 'conflict', docs, step=30, compact=True)
    with pytest.raises(ValueError, match='work_id does not align'):
        compare_results([second, third], tmp_path / 'unpaired', bootstrap_samples=0)
