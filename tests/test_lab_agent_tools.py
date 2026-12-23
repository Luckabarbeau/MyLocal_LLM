import math
from pathlib import Path

import pytest

from devtools.diagnostics.lab_agent_tools import query, valid


def pin(rows):
    return dict(report=dict(kind='snapshot'), sections=dict(branches=rows))


def test_streamed_weight_inventory_and_stats(tmp_path):
    import json
    import tempfile
    import numpy as np
    from devtools.diagnostics.lab_agent_weights import inventory, statistics
    source = tmp_path/'checkpoints'/'model_D'
    with tempfile.TemporaryDirectory(prefix='model-lab-test-', dir='/dev/shm') as private:
        root = Path(private)/'model_D'
        (root/'model_params').mkdir(parents=True)
        np.save(root/'model_params'/'blocks.3.convolution.W_temporal.npy',
                np.array([[-2., -1.], [1., 4.]], dtype=np.float32))
        (root/'ram_snapshot.json').write_text(json.dumps(dict(inference_only=True, source=str(source))))
        assert inventory(root, source)['total'] == 1
        result = statistics(root, source, 'blocks.3.convolution.W_temporal')
        assert result['shape'] == [2, 2] and result['n'] == 4
        assert result['mean'] == .5 and result['rms'] == pytest.approx(math.sqrt(5.5))
        assert result['min'] == -2 and result['max'] == 4
        with pytest.raises(ValueError, match='provenance'):
            statistics(root, source/'other', 'blocks.3.convolution.W_temporal')
        with pytest.raises(ValueError, match='regular file'):
            statistics(root, source, '..')
        with pytest.raises(InterruptedError):
            statistics(root, source, 'blocks.3.convolution.W_temporal', lambda: True)


def test_report_checkpoint_load_is_contained_and_read_only(tmp_path, monkeypatch):
    import devtools.diagnostics.lab_agent_extras as extras
    root = tmp_path/'repo'
    checkpoint = root/'checkpoints'/'model_D'
    checkpoint.mkdir(parents=True)
    (checkpoint/'training_state.json').write_text('{"step": 12}')
    other = root/'checkpoints'/'new_model_x'
    other.mkdir()
    (other/'training_state.json').write_text('{"step": 19}')
    monkeypatch.setattr(extras, 'ROOT', root)
    reports = {'R1': dict(report=dict(kind='snapshot', checkpoint=str(checkpoint), step=4), sections={})}
    result = query(reports, 'load R1')
    assert result['load_checkpoint'] == 'R1' and result['report_step'] == 4
    assert 'optimizer state is excluded' in result['note'].lower()
    inventory_result = query(reports, 'checkpoints')
    assert inventory_result['checkpoints'] == [dict(name='model_D', step=12), dict(name='new_model_x', step=19)]
    latest = query(reports, 'load new_model_x')
    assert latest['published_checkpoint'] == 'new_model_x' and latest['report_step'] is None
    outside = tmp_path/'outside'
    outside.mkdir()
    reports['R2'] = dict(report=dict(kind='snapshot', checkpoint=str(outside)), sections={})
    with pytest.raises(ValueError, match='repository'):
        query(reports, 'load R2')


def test_plot_and_proposals():
    from devtools.diagnostics.lab_studies import STUDIES, validate
    reports = {'R1': pin([dict(x=i, y=i*2) for i in range(500)] + [dict(x=501)])}
    result = query(reports, 'plot R1 branches x y')
    assert result['excluded'] == 1 and result['plot']['total'] == 500
    assert len(result['plot']['points']) == 128 and result['plot']['points'][-1] == [499, 998]
    assert result['source_rows'][0] == 0
    for study in STUDIES:
        plan = query(reports, f'design {study} default')['plan']
        validate(study, plan['options'], None)
        assert bool(plan['sample']) == (study != 'meaning')
    assert query(reports, 'design causal 1,3,4')['plan']['options'] == dict(layer=1, position=3, seed=4)
    with pytest.raises(ValueError):
        query(reports, 'design convolution 0,0,4,0')
    with pytest.raises(ValueError):
        query(reports, 'plot R1 branches x absent')


def test_complete_scan_and_discovery():
    rows = [dict(component=str(i), input_rms=1, secret='hidden') for i in range(20)]
    rows[1]['input_rms'] = 21
    rows += [dict(input_rms=v) for v in (True, None, float('nan'))]
    r = {'R1': pin(rows)}
    assert query(r, 'find R1 rms')['tables'] == [['branches', 23]]
    assert query(r, 'columns R1 branches')['finite_counts'] == {'input_rms': 20}
    assert query(r, 'explain R1 branches input_rms')['measurement'].startswith('RMS')
    result = query(r, 'stats R1 branches input_rms')
    assert result['mean'] == 2 and result['median'] == 1 and result['max_row'] == 1
    assert result['population_sd'] == pytest.approx(19**.5) and result['excluded'] == 3
    assert query(r, 'rank R1 branches input_rms high')['ranked'][0] == {'row': 1, 'value': 21}
    assert query(r, 'rows R1 branches 1')['rows'][0] == [1, dict(component='1', input_rms=21)]
    with pytest.raises(InterruptedError):
        query(r, 'stats R1 branches input_rms', lambda: True)


def test_pearson_complete_pairs():
    r = {'R1': pin([dict(x=i, y=-2*i, z=1) for i in range(4)] + [dict(x=4)])}
    p = query(r, 'correlate R1 branches x y')
    assert p['pearson'] == pytest.approx(-1) and p['excluded'] == 1
    assert query(r, 'correlate R1 branches x z')['pearson'] is None


def test_compare_by_composite_identity():
    a = [dict(component='ffn', position=i, x=i) for i in range(3)]
    b = [dict(component='ffn', position=i, x=2*i) for i in (3, 2, 1)]
    r = {'R1': pin(a), 'R2': pin(b)}
    cmd = 'compare R1 R2 branches x component'
    with pytest.raises(ValueError, match='Duplicate'):
        query(r, cmd)
    result = query(r, cmd+',position')
    assert result['delta']['mean'] == 1.5 and result['left_only'] == result['right_only'] == 1
    assert result['largest'][0]['left_row'] == 2 and result['largest'][0]['right_row'] == 1
    for name, report in r.items():
        report['report']['prediction'] = dict(token_sha256=name)
    with pytest.raises(ValueError, match='hashes'):
        query(r, cmd+',position')


def test_permissions_and_budget():
    for text in ('shell ls', 'stats R1 ../path value', 'rows R1 branches 0;exit', None):
        assert not valid(text)
    with pytest.raises(ValueError, match='budget'):
        query({'R1': pin([{}]*250001)}, 'stats R1 branches rms')


def test_group_and_filter():
    rows = [dict(component=f'{i}.{op}', x=i, score=i/2)
            for i, op in enumerate(['ffn_a', 'attention', 'ffn_a'])]
    r = {'R1': pin(rows + [dict(x=8, operator='attention'), dict(x=None)])}
    groups = query(r, 'group R1 branches x operator')
    assert groups['excluded'] == 1
    assert [(g['key'], g['mean']) for g in groups['groups']] == [('ffn_a', 1), ('attention', 4.5)]
    assert query(r, 'filter R1 branches x operator eq ffn_a')['n'] == 2
    result = query(r, 'filter R1 branches x score ge .5')
    assert result['mean'] == 1.5 and result['min_row'] == 1 and result['excluded'] == 3
    assert query(r, 'filter R1 branches x score ne 0')['n'] == 2
    with pytest.raises(ValueError):
        query(r, 'filter R1 branches x secret eq hidden')
    with pytest.raises(ValueError, match='budget'):
        query({'R1': pin([dict(layer=i, x=i) for i in range(33)])}, 'group R1 branches x layer')


def test_changepoint_original_row():
    def run(values):
        return query({'R1': pin([dict(x=x) for x in values])}, 'changepoint R1 branches x')
    result = run([1, 1, None, 5, 5])
    assert result['split_row'] == 3 and result['sse_reduction'] == 16
    assert result['before']['n'] == result['after']['n'] == 2
    assert 'unavailable' in run([1]*5) and 'unavailable' in run([1, 2, 3])


def test_paired_inference():
    r = {'R1': pin([dict(layer=i, x=i) for i in range(12)]),
         'R2': pin([dict(layer=i, x=i+3) for i in reversed(range(1, 13))])}
    args = ' R1 R2 branches x layer'
    boot = query(r, 'bootstrap'+args)
    assert boot['ci95'] == [3, 3] and boot['n'] == 11 and boot['left_only'] == 1
    perm = query(r, 'permutation'+args)
    assert 0 < perm['p_value'] < .01 and perm == query(r, 'permutation'+args)
    calls = iter([False]*3 + [True])
    with pytest.raises(InterruptedError):
        query(r, 'bootstrap'+args, lambda: next(calls))
    large = pin([dict(layer=i, x=i) for i in range(8000)])
    with pytest.raises(ValueError, match='budget'):
        query({'R1': large, 'R2': large}, 'permutation'+args)


@pytest.mark.parametrize('method, expected', [('bonferroni', [.03, .09, .12]),
                                              ('holm', [.03, .06, .06]), ('bh', [.03, .04, .04])])
def test_adjust(method, expected):
    rows = [dict(p=p) for p in (.04, None, .01, .03)]
    cmd = 'adjust R1 branches p '+method
    result = query({'R1': pin(rows)}, cmd)
    assert [a['row'] for a in result['adjusted']] == [2, 3, 0]
    assert [a['adjusted_p'] for a in result['adjusted']] == pytest.approx(expected)
    with pytest.raises(ValueError, match='p-values'):
        query({'R1': pin([dict(p=1.1)])}, cmd)


def test_provenance_query_uses_frozen_pinned_metadata():
    import json
    from devtools.diagnostics.lab_agent_reports import describe
    from devtools.diagnostics.lab_agent_tools import HELP
    report = dict(kind='snapshot', study='convolution', step=42,
                  checkpoint='/private/model_D', architecture=dict(family='D'),
                  analysis_sample=dict(bank='generation_prompts_v1', id='code_python_medium',
                                       domain='coding', sha256='a'*64),
                  prediction=dict(tokens=7, shape=[1, 8], token_sha256='b'*64),
                  study_options=dict(layer=0, position=1, lag=1, group=0),
                  manifest=dict(recipe=dict(example='code_python_medium'),
                                recipe_sha256='c'*64, identity_sha256='d'*64))
    pins = {'R1': dict(report=report, sections={})}
    assert valid('provenance R1') and 'provenance R1' in HELP
    assert query(pins, 'provenance R1') == dict(report='R1', **describe(report))
    assert '/private' not in json.dumps(query(pins, 'provenance R1'))
    assert query({'R2': dict(report={}, sections={})}, 'provenance R2')['field_status']['step'] == 'unknown'
    with pytest.raises(InterruptedError):
        query(pins, 'provenance R1', lambda: True)
    for command in ('provenance L1', 'provenance R99', 'provenance model_D'):
        with pytest.raises(ValueError, match='pinned report'):
            query(pins, command)
    for command in ('provenance', 'provenance R1 extra', 'provenance ../private'):
        assert not valid(command)
