from xml.etree import ElementTree
import re

import pytest

from html import escape

from devtools.diagnostics.lab_notes import note
from devtools.diagnostics.model_health import dashboard, detail_tables


def test_detail_fragment():
    report = dict(kind='snapshot', flags=['<warning>'], tensors=[dict(name='a<b', rms=.5)])
    fragment = detail_tables(report)
    assert '<html' not in fragment and '<svg' not in fragment
    assert '&lt;warning&gt;' in fragment and 'a&lt;b' in fragment
    assert note('tensors') and escape(note('tensors')) in fragment
    assert note('tensors', 'rms') and f'title="{escape(note("tensors", "rms"))}"' in fragment
    page = dashboard(report)
    assert page.count(fragment) == page.count('<!doctype html>') == 1


def check(page):
    assert page.startswith('<!doctype html>') and page.endswith('</html>')
    assert '<script' not in page and 'https://' not in page and '@media print' in page
    assert '<polyline' not in page
    plots = re.findall(r'<svg .*?</svg>', page, re.S)
    assert plots
    for svg in plots:
        assert ElementTree.fromstring(svg).findtext('title')


@pytest.mark.parametrize('section,row', [
    ('tensors', dict(name='a<b', rms=0)),
    ('branches', dict(component='block', delta_input_ratio=.4)),
    ('patching', dict(component='block', position=2, delta_ce=-.2, restoration=None)),
    ('geometry_cross_layer', dict(layer_a=0, layer_b=2, cka=.8)),
    ('meaning_scores', dict(task='pairs', source='test', layer=1, mean_margin=.3)),
    ('mechanisms_attribution', dict(component='a', exact_delta_ce=.2)),
    ('convolution_group_lag_heatmap', dict(component='group_1', lag_1=.7)),
    ('sensitivity_step_sweep', dict(direction=0, step=.001, relative_error=.0001)),
])
def test_snapshot(section, row):
    page = dashboard({'kind': 'snapshot', 'checkpoint': '<script>', section: [row]})
    check(page)
    assert section in page and 'Detailed measurements' in page and '<circle' in page
    if section == 'tensors':
        assert 'Weights only' in page and 'a&lt;b' in page


def test_causal_intervals():
    page = dashboard(dict(kind='snapshot', causal_summaries=[
        dict(component='A', arm='donor', contrast='delta_ce', n=4, mean=.1, ci_low=-.3, ci_high=.4),
        dict(component='B', n=1, mean=-.1, ci_low=None, ci_high=None)]))
    check(page)
    assert '95% bootstrap CI' in page and 'CI [-0.3, 0.4]' in page and 'CI unavailable' in page
    assert page.count('class="ci"') == 1


@pytest.mark.parametrize('kind,key,metric', [('training', 'history', 'train_loss'), ('timeline', 'snapshots', 'centered_pr')])
def test_steps(kind, key, metric):
    page = dashboard({'kind': kind, key: [{'step': i, metric: v} for i, v in enumerate([1, None, float('nan'), 1])]})
    check(page)
    assert page.count('<circle') == 2 and '2 missing' in page and 'nan' not in page


def test_stream():
    report = dict(kind='lab_stream', version=1, point='final_norm', shape=[2, 2],
                  stats=dict(count=4, min=-1, max=1, mean=0, rms=1, std=1))
    page = dashboard(report)
    assert 'No token trajectory' in page and '<b>count</b>: 4' in page and 'Detailed measurements' not in page
    page = dashboard(dict(report, trajectory=[dict(token=0, rms=1, mean=0, std=1)]))
    check(page)
    assert page.count('<circle') == 3 and 'token 0' in page
