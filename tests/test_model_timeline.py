import json

import pytest

from devtools.diagnostics.model_health import main
from devtools.diagnostics.model_timeline import timeline


def test_compare_saved_reports(tmp_path):
    reports = []
    for step in (100, 200, 400):
        path = tmp_path/f'{step}.json'
        record = dict(schema=1, kind='snapshot', step=step, architecture={'family': 'D'},
                      tokenizer_sha256='same', flags=[], vocabulary={'centroid_norm': step/100},
                      prediction={'token_sha256': 'fixed', 'shape': [1, 2], 'ce': 100/step},
                      tensors=[dict(name='norm', shape=[2], rms=step)],
                      convolution=[dict(component='0.conv', lag=lag, gate_rms=step*lag) for lag in (1, 2)])
        path.write_text(json.dumps(record))
        reports.append(path)
    out = tmp_path/'timeline'
    main(['--output', str(out), 'timeline', *map(str, reports)])
    data = json.loads((out/'report.json').read_text())
    assert len(data['changes']) == 6 and not data['flags']
    assert data['changes'][0] == dict(start=200, end=400, section='convolution', component='0.conv.lag_2',
                                     metric='gate_rms', before=400, after=800, delta=400)
    assert 'centroid_norm' in (out/'index.html').read_text()
    with pytest.raises(ValueError, match='steps must increase'):
        timeline(reports[::-1])
    record['prediction']['token_sha256'] = 'different'
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match='mismatch'):
        timeline(reports)
