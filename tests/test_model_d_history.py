import csv
import json

import pytest

from devtools.diagnostics import model_d_history as history
from devtools.diagnostics.lab_benchmark import read_results
from devtools.diagnostics.model_health import training


def test_logged_lineage(tmp_path):
    (tmp_path / 'logs').mkdir()
    header = 'step,supervised_tokens_step,supervised_tokens_total,train_loss,grad_norm,lr,steps_per_sec,val_loss\n'
    first, last = [tmp_path / name for name in history.LOGS]
    first.write_text(header + '1,1\x000,10,2,1,.01,3,\n2,8,18,2,1,.01,3,\n')
    last.write_text(header + '2,9,19,1,1,.01,3,\n3,partial')
    for i, suite in enumerate(history.SUITES):
        path = tmp_path / 'benchmarks/results' / suite / 'metrics.csv'
        path.parent.mkdir(parents=True)
        path.write_text(f'optimizer_step,supervised_tokens_total,benchmark_id,metric{i}\n2,19,task,.5\n')
    assert history.publish(tmp_path) == (2, 3)
    out = tmp_path / history.OUTPUT
    original = out.read_bytes()
    with out.open() as stream:
        one, two = csv.DictReader(stream)
    assert one['supervised_tokens_step'] == '10'
    assert two['source_csv'] == history.LOGS[-1]
    assert json.loads(two['benchmarks'])[0]['metric0'] == '.5'
    assert training(out, 2)['latest']['supervised_tokens_total'] == 19
    assert len(read_results(out)['groups']) == 3
    path.write_text(path.read_text().replace('2,19', '2,18'))
    with pytest.raises(ValueError, match='unmatched'):
        history.publish(tmp_path)
    first.write_text(header + '1,8,8,2,1,.01,3,\n')
    with pytest.raises(ValueError, match='Broken lineage'):
        history.publish(tmp_path)
    assert out.read_bytes() == original
