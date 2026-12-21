import json

import numpy as np
import pytest

from devtools.diagnostics import model_health, model_snapshot


@pytest.fixture
def lab(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    calls = []

    def inspect(root, base, tokens, gradients, **options):
        calls.append((root, base, tokens, gradients, options))
        return dict(kind='snapshot', checkpoint=str(root), baseline=str(base), flags=[], tensors=[])

    monkeypatch.setattr(model_snapshot, 'inspect', inspect)
    monkeypatch.setattr(model_health, 'dashboard', lambda report: 'snapshot')
    for root in (tmp_path/'snap', tmp_path/'base'):
        (root/'model_params').mkdir(parents=True)
        for name in ('config', 'training_state', 'tokenizer'):
            (root/f'{name}.json').write_text('{}')
        np.save(root/'model_params/w.npy', np.arange(3))
    np.save(tmp_path/'ids.npy', np.arange(4)[None, :])
    np.save(tmp_path/'patch.npy', np.ones(3))
    return calls


SNAP = ['--output', 'first', 'snapshot', 'snap', '--frozen', '--baseline', 'base', '--tokens', 'ids.npy']
REPLAY = ['--output', 'second', 'replay', 'first/report.json', '--frozen']


def test_replay(lab, tmp_path):
    model_health.main(SNAP + ['--manifest', '--details', '--gradients', '--spectra', '--lens', '0', '2',
                              '--ablate', '0.ffn', '--patch-source', 'patch.npy', '--patch-point', 'x',
                              '--patch-position', '0'])
    original = (tmp_path/'first/report.json').read_bytes()
    model_health.main(REPLAY)
    assert (tmp_path/'first/report.json').read_bytes() == original
    assert json.loads((tmp_path/'second/report.json').read_text())['manifest'] == json.loads(original)['manifest']
    assert lab[1] == (tmp_path/'snap', tmp_path/'base', tmp_path/'ids.npy', True,
                      dict(text=None, details=True, spectra=True, lens=[0, 2], ablations=['0.ffn'],
                           patch_source=tmp_path/'patch.npy', patch_point='x', patch_position=0))
    with pytest.raises(SystemExit):
        model_health.main(REPLAY)
    assert len(lab) == 2


@pytest.mark.parametrize('file', ['snap/model_params/w.npy', 'base/model_params/w.npy', 'ids.npy',
                                  'snap/config.json', 'snap/tokenizer.json', 'patch.npy', 'base/training_state.json'])
def test_drift_before_inspection(lab, tmp_path, file):
    model_health.main(SNAP + ['--manifest', '--patch-source', 'patch.npy'])
    path = tmp_path/file
    path.write_bytes(path.read_bytes()[:-1] + b'!')
    with pytest.raises(ValueError, match='mismatch'):
        model_health.main(REPLAY)
    assert len(lab) == 1 and not (tmp_path/'second').exists()


def test_opt_in(lab, tmp_path):
    model_health.main(SNAP)
    assert 'manifest' not in json.loads((tmp_path/'first/report.json').read_text())
    assert not any(k.startswith('patch') for k in lab[0][-1])
    with pytest.raises(ValueError, match='manifest'):
        model_health.main(REPLAY)


def test_recipe_and_guard(lab, tmp_path):
    model_health.main(SNAP + ['--manifest'])
    with pytest.raises(SystemExit):
        model_health.main(REPLAY[:-1])
    path = tmp_path/'first/report.json'
    report = json.loads(path.read_text())
    report['manifest']['recipe']['details'] = True
    path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match='recipe'):
        model_health.main(REPLAY)
    assert len(lab) == 1 and not (tmp_path/'second').exists()
