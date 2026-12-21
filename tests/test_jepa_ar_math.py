"""Synthetic CPU-only contracts; no optimizer or semantic head."""
from dataclasses import asdict, replace
import json

import numpy as np
import pytest

from mini_llm.backend import BACKEND_NAME
from mini_llm.checkpoint import save_checkpoint
from mini_llm.model.decoder_lm import DecoderLanguageModel
from research.model_d import jepa_ar_math as study
from tests.test_model_d import _tiny

pytestmark = pytest.mark.skipif(BACKEND_NAME != 'numpy', reason='NumPy study')


def test_pairs():
    rows = list(study.cases(10))
    assert len(rows) == 4 * 2 * 10 * 4
    for i in range(0, len(rows), 4):
        left, copy, right, other = rows[i:i+4]
        assert left['wrong'] == right['answer'] != left['answer'] == right['wrong']
        assert left['operands'][0] == right['operands'][0]
        for row, control in [(left, copy), (right, other)]:
            a, b = row['operands']
            assert all((n > 60) == (row['band'] == '>60') for n in (a, b))
            assert str(a) in row['prompt'] and str(b) in row['prompt']
            answer = a + b if row['task'] in ('addition', 'temporal') else a - b
            assert answer == row['answer'] == control['answer']
            assert str(answer) not in row['prompt'] and str(answer) in control['prompt']


class Characters:
    @staticmethod
    def encode(text):
        return list(map(ord, text))

    @staticmethod
    def decode(ids):
        return ''.join(map(chr, ids))


@pytest.mark.parametrize('completion,exact,foil', [(' 12.', True, False), (' 13.', False, True),
                                                   (' 120', False, False)])
def test_full_continuation(completion, exact, foil):
    class Decoder:
        def forward(self, ids, return_cache):
            assert not return_cache
            logits = np.zeros((1, ids.shape[1], 128))
            for i in range(ids.shape[1]):
                logits[0, i, ord(completion[i])] = 8
            return logits

    row = study.score(Decoder(), Characters(), dict(prompt='=', answer=12, wrong=13), 5)
    assert row['exact'] is exact and row['foil_exact'] is foil
    assert row['logp'] - row['foil_logp'] == pytest.approx(-8 if foil else 8)
    assert row['logp'] == pytest.approx(4 * (8 - np.log(np.exp(8) + 127)) - (0 if exact else 8))


def test_guard_before_load(tmp_path, monkeypatch):
    path = tmp_path / 'model_D'
    monkeypatch.setattr(study, 'load_native_checkpoint', lambda _: pytest.fail('unsafe load'))
    args = ['--snapshot', str(path), '--output', str(tmp_path / 'out')]
    with pytest.raises(SystemExit):
        study.main(args)
    monkeypatch.setattr(study, 'active_paths', lambda: [path])
    with pytest.raises(SystemExit):
        study.main(args + ['--confirm-inactive'])
    monkeypatch.setattr(study, 'active_paths', lambda: [])
    with pytest.raises(SystemExit):
        study.main(args[:-1] + [str(path / 'out'), '--confirm-inactive'])


@pytest.mark.parametrize('mode', ['ordinary', 'jepa', 'seeded'])
def test_native(tmp_path, mode):
    tk = pytest.importorskip('tokenizers')
    path = tmp_path / 'model_D'
    cfg = replace(_tiny(), context_length=128, tokenizer_vocab_size=128, dtype='float32')
    model = DecoderLanguageModel(cfg, rng_seed=8)
    save_checkpoint(path, {p.name: p.data for p in model.parameters()},
                    training_state=dict(step=5, jepa=dict(enabled=mode == 'jepa')))
    (path / 'config.json').write_text(json.dumps(asdict(cfg)))
    tokenizer = tk.Tokenizer(tk.models.BPE({chr(i): i for i in range(128)}, []))
    tokenizer.decoder = tk.decoders.Fuse()
    tokenizer.save(str(path / 'tokenizer.json'))

    def snapshot():
        return {p: (p.stat().st_mtime_ns, p.read_bytes()) for p in path.rglob('*') if p.is_file()}

    before = snapshot()
    out = tmp_path / 'report.json'
    study.main(['--snapshot', str(path), '--confirm-inactive', '--output', str(out), '--pairs', '1']
               + (['--seeded', '33'] if mode == 'seeded' else []))
    report = json.loads(out.read_text())
    assert snapshot() == before
    assert report['decoder'] == mode and report['step'] == 5
    assert len(report['counts']) == 16 and len(report['rows']) == 32
    assert all(c['n'] == 2 and c['pairs'] == 1 for c in report['counts'].values())
