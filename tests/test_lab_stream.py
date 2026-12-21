import json
from dataclasses import asdict, replace

import numpy as np
import pytest

from devtools.diagnostics.lab_stream import run
from mini_llm.backend import BACKEND_NAME
from mini_llm.checkpoint import save_checkpoint
from mini_llm.inference_model import InferenceModel
from mini_llm.model.decoder_lm import DecoderLanguageModel
from mini_llm.tokenizer.tokenizer import SimpleBPETokenizer
from test_model_d import _tiny

pytestmark = pytest.mark.skipif(BACKEND_NAME != 'numpy', reason='CPU stream contract')


@pytest.fixture
def sample(tmp_path):
    cfg = replace(_tiny(), dtype='float32')
    model = DecoderLanguageModel(cfg, rng_seed=19, dtype='float32')
    root = tmp_path / 'frozen'
    save_checkpoint(root, {p.name: p.data for p in model.parameters()}, training_state={'step': 7})
    (root / 'config.json').write_text(json.dumps(asdict(cfg)))
    SimpleBPETokenizer(vocab_size=512).save(str(root / 'tokenizer.json'))
    ids = np.arange(9, dtype=np.int32)
    np.save(tmp_path / 'ids.npy', ids[None])
    opts = dict(checkpoint=root, frozen_ack=True, tokens=tmp_path / 'ids.npy', output=tmp_path / 'out',
                device='cpu', max_tokens=9, chunk_size=4, ram_mib=8192, output_mib=1,
                seconds=60, expected_step=7)
    return opts, cfg, model, ids


def test_stream(sample):
    opts, cfg, model, ids = sample
    events = []
    report = run(**opts, progress=events.append)
    out = opts['output']
    assert report == json.loads((out / 'manifest.json').read_text())
    assert [e['done'] for e in events] == [4, 8, 9]
    rows = np.concatenate([np.load(p) for p in sorted(out.glob('*.npy'))])
    assert rows.shape == (9, cfg.d_model) and rows.dtype == np.float32
    engine = InferenceModel(cfg, dtype=model.dtype)
    engine.set_weights(model)
    state = engine.create_generation_state(1, len(ids))
    for token, row in zip(ids, rows):
        np.testing.assert_allclose(engine._lm_head_forward(row[None]),
                                   engine.decode_one(np.array([token]), state), atol=1e-6)
    assert report['sample']['kind'] == 'tokens'
    assert [b['token'] for b in report['trajectory']] == [0, 4, 8]
    x = rows.astype(np.float64)
    for b in report['trajectory']:
        part = x[b['token']:b['stop']]
        assert b['mean'] == pytest.approx(part.mean())
        assert b['std'] == pytest.approx(part.std())
        assert b['rms'] == pytest.approx(np.sqrt((part**2).mean()))
    assert report['stats'] == pytest.approx(dict(count=x.size, mean=x.mean(), std=x.std(),
                                               rms=np.sqrt((x*x).mean()), min=x.min(), max=x.max()))
    with pytest.raises(FileExistsError):
        run(**opts)
    assert (out / 'manifest.json').exists()


def test_guards(sample):
    opts, *_ = sample
    for change in (dict(frozen_ack=False), dict(max_tokens=8), dict(expected_step=8),
                   dict(output_mib=0), dict(output=opts['checkpoint'] / 'bad')):
        with pytest.raises(ValueError):
            run(**(opts | change))
    events = []
    with pytest.raises(InterruptedError):
        run(**opts, cancelled=lambda: bool(events), progress=events.append)
    assert not opts['output'].exists()

    def drift(event):
        (opts['checkpoint'] / 'training_state.json').write_text('{}')

    with pytest.raises(RuntimeError, match='checkpoint changed'):
        run(**opts, progress=drift)
    assert not opts['output'].exists()


def test_sample_modes(sample):
    opts, *_ = sample
    with pytest.raises(ValueError, match='choose tokens'):
        run(**opts, sample='auto')
    opts.pop('tokens')
    with pytest.raises(ValueError, match='natural sample unavailable'):
        run(**opts, sample='natural')
    assert not opts['output'].exists()
    report = run(**opts)
    assert report['tokens'] is None
    assert report['sample']['kind'] == 'synthetic'
    assert report['sample']['fallback_reason']
    explicit = run(**(opts | dict(output=opts['output'].with_name('forced'), sample='synthetic')))
    assert explicit['sample']['fallback_reason'] is None
    assert explicit['stats'] == report['stats']


def test_retrieval(sample, monkeypatch):
    import hashlib
    from pathlib import Path
    from benchmarks import long_retrieval_0097 as retrieval
    from devtools.diagnostics.lab_long_sample import select
    from mini_llm import model_loading

    opts, cfg, *_ = sample
    root = opts['checkpoint']
    opts.pop('tokens')
    with pytest.raises(ValueError, match='fact plus 1000'):
        run(**opts, sample='retrieval')
    assert not opts['output'].exists()

    class Words:
        def __init__(self):
            self._tokenizer = self
            self.words = {}

        def to_str(self):
            return '{}'

        def __len__(self):
            return cfg.vocab_size

        def encode(self, text):
            if text == retrieval.FILLER:
                return [cfg.vocab_size - 1] * len(text.split())
            return [self.words.setdefault(w, len(self.words)) for w in text.replace('.', ' .').split()]

    tokenizer = Words()
    case = dict(project='Orion', answer='red')
    prefix, query, fact, end = retrieval._build_prefix(tokenizer, case, 1000)
    cfg = replace(cfg, context_length=1024, dual_resolution=replace(cfg.dual_resolution, max_blocks=512))
    (root / 'config.json').write_text(json.dumps(asdict(cfg)))
    with monkeypatch.context() as patch:
        patch.setattr(model_loading, '_load_native_tokenizer', lambda root: (tokenizer, None))
        with pytest.raises(ValueError, match='fact plus 1000'):
            select(root, len(prefix)-1, cfg.vocab_size, 'retrieval')
        ids, info = select(root, 4000+end-1, cfg.vocab_size, 'retrieval')
        np.testing.assert_array_equal(ids, prefix)
        assert info['distance'] == len(ids)-info['fact_end'] == 1000
        assert ids[:end].tolist() == tokenizer.encode(fact)
        assert ids[info['query_token']:].tolist() == tokenizer.encode(query)
        assert ids[info['evidence_token']] == info['expected_id'] == tokenizer.words['red']
        assert info['tasks_sha256'] == hashlib.sha256(Path(info['tasks']).read_bytes()).hexdigest()
        assert info['input_sha256'] == hashlib.sha256(ids.astype('<i4').tobytes()).hexdigest()
        assert select(root, 4000+end, cfg.vocab_size, 'retrieval')[1]['distance'] == 4000
        patch.setattr(retrieval, '_answer_source_offset', lambda *_: end)
        with pytest.raises(ValueError, match='boundaries'):
            select(root, len(prefix), cfg.vocab_size, 'retrieval')

    # Keep checkpoint loading native; substitute only the input selector's tokenizer.
    from devtools.diagnostics import lab_long_sample

    def select_fixture(*args):
        with monkeypatch.context() as patch:
            patch.setattr(model_loading, '_load_native_tokenizer', lambda root: (tokenizer, None))
            return select(*args)

    monkeypatch.setattr(lab_long_sample, 'select', select_fixture)
    report = run(**(opts | dict(sample='retrieval', max_tokens=len(prefix), chunk_size=128)))
    assert report['shape'][0] == len(prefix)
    assert report['sample'] == dict(info, requested='retrieval')
    assert report == json.loads((opts['output'] / 'manifest.json').read_text())


def test_natural_local():
    from pathlib import Path
    from devtools.diagnostics.lab_long_sample import select, natural, MANIFEST

    root = Path(__file__).resolve().parents[1] / 'token_shards_ensemble_32k_mixed'
    if not (root / 'tokenizer.json').exists() or not natural.corpus_payload_root(MANIFEST).exists():
        pytest.skip('optional local corpus and tokenizer')
    ids, info = select(root, 65536, 32768, 'natural')
    assert len(ids) == 65536 and info['kind'] == 'natural'
    assert info['query'].endswith('Five minutes') and info['expected'].strip() == 'later'
    pos = info['evidence_token']
    np.testing.assert_array_equal(ids[pos:pos+5], ids[-5:])
    assert ids[pos+5] == info['expected_id']
    assert info['window_start'] + len(ids) == info['target_position']


def test_grouped_trajectory(sample):
    opts, cfg, *_ = sample
    cfg = replace(cfg, context_length=258, dual_resolution=replace(cfg.dual_resolution, max_blocks=129))
    (opts['checkpoint'] / 'config.json').write_text(json.dumps(asdict(cfg)))
    opts.pop('tokens')
    report = run(**(opts | dict(sample='synthetic', max_tokens=257, chunk_size=1)))
    bins = report['trajectory']
    assert len(bins) == 129 and bins[-1]['token'] == 256 and bins[-1]['stop'] == 257
    rows = np.concatenate([np.load(p) for p in sorted(opts['output'].glob('*.npy'))]).astype(float)
    assert bins[0]['std'] == pytest.approx(rows[:2].std())
    assert report['stats']['std'] == pytest.approx(rows.std())
