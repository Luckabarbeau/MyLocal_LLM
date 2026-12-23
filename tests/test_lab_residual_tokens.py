"""Token-local measurements of real CPU Model D residual boundaries."""
from dataclasses import asdict, replace
import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest

from devtools.diagnostics.lab_notes import note
from devtools.diagnostics.model_snapshot import inspect, probe
from mini_llm.backend import BACKEND_NAME
from mini_llm.config import ModelConfig
from mini_llm.model.decoder_lm import DecoderLanguageModel


pytestmark = pytest.mark.skipif(BACKEND_NAME != 'numpy', reason='CPU residual trace contract')

FIELDS = {'component', 'batch', 'position', 'input_id', 'target_id', 'input_rms',
          'output_rms', 'delta_rms', 'delta_input_ratio', 'residual_cosine'}


@pytest.fixture
def model():
    base = ModelConfig.model_d()
    dual = replace(base.dual_resolution, block_size=2, local_window=4, long_local_window=8)
    cfg = replace(base, tokenizer_vocab_size=37, context_length=32, n_layers=2, d_model=24,
                  n_q_heads=6, n_kv_heads=6, d_head=4, d_ff=36, convolution_groups=3,
                  convolution_projection_dim=4, dense_ffn_chunk_tokens=5, dual_resolution=dual)
    return DecoderLanguageModel(cfg, rng_seed=13, dtype='float32')


def _sites(model):
    for i, block in enumerate(model.blocks):
        for suffix, norm, operator in (
                ('conv', block.conv_norm, block.conv),
                ('ffn_a', block.conv_ffn_norm, block.conv_ffn),
                ('attention', block.norm1, block.attention),
                ('ffn', block.norm2, block.moe)):
            yield f'{i}.{suffix}', norm, operator


def _parameters(model):
    return [(p, p.data, p.data.copy(), p.grad.copy()) for p in model.parameters()]


def _assert_parameters_unchanged(saved):
    for parameter, source, data, grad in saved:
        assert parameter.data is source
        assert parameter.data.dtype == data.dtype
        assert parameter.data.tobytes() == data.tobytes()
        np.testing.assert_array_equal(parameter.grad, grad)


@pytest.mark.parametrize('ids', [np.array([[3, 8]], dtype=np.int32),
                               np.array([[3, 7, 12, 2, 19, 5, 31],
                                         [9, 4, 9, 15, 1, 27, 6]], dtype=np.int64)])
def test_token_boundaries_alignment_aggregation_and_no_model_changes(model, ids, monkeypatch):
    saved = _parameters(model)
    sites = list(_sites(model))
    names = [name for name, _, _ in sites]
    calls, forwards, states = [], [], []
    original_forward = model.forward

    def record_forward(*args, **kwargs):
        result = original_forward(*args, **kwargs)
        forwards.append(result.copy())
        return result

    monkeypatch.setattr(model, 'forward', record_forward)
    for name, _, operator in sites:
        original = operator.forward

        def record_operator(*args, name=name, original=original, **kwargs):
            calls.append(name)
            return original(*args, **kwargs)

        monkeypatch.setattr(operator, 'forward', record_operator)

    # Observe the uninstrumented native graph independently, without rebuilding any branch.
    with monkeypatch.context() as capture:
        for norm in [norm for _, norm, _ in sites] + [model.final_norm]:
            original = norm.forward

            def record_residual(x, *args, original=original, **kwargs):
                states.append(x.copy())
                return original(x, *args, **kwargs)

            capture.setattr(norm, 'forward', record_residual)
        expected = model.forward(ids[:, :-1].copy(), return_cache=False)
    assert calls == names
    assert len(states) == len(names) + 1
    calls.clear()

    detailed = probe(model, ids, details=True)
    assert calls == names  # No additional native operator executions for token statistics.
    assert len(forwards) == 2
    np.testing.assert_array_equal(forwards[-1], expected)
    assert forwards[-1].tobytes() == expected.tobytes()
    calls.clear()
    plain = probe(model, ids)
    assert calls == names
    assert len(forwards) == 3
    assert forwards[-1].tobytes() == expected.tobytes()
    assert 'branch_tokens' not in plain
    assert detailed['branches'] == plain['branches']
    assert detailed['prediction'] == plain['prediction']
    ce, _ = model.compute_loss(expected, ids[:, 1:].copy())
    assert detailed['prediction']['ce'] == float(ce)
    assert detailed['prediction']['accuracy'] == float(np.mean(expected.argmax(-1) == ids[:, 1:]))

    rows = detailed['branch_tokens']
    tokens = ids.shape[0] * (ids.shape[1] - 1)
    assert len(rows) == len(names) * tokens
    assert [branch['component'] for branch in detailed['branches']] == names
    for i, branch in enumerate(detailed['branches']):
        before, after = states[i:i+2]
        # Subtract in the native dtype, then use independent FP64 reference reductions.
        delta = (after - before).astype(np.float64)
        before, after = before.astype(np.float64), after.astype(np.float64)
        local = rows[i*tokens:(i+1)*tokens]
        for row, (batch, position) in zip(local, np.ndindex(ids.shape[0], ids.shape[1]-1)):
            assert set(row) == FIELDS
            assert (row['component'], row['batch'], row['position']) == (names[i], batch, position)
            assert row['input_id'] == ids[batch, position]
            assert row['target_id'] == ids[batch, position+1]
            x, y, d = before[batch, position], after[batch, position], delta[batch, position]
            for field, vector in [('input_rms', x), ('output_rms', y), ('delta_rms', d)]:
                assert row[field] == pytest.approx(float(np.sqrt(np.mean(vector**2))), rel=1e-12, abs=1e-15)
            xn, dn = np.linalg.norm(x), np.linalg.norm(d)
            ratio = float(dn / xn) if xn else None
            cosine = float(np.dot(x, d) / (xn * dn)) if xn and dn else None
            assert row['delta_input_ratio'] == pytest.approx(ratio, rel=1e-12, abs=1e-15)
            assert row['residual_cosine'] == pytest.approx(cosine, rel=1e-12, abs=1e-15)
        for field in ('input_rms', 'output_rms', 'delta_rms'):
            assert np.mean([row[field]**2 for row in local]) == pytest.approx(branch[field]**2, rel=1e-12)
    json.dumps(rows, allow_nan=False)
    _assert_parameters_unchanged(saved)


@pytest.mark.parametrize('zero_input', [False, True])
def test_zero_residual_denominators(model, zero_input):
    ids = np.array([[3, 7, 12, 2]], dtype=np.int64)
    if zero_input:
        model.embedding.W.data[3].fill(0)
    saved = _parameters(model)
    expected = model.forward(ids[:, :-1].copy(), return_cache=False)
    report = probe(model, ids, details=True)
    first = report['branch_tokens'][0]
    assert (first['component'], first['batch'], first['position']) == ('0.conv', 0, 0)
    # A strictly past-looking convolution has no update at the first token.
    assert first['delta_rms'] == 0
    assert first['residual_cosine'] is None
    assert first['delta_input_ratio'] is None if zero_input else first['delta_input_ratio'] == 0
    assert (first['input_rms'] == 0) == zero_input
    assert first['output_rms'] == first['input_rms']
    assert model.forward(ids[:, :-1].copy(), return_cache=False).tobytes() == expected.tobytes()
    _assert_parameters_unchanged(saved)


def test_details_preserve_existing_reference_verification(model):
    ids = np.array([[3, 7, 12, 2, 19]], dtype=np.int64)
    saved = _parameters(model)
    report = probe(model, ids, details=True, lens=(0, 3))
    assert report['reference_verified'] is True
    assert len(report['branch_tokens']) == 4 * model.config.n_layers * (ids.shape[1]-1)
    assert len(report['lens']) == 2 * (4 * model.config.n_layers + 1)
    _assert_parameters_unchanged(saved)


def test_branch_token_notes():
    assert 'causal importance' in note('branch_tokens')
    assert 'teacher-forced' in note('branch_tokens')
    for field in FIELDS:
        text = note('branch_tokens', field)
        assert text and text.endswith('.') and not any(c in text for c in '\n<>`')
    assert 'Zero-based' in note('branch_tokens', 'batch')
    assert 'next position' in note('branch_tokens', 'position')
    assert 'Missing' in note('branch_tokens', 'residual_cosine')
    assert 'Missing' in note('branch_tokens', 'delta_input_ratio')


@pytest.mark.parametrize('mode', ['tokens', 'text', 'example_text'])
def test_inspect_snapshot_convolution_input_identity(model, tmp_path, monkeypatch, mode):
    monkeypatch.setenv('MINI_LLM_BACKEND', 'numpy')
    saved = _parameters(model)
    root = tmp_path / 'checkpoint'
    (root / 'model_params').mkdir(parents=True)
    (root / 'config.json').write_text(json.dumps(asdict(model.config)))
    (root / 'training_state.json').write_text('{"step": 1}')
    (root / 'tokenizer.json').write_text('{}')
    for parameter in model.parameters():
        np.save(root / 'model_params' / f'{parameter.name}.npy', parameter.data)
    files = {path: path.read_bytes() for path in root.rglob('*') if path.is_file()}

    # Inline examples exercise prefixing; strided int32 IDs exercise canonical hashing.
    length = 40 if mode == 'example_text' else 8
    source = (np.arange(2 * length, dtype=np.int32) % 37)[::2]
    original = source.copy()
    if mode == 'tokens':
        path = tmp_path / 'ids.npy'
        np.save(path, source[None, :])
        kwargs = dict(tokens=path)
    else:
        encoder = SimpleNamespace(encode=lambda content: source.tolist())
        monkeypatch.setattr('mini_llm.model_loading._load_native_tokenizer',
                            lambda checkpoint: (encoder, checkpoint / 'tokenizer.json'))
        if mode == 'text':
            path = tmp_path / 'input.txt'
            path.write_text('fixed test input')
            kwargs = dict(text=path)
        else:
            kwargs = dict(example_text='fixed test input')
    count = min(length, model.config.context_length + 1)
    canonical = np.ascontiguousarray(source[None, :count], dtype=np.int64)
    identity = dict(shape=[1, count], sha256=hashlib.sha256(canonical.tobytes()).hexdigest(),
                    prediction_positions=count-1)
    snapshot = inspect(root, **kwargs)
    convolution = inspect(root, study='convolution',
                          options=dict(layer=0, position=3, lag=1, group=0), **kwargs)
    assert snapshot['input_tokens'] == convolution['input_tokens'] == identity
    assert snapshot['prediction']['token_sha256'] == identity['sha256']
    assert 'prediction' not in convolution
    if mode == 'example_text':
        assert snapshot['sample_prefix'] == convolution['sample_prefix'] == dict(
            tokens=count, original_tokens=length)
    assert not snapshot['flags'] and not convolution['flags']
    np.testing.assert_array_equal(source, original)
    assert all(path.read_bytes() == contents for path, contents in files.items())
    _assert_parameters_unchanged(saved)
