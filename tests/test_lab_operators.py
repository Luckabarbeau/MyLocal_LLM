import json
from contextlib import ExitStack
from types import SimpleNamespace

import numpy as np
import pytest

from devtools.diagnostics.model_lab import attention_profile, convolution_profile, instrument
from mini_llm.ops.grouped_dynamic_convolution import GroupedDynamicCausalConvolution


def test_native_lags_and_cancellation():
    from mini_llm.backend import RandomStream
    conv = GroupedDynamicCausalConvolution(4, 2, 1, 3, .02, RandomStream(3), 'conv', 'float32')
    conv.W_qk.data.fill(0)
    conv.bias.data[:] = np.arctanh([.5, -.5])
    conv.W_temporal.data[:] = [[2, 2, -2, -2], [-2, -2, 2, 2]]
    x = np.ones((1, 6, 4), np.float32)
    docs = np.array([[0, 0, 0, 1, 1, 1]])
    valid = np.array([[True, True, True, True, False, True]])
    expected = conv.forward(x, documents=docs, valid=valid, return_cache=False)
    block = SimpleNamespace(conv=conv, attention=SimpleNamespace(forward=None),
                            conv_ffn=SimpleNamespace(forward=None), moe=SimpleNamespace(forward=None))
    model = SimpleNamespace(config=SimpleNamespace(is_model_d=True), blocks=[block])
    report = {}
    with ExitStack() as stack:
        instrument(stack, model, report)
        actual, cache = conv.forward(x, documents=docs, valid=valid)
        assert cache[0] is x
        np.testing.assert_array_equal(actual, expected)
    a, b = report['convolution']
    assert [a['active_pairs'], b['active_pairs']] == [2, 2]
    assert a['kernel_mean'] == pytest.approx(1/np.sqrt(2))
    assert b['kernel_mean'] == pytest.approx(-1/np.sqrt(2))
    assert b['kernel_negative_fraction'] == 1
    assert [a['output_energy'], b['output_energy']] == pytest.approx([4, 4])
    summary, = report['convolution_outputs']
    assert summary['reconstructed'] and summary['output_energy'] == pytest.approx(4)
    assert summary['cancellation'] == pytest.approx(.5)
    json.dumps(report, allow_nan=False)
    with pytest.raises(ValueError, match='reconstructed convolution'):
        convolution_profile('conv', conv, x, conv._project(x), docs, valid, expected + 1, report)


def test_sparse_phase_mass_is_not_transport():
    module = SimpleNamespace(n_local_heads=0, sparse_phases=[1], sparse_stride=2, scale=1.)
    q = np.zeros((1, 5, 1, 1), np.float32)
    v = np.array([99, 0, 99, 4, 99], np.float32).reshape(q.shape)
    out = np.array([0, 0, 0, 2, 0], np.float32).reshape(q.shape)
    cache = dict(q=q, k=q, v=v, out=out, docs=np.array([[0, 0, 0, 0, 1]]))
    positions = []
    head, = attention_profile('att', module, cache, True, positions)
    assert head['active_queries'] == 3 and head['selected_positions'] == 2
    assert [r['position'] for r in positions] == [1, 3]
    assert [r['mass'] for r in positions] == pytest.approx([5/6, 1/6])
    assert [r['transport_share'] for r in positions] == [0, 1]
    assert head['transport_distance'] == head['reconstruction_max_abs'] == 0
    json.dumps([head, *positions], allow_nan=False)
    out[0, 4] = 1
    with pytest.raises(ValueError, match='reconstructed attention'):
        list(attention_profile('att', module, cache, True))
    module.sparse_phases = [5]
    module.sparse_stride = 6
    out.fill(0)
    empty, = attention_profile('att', module, cache, True)
    assert empty['active_queries'] == empty['selected_positions'] == 0
