"""Exact contracts for opt-in batched sparse QSA; no numerical tolerances."""
from collections import Counter
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from mini_llm.backend import BACKEND_NAME, asnumpy, xp
from mini_llm.external import qwen4exp_attention as attention_module
from mini_llm.external import qwen4exp_hoststate as hoststate
from mini_llm.external import qwen4exp_prefill as prefill_module
from mini_llm.external.qwen4exp_attention import QSAConfig, Qwen4ExpAttention
from mini_llm.external.qwen4exp_prefill import _qsa
from mini_llm.ops import qsa_sparse_prefill_gpu as sparse
from mini_llm.ops.quantized_linear import packed_to_device, quantized_linear
from test_qwen4exp_chunked_prefill import gpu_packed


pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(BACKEND_NAME != 'cupy', reason='CuPy required'),
]


@pytest.mark.parametrize('width', [17, 2051])
@pytest.mark.parametrize('heads', [4, 24])
@pytest.mark.parametrize('rows', [1, 3, 8])
def test_selected_attention_batched_exact(width, heads, rows):
    rng = np.random.default_rng(5600 + rows + heads + width)

    def random(shape):
        return xp.ascontiguousarray(xp.asarray(rng.normal(size=shape), dtype=xp.float32))

    q = random((rows, heads, 256))
    qg = random((rows, heads, 512))
    keys = random((rows, 2, width, 256))
    values = random((rows, 2, width, 256))
    expected = sparse.selected_attention(q, qg, keys, values, .0625)
    actual = sparse.selected_attention_batched(q, qg, keys, values, .0625)
    assert isinstance(actual, xp.ndarray)
    assert actual.shape == q.shape
    assert actual.dtype == xp.float32
    np.testing.assert_array_equal(asnumpy(actual), asnumpy(expected))


@pytest.mark.parametrize('policy', ['ggml_cpu', 'strata'])
@pytest.mark.parametrize('start,width', [(2048, 2048), (2051, 2051),
                                        (2052, 2051), (4096, 2051)])
@pytest.mark.parametrize('kind', ['random', 'zeros', 'near_ties'])
@pytest.mark.parametrize('rows', [1, 3, 8])
def test_select_batch_exact_causal_ids(monkeypatch, policy, start, width, kind, rows):
    monkeypatch.setenv('MINI_LLM_QSA_NATIVE_SELECT', '0')
    block_size = 4
    # Extra future columns deliberately carry huge scores: only each row's
    # causal prefix is eligible, even when a later row completes that block.
    blocks = (start + rows + block_size - 1) // block_size + 2
    rng = np.random.default_rng(5601 + start + rows)
    if kind == 'random':
        scores = rng.normal(size=(rows, blocks)).astype(np.float32)
    elif kind == 'zeros':
        scores = np.zeros((rows, blocks), dtype=np.float32)
    else:
        one = np.float32(1)
        neighbors = np.array([np.nextafter(one, np.float32(0)), one,
                              np.nextafter(one, np.float32(2))], dtype=np.float32)
        scores = rng.choice(neighbors, size=(rows, blocks))
    expected = []
    tails = []
    for row in range(rows):
        n = start + row + 1
        completed, tail = divmod(n, block_size)
        if tail:
            scores[row, completed] += np.float32(1e9)
        scores[row, completed + bool(tail):] = np.float32(2e9)
        expanded = xp.asarray(np.repeat(scores[row], block_size)[:n])
        expected.append(asnumpy(attention_module.select_cells(expanded, width, policy)))
        tails.append(np.arange(completed * block_size, n, dtype=np.int64))
    actual = sparse.select_batch(xp.asarray(scores), start, width, block_size, policy)
    assert isinstance(actual, xp.ndarray)
    assert actual.dtype == xp.int64
    assert actual.shape == (rows, width)
    ids = asnumpy(actual)
    np.testing.assert_array_equal(ids, np.stack(expected))
    assert np.all(np.diff(ids, axis=1) > 0)
    for row in range(rows):
        assert ids[row, 0] >= 0
        assert ids[row, -1] < start + row + 1
        assert np.all(np.isin(tails[row], ids[row]))


def _packed_attention(d_model, heads, policy):
    c = QSAConfig(d_model, n_q_heads=heads, n_kv_heads=2, head_dim=256,
                  index_topk=2048, tie_policy=policy)
    shapes = dict(query_gate=(heads * 512, d_model), key=(512, d_model),
                  value=(512, d_model), output=(d_model, heads * 256),
                  index_query=(512, d_model), index_key=(128, d_model))
    callbacks = {}
    for i, (name, (n, k)) in enumerate(shapes.items()):
        device = packed_to_device(gpu_packed('IQ3_S', n, k, 5610 + i))

        def project(x, device=device):
            flat = xp.ascontiguousarray(x.reshape(-1, x.shape[-1]))
            return quantized_linear(flat, device).reshape(x.shape[:-1] + (device.shape[0],))

        project.packed_device_weight = device
        callbacks[name] = project
    return Qwen4ExpAttention(
        c, **callbacks, gamma_q=xp.ones(256, xp.float32),
        gamma_k=xp.ones(256, xp.float32), gamma_index_q=xp.ones(128, xp.float32),
        gamma_index_k=xp.ones(128, xp.float32), fast_decode=True,
        qsa_state_storage='host')


def _seed_states(attention, start, capacity):
    a, b = attention.create_state(capacity), attention.create_state(capacity)
    rng = np.random.default_rng(5620 + start)
    for name in ('keys', 'values', 'raw_index'):
        target = getattr(a, name)
        target[:start] = rng.normal(0, .1, target[:start].shape).astype(np.float32)
        getattr(b, name)[:] = target
    completed = start // attention.config.block_size
    a.pooled[:completed] = xp.asarray(
        rng.normal(0, .1, a.pooled[:completed].shape), dtype=xp.float32)
    b.pooled[:] = a.pooled
    a.length = b.length = start
    return a, b


def test_declined_dense_prefix_does_not_disable_sparse_tail(monkeypatch):
    from mini_llm.ops import qsa_prefill_gpu
    monkeypatch.setenv('MINI_LLM_QSA_SPARSE_PREFILL', 'batched')
    monkeypatch.setenv('MINI_LLM_QSA_WARP_DOTS', '1')
    monkeypatch.setenv('MINI_LLM_LINEAR_GPU_Q8', '1')
    attention = _packed_attention(256, 4, 'strata')
    a, b = _seed_states(attention, 2050, 2060)
    hidden = xp.asarray(np.random.default_rng(9112).normal(0, .1, (5, 256)), dtype=xp.float32)
    expected = xp.stack([attention.step(row, a, position=2050+i) for i, row in enumerate(hidden)])
    monkeypatch.setattr(qsa_prefill_gpu, 'try_qsa_chunk', lambda *args: None)
    actual = _qsa(SimpleNamespace(weights=None), 0, attention, hidden, b)
    np.testing.assert_array_equal(asnumpy(actual), asnumpy(expected))
    _assert_state_exact(a, b)
    assert attention.prefill_counters['qsa_prefill_reference_rows'] == 1
    assert attention.prefill_counters['qsa_prefill_sparse_batched_rows'] == 4


def _assert_state_exact(a, b):
    assert a.length == b.length
    for name in ('keys', 'values', 'raw_index', 'pooled'):
        np.testing.assert_array_equal(asnumpy(getattr(b, name)), asnumpy(getattr(a, name)),
                                      err_msg=name)


# Nine rows cross both block boundaries and the bounded selected-KV batch size.
# Production geometry uses short chunks to keep projection/attention cost bounded.
_CASES = [(start, 256, 4, 9, 'batched')
          for start in (2047, 2048, 2050, 2051, 2052, 4096)] + [
    (2050, 2560, 24, 3, 'batched'),
    (2052, 2560, 24, 3, 'batched'),
    (2052, 256, 4, 3, '0'),
    (2052, 256, 4, 3, '1'),
]


@pytest.mark.parametrize('policy', ['ggml_cpu', 'strata'])
@pytest.mark.parametrize('start,d_model,heads,rows,mode', _CASES)
def test_qsa_sparse_chunk_exact_state_ids_and_next_decode(
        monkeypatch, policy, start, d_model, heads, rows, mode):
    monkeypatch.setenv('MINI_LLM_QSA_SPARSE_PREFILL', '0')
    monkeypatch.setenv('MINI_LLM_QSA_WARP_DOTS', '1')
    monkeypatch.setenv('MINI_LLM_LINEAR_GPU_Q8', '1')
    monkeypatch.setenv('MINI_LLM_QSA_NATIVE_SELECT', '0')
    monkeypatch.setenv('MINI_LLM_QSA_FRONTEND_GRAPH', '0')
    attention = _packed_attention(d_model, heads, policy)
    a, b = _seed_states(attention, start, start + rows + 8)
    hidden = xp.asarray(np.random.default_rng(5630).normal(0, .1, (rows + 1, d_model)),
                        dtype=xp.float32)
    width = attention.config.index_topk + attention.config.block_size - 1
    expected_ids, actual_ids = [], []
    calls = {'selection': 0, 'batched_attention': 0, 'legacy_attention': 0}
    reference_select = attention_module.select_cells

    def record_reference(scores, selected_width, policy='ggml_cpu'):
        ids = reference_select(scores, selected_width, policy)
        expected_ids.append(asnumpy(ids).copy())
        return ids

    # Observe actual sequential selection rather than reconstructing scores.
    with monkeypatch.context() as reference_patch:
        reference_patch.setattr(attention_module, 'select_cells', record_reference)
        expected = xp.stack([attention.step(row, a, position=start + i)
                             for i, row in enumerate(hidden[:rows])])

    batch_select = sparse.select_batch
    batch_attention = sparse.selected_attention_batched
    legacy_attention = sparse.selected_attention

    def record_batch(scores, batch_start, selected_width, block_size, policy):
        assert mode == 'batched', 'batched selection must be explicitly enabled'
        ids = batch_select(scores, batch_start, selected_width, block_size, policy)
        calls['selection'] += 1
        actual_ids.extend(asnumpy(ids).copy())
        return ids

    def record_scalar(scores, selected_width, policy='ggml_cpu'):
        ids = reference_select(scores, selected_width, policy)
        actual_ids.append(asnumpy(ids).copy())
        return ids

    def record_batched_attention(*args, **kwargs):
        assert mode == 'batched', 'batched attention must be explicitly enabled'
        calls['batched_attention'] += 1
        return batch_attention(*args, **kwargs)

    def record_legacy_attention(*args, **kwargs):
        calls['legacy_attention'] += 1
        return legacy_attention(*args, **kwargs)

    monkeypatch.setattr(sparse, 'select_batch', record_batch)
    monkeypatch.setattr(sparse, 'selected_attention_batched', record_batched_attention)
    monkeypatch.setattr(sparse, 'selected_attention', record_legacy_attention)
    monkeypatch.setattr(sparse, 'select_cells', record_scalar)
    monkeypatch.setattr(attention_module, 'select_cells', record_scalar)
    monkeypatch.setenv('MINI_LLM_QSA_SPARSE_PREFILL', mode)
    model = SimpleNamespace(weights=None)
    pieces = []
    # Exercise repeated state commits as well as a chunk crossing dense/sparse.
    cuts = (0, rows - 1, rows)
    for begin, end in zip(cuts, cuts[1:]):
        result = _qsa(model, 0, attention, hidden[begin:end], b)
        assert result is not None
        pieces.append(result)
    np.testing.assert_array_equal(asnumpy(xp.concatenate(pieces)), asnumpy(expected))
    assert a.length == b.length == start + rows
    _assert_state_exact(a, b)
    assert len(expected_ids) == sum(start + i + 1 > width for i in range(rows))
    assert len(actual_ids) == len(expected_ids)
    for actual, expected_selection in zip(actual_ids, expected_ids):
        np.testing.assert_array_equal(actual, expected_selection)
    if mode == 'batched':
        assert calls['selection'] > 0
        assert calls['batched_attention'] > 0
    else:
        assert calls['selection'] == calls['batched_attention'] == 0
    if mode == '1':
        assert calls['legacy_attention'] > 0
    elif mode == '0':
        assert calls['legacy_attention'] == 0

    # Return to ordinary singleton decode and compare its committed state too.
    monkeypatch.setattr(attention_module, 'select_cells', reference_select)
    expected_next = attention.step(hidden[rows], a, position=start + rows)
    actual_next = attention.step(hidden[rows], b, position=start + rows)
    np.testing.assert_array_equal(asnumpy(actual_next), asnumpy(expected_next))
    assert a.length == b.length == start + rows + 1
    _assert_state_exact(a, b)


@pytest.mark.parametrize('start', [2047, 2048, 2051, 2052, 4096])
@pytest.mark.parametrize('rows', [1, 3, 8])
def test_score_batch_exact_causal_expansion(start, rows):
    rng = np.random.default_rng(5700 + start + rows)
    block_size = 4
    # Include blocks unavailable even to the final query.
    blocks = xp.asarray(rng.normal(size=((start + rows) // block_size + 3, 128)),
                        dtype=xp.float32)
    iq = xp.asarray(rng.normal(size=(rows, 4, 128)), dtype=xp.float32)
    dead = xp.asarray(rng.normal(size=128), dtype=xp.float32)
    actual = sparse.score_batch(iq, blocks, dead, start, block_size)
    assert actual.shape == (rows, len(blocks) + 1)
    assert actual.dtype == xp.float32
    for row in range(rows):
        n = start + row + 1
        completed, tail = divmod(n, block_size)
        expected = hoststate.block_scores(iq[row], blocks, completed, tail, dead, None)
        expected = xp.repeat(expected, block_size)[:n]
        expected[completed * block_size:] += xp.float32(1e9)
        expanded = xp.repeat(actual[row], block_size)
        np.testing.assert_array_equal(asnumpy(expanded[:n]), asnumpy(expected),
                                      err_msg=f'query={row}, n={n}')
        # Padding inside the causal tail block is masked later by select_batch;
        # all subsequent blocks must already be masked by score_batch.
        assert bool(xp.all(xp.isneginf(actual[row, completed + bool(tail):])))


@pytest.mark.parametrize('width', [17, 2051])
def test_batched_graph_stream_replay_eviction_and_cleanup(width):
    sparse.clear_batched_attention_cache()
    retained = []
    streams = [xp.cuda.Stream(non_blocking=True) for _ in range(3)]
    rng = np.random.default_rng(5710 + width)
    try:
        # Three stream keys force eviction from the two-owner cache. Revisit
        # both cached and evicted keys with different data and the same shape.
        owners = []
        for iteration, stream_index in enumerate((0, 0, 1, 2, 0, 2)):
            stream = streams[stream_index]
            with stream:
                def random(shape):
                    return xp.asarray(rng.normal(size=shape), dtype=xp.float32)

                q = random((3, 4, 256))
                qg = random((3, 4, 512))
                keys = random((3, 2, width, 256))
                values = random((3, 2, width, 256))
                # Ensure device-side producers run on this nondefault stream.
                q *= xp.float32(iteration + 1)
                expected = sparse.selected_attention(q, qg, keys, values, .0625)
                actual = sparse.selected_attention_batched(q, qg, keys, values, .0625)
                retained.append((actual, expected))
            if iteration == 0:
                owners = list(sparse._ATTENTION_GRAPHS.values())
            if iteration == 1:
                assert list(sparse._ATTENTION_GRAPHS.values()) == owners
            if iteration == 3:
                assert all(not owner.handles for owner in owners)
            assert len(sparse._ATTENTION_GRAPHS) <= 2

        remaining = list(sparse._ATTENTION_GRAPHS.values())
        # Cleanup itself must fence outstanding replay before destroying handles.
        sparse.clear_batched_attention_cache()
        assert not sparse._ATTENTION_GRAPHS
        assert all(not owner.handles for owner in remaining)
        sparse.clear_batched_attention_cache()  # Idempotent.
        for stream in streams:
            stream.synchronize()
        for actual, expected in retained:
            np.testing.assert_array_equal(asnumpy(actual), asnumpy(expected))
        # Recreate after explicit cleanup, without invalidating retained outputs.
        with streams[0]:
            recreated = sparse.selected_attention_batched(q, qg, keys, values, .0625)
        streams[0].synchronize()
        np.testing.assert_array_equal(asnumpy(recreated), asnumpy(expected))
        for actual, reference in retained:
            np.testing.assert_array_equal(asnumpy(actual), asnumpy(reference))
    finally:
        for stream in streams:
            stream.synchronize()
        sparse.clear_batched_attention_cache()


def _synthetic_attention():
    # Elementwise projections avoid GEMM/GEMV reduction differences and expensive
    # weight construction; all hidden rows still produce distinct Q/K/V/indexes.
    c = QSAConfig(256, n_q_heads=4, n_kv_heads=2, tie_policy='strata')
    sizes = dict(query_gate=2048, key=512, value=512, output=256,
                 index_query=512, index_key=128)
    callbacks = {}
    for index, (name, size) in enumerate(sizes.items()):
        ids = xp.arange(size) % (1024 if name == 'output' else 256)

        def project(x, ids=ids, factor=xp.float32((index + 1) / 16)):
            return xp.ascontiguousarray(x[..., ids] * factor)

        callbacks[name] = project
    return Qwen4ExpAttention(
        c, **callbacks, gamma_q=xp.ones(256, xp.float32),
        gamma_k=xp.ones(256, xp.float32), gamma_index_q=xp.ones(128, xp.float32),
        gamma_index_k=xp.ones(128, xp.float32), fast_decode=True,
        qsa_state_storage='host')


@pytest.mark.slow
@pytest.mark.parametrize(('chunk_size', 'wide'), [
    (256, False), (512, False), (1024, False), (2048, False), (4096, False),
    (256, True), (4096, True),
])
def test_large_chunk_boundary_exact_state_and_next_decode(monkeypatch, chunk_size, wide):
    monkeypatch.setenv('MINI_LLM_QSA_SPARSE_PREFILL', 'batched')
    monkeypatch.setenv('MINI_LLM_QSA_WIDE_SELECT', str(int(wide)))
    monkeypatch.setenv('MINI_LLM_QSA_WARP_DOTS', '1')
    monkeypatch.setenv('MINI_LLM_QSA_NATIVE_SELECT', '0')
    monkeypatch.setenv('MINI_LLM_QSA_FRONTEND_GRAPH', '0')
    attention = _synthetic_attention()
    start = 2047
    a, b = _seed_states(attention, start, start + chunk_size + 2)
    hidden = xp.asarray(np.random.default_rng(5720).normal(0, .1, (chunk_size + 1, 256)),
                        dtype=xp.float32)
    try:
        expected = xp.stack([attention.step(row, a, position=start + i)
                             for i, row in enumerate(hidden[:-1])])
        actual = _qsa(SimpleNamespace(weights=None), 0, attention, hidden[:-1], b)
        np.testing.assert_array_equal(asnumpy(actual), asnumpy(expected))
        assert a.length == b.length == start + chunk_size
        _assert_state_exact(a, b)
        counters = attention.prefill_counters
        assert counters['qsa_prefill_sparse_batched_rows'] == chunk_size - 4
        assert counters['qsa_prefill_sparse_batched_calls'] == 1
        selections = counters['qsa_prefill_selection_batches']
        attention_batches = counters['qsa_prefill_attention_graph_batches']
        assert 0 < selections <= attention_batches
        assert (selections < attention_batches) == wide
        expected_next = attention.step(hidden[-1], a, position=a.length)
        actual_next = attention.step(hidden[-1], b, position=b.length)
        np.testing.assert_array_equal(asnumpy(actual_next), asnumpy(expected_next))
        assert a.length == b.length == start + chunk_size + 1
        _assert_state_exact(a, b)
    finally:
        sparse.clear_batched_attention_cache()


def test_packed_intermediate_projections_rotations_and_gather_exact(monkeypatch):
    monkeypatch.setenv('MINI_LLM_QSA_SPARSE_PREFILL', 'batched')
    monkeypatch.setenv('MINI_LLM_QSA_WARP_DOTS', '1')
    monkeypatch.setenv('MINI_LLM_LINEAR_GPU_Q8', '1')
    monkeypatch.setenv('MINI_LLM_QSA_NATIVE_SELECT', '0')
    monkeypatch.setenv('MINI_LLM_QSA_FRONTEND_GRAPH', '0')
    attention = _packed_attention(256, 4, 'ggml_cpu')
    start, rows = 2052, 9
    a, b = _seed_states(attention, start, start + rows + 2)
    hidden = xp.asarray(np.random.default_rng(5730).normal(0, .1, (rows + 1, 256)),
                        dtype=xp.float32)
    expected, actual = {}, {}
    phase = expected
    pending = {}

    def save(name, value):
        phase.setdefault(name, []).append(asnumpy(value).copy())

    # Hook only query/key/index-query norms, not pooled/dead-index norms.
    for index, name in enumerate(('q', 'k', 'iq')):
        forward = attention.norms[index].forward

        def normalized(value, forward=forward, name=name):
            result = forward(value)
            save('normalized_' + name, result.reshape(-1, result.shape[-1]))
            pending[id(result)] = name
            return result

        monkeypatch.setattr(attention.norms[index], 'forward', normalized)

    reference_rotate = attention._rotate
    batch_rotate = sparse._rotate

    def rotated(value, position):
        name = pending.pop(id(value), None)
        result = reference_rotate(value, position)
        if name is not None:
            save('rotated_' + name, result.reshape(-1, result.shape[-1]))
        return result

    def rotated_batch(owner, value, positions, end):
        name = pending.pop(id(value), None)
        result = batch_rotate(owner, value, positions, end)
        if name is not None:
            save('rotated_' + name, result.reshape(-1, result.shape[-1]))
        return result

    monkeypatch.setattr(attention, '_rotate', rotated)
    monkeypatch.setattr(sparse, '_rotate', rotated_batch)
    project = attention._project

    def reference_project(name, value, **kwargs):
        result = project(name, value, **kwargs)
        if name != 'output':
            save(name, result.reshape(1, -1))
        return result

    with monkeypatch.context() as reference_patch:
        reference_patch.setattr(attention, '_project', reference_project)
        output = xp.stack([attention.step(row, a, position=start + i)
                           for i, row in enumerate(hidden[:-1])])
    phase = actual
    paths = dict(attn_q='query_gate', attn_k='key', attn_v='value',
                 **{'indexer.k_proj': 'index_key', 'indexer.q_proj': 'index_query'})
    batch_project = prefill_module._project

    def projected(model, projection, name, value):
        result = batch_project(model, projection, name, value)
        key = paths.get(name.removeprefix('blk.0.').removesuffix('.weight'))
        if key is not None:
            save(key, result.reshape(-1, result.shape[-1]))
        return result

    monkeypatch.setattr(prefill_module, '_project', projected)
    select = sparse.select_batch
    attend = sparse.selected_attention_batched
    selections = []
    checked_rows = 0

    def selected(*args, **kwargs):
        ids = select(*args, **kwargs)
        selections.append(asnumpy(ids).copy())
        return ids

    def gathered(q, qg, keys, values, scale):
        nonlocal checked_rows
        ids = selections.pop(0)
        for name, value in (('keys', keys), ('values', values)):
            direct = getattr(a, name)[ids].transpose(0, 2, 1, 3)
            np.testing.assert_array_equal(asnumpy(value), direct,
                                          err_msg=f'gathered {name}, row={checked_rows}')
        checked_rows += len(ids)
        return attend(q, qg, keys, values, scale)

    monkeypatch.setattr(sparse, 'select_batch', selected)
    monkeypatch.setattr(sparse, 'selected_attention_batched', gathered)
    try:
        result = _qsa(SimpleNamespace(weights=None), 0, attention, hidden[:-1], b)
        # Ordered checks report the earliest observed projection/normalization/
        # rotation divergence before the final output comparison.
        stages = ['query_gate', 'key', 'value', 'index_key', 'index_query']
        stages += [prefix + name for prefix in ('normalized_', 'rotated_')
                   for name in ('q', 'k', 'iq')]
        assert set(expected) == set(actual) == set(stages)
        for name in stages:
            np.testing.assert_array_equal(np.concatenate(actual[name]),
                                          np.concatenate(expected[name]), err_msg=name)
        assert checked_rows == rows
        assert not selections
        assert not pending
        np.testing.assert_array_equal(asnumpy(result), asnumpy(output))
        _assert_state_exact(a, b)
        # Remove recording hooks for the ordinary next-decode comparison.
        monkeypatch.setattr(attention, '_rotate', reference_rotate)
        expected_next = attention.step(hidden[-1], a, position=a.length)
        actual_next = attention.step(hidden[-1], b, position=b.length)
        np.testing.assert_array_equal(asnumpy(actual_next), asnumpy(expected_next))
        _assert_state_exact(a, b)
    finally:
        sparse.clear_batched_attention_cache()


@pytest.mark.parametrize('reason', ['disabled', 'unsupported_state', 'unsupported_position',
                                   'unsupported_geometry', 'resource_limit'])
def test_sparse_prefill_reason_counter_without_execution(monkeypatch, reason):
    monkeypatch.setenv('MINI_LLM_QSA_SPARSE_PREFILL', 'batched')
    config = QSAConfig(256, n_q_heads=4, n_kv_heads=2)
    state = SimpleNamespace(qsa_state_storage='host', length=2052, max_length=2054)
    # These are preflight gate tests: no projection/cache allocation is needed.
    attention = SimpleNamespace(config=config, fast_decode=True, _state=lambda state: None)
    model = SimpleNamespace(weights=None)
    if reason == 'disabled':
        monkeypatch.setenv('MINI_LLM_QSA_SPARSE_PREFILL', '0')
    elif reason == 'unsupported_state':
        state.qsa_state_storage = 'device'
    elif reason == 'unsupported_position':
        state.length = 2047
    elif reason == 'unsupported_geometry':
        attention.config = replace(config, head_dim=128)
    elif reason == 'resource_limit':
        attention.config = replace(config, n_q_heads=24, n_kv_heads=24)

    def unexpected(*args, **kwargs):
        pytest.fail('preflight rejection must not enter _try_batched')

    monkeypatch.setattr(sparse, '_try_batched', unexpected)
    assert sparse.try_sparse_qsa_chunk(model, 0, attention, xp.zeros((1, 256), xp.float32), state) is None
    assert attention.prefill_counters == Counter({
        'qsa_prefill_sparse_attempts': 1, 'qsa_prefill_sparse_' + reason: 1})
    assert state.length == (2047 if reason == 'unsupported_position' else 2052)


@pytest.mark.parametrize('executor', [False, True])
def test_sparse_execution_error_propagates_and_counter_owner(monkeypatch, executor):
    monkeypatch.setenv('MINI_LLM_QSA_SPARSE_PREFILL', 'batched')
    attention = SimpleNamespace(config=QSAConfig(256, n_q_heads=4, n_kv_heads=2),
                                fast_decode=True, _state=lambda state: None,
                                prefill_counters=Counter())
    model = SimpleNamespace(weights=None)
    if executor:
        model.expert_executor = SimpleNamespace(counters=Counter())
    counters = model.expert_executor.counters if executor else attention.prefill_counters
    assert sparse._stats(model, attention) is counters
    state = SimpleNamespace(qsa_state_storage='host', length=2052, max_length=2054)
    error = RuntimeError('injected sparse execution failure')

    def fail(*args, **kwargs):
        raise error

    def no_fallback(*args, **kwargs):
        pytest.fail('execution error must propagate, not fall back to singleton attention')

    attention.forward = no_fallback
    monkeypatch.setattr(sparse, '_try_batched', fail)
    with pytest.raises(RuntimeError, match='injected sparse execution failure') as caught:
        _qsa(model, 0, attention, xp.zeros((1, 256), xp.float32), state)
    assert caught.value is error
    assert counters == Counter({'qsa_prefill_sparse_attempts': 1,
                                'qsa_prefill_sparse_execution_errors': 1})
    assert state.length == 2052
    if executor:
        assert not attention.prefill_counters


def test_sparse_prompt_checkpoint_restore_and_batched_suffix_exact(monkeypatch):
    from mini_llm.external.qwen4exp_model import Qwen4ExpGenerationState
    from mini_llm.external.qwen4exp_prompt_checkpoint import PromptCheckpoint

    monkeypatch.setenv('MINI_LLM_QSA_SPARSE_PREFILL', 'batched')
    monkeypatch.setenv('MINI_LLM_QSA_WARP_DOTS', '1')
    monkeypatch.setenv('MINI_LLM_LINEAR_GPU_Q8', '1')
    monkeypatch.setenv('MINI_LLM_QSA_NATIVE_SELECT', '0')
    monkeypatch.setenv('MINI_LLM_QSA_FRONTEND_GRAPH', '0')
    attention = _packed_attention(256, 4, 'strata')
    start, prompt_rows, suffix_rows = 2051, 3, 4
    capacity = start + prompt_rows + suffix_rows + 2
    a, b = _seed_states(attention, start, capacity)
    model = SimpleNamespace(weights=None)
    state = Qwen4ExpGenerationState(object(), capacity, {}, {0: b}, {}, length=start)
    rng = np.random.default_rng(5740)
    prompt = xp.asarray(rng.normal(0, .1, (prompt_rows, 256)), dtype=xp.float32)
    branch = xp.asarray(rng.normal(0, .1, (3, 256)), dtype=xp.float32)
    suffix = xp.asarray(rng.normal(0, .1, (suffix_rows + 1, 256)), dtype=xp.float32)

    def no_fallback(*args, **kwargs):
        pytest.fail('checkpoint replay must use batched sparse attention')

    monkeypatch.setattr(attention, 'forward', no_fallback)
    monkeypatch.setattr(sparse, 'selected_attention', no_fallback)
    try:
        expected_prompt = xp.stack([attention.step(row, a, position=a.length) for row in prompt])
        actual_prompt = _qsa(model, 0, attention, prompt, b)
        state.length = b.length
        np.testing.assert_array_equal(asnumpy(actual_prompt), asnumpy(expected_prompt))
        _assert_state_exact(a, b)
        assert b.staged_prefix_length > 0
        tokens = list(range(state.length))
        checkpoint = PromptCheckpoint.capture(state, tokens, actual_prompt[-1])
        assert checkpoint is not None

        # Decode once, then continue that branch in a short batched chunk so
        # restore must invalidate a genuinely live contiguous staging cache.
        attention.step(branch[0], b, position=b.length)
        state.length = b.length
        _qsa(model, 0, attention, branch[1:], b)
        state.length = b.length
        assert state.length == len(tokens) + len(branch)
        assert b.staged_prefix_length > 0
        consumed = tokens + [90001, 90002, 90003]
        incoming = tokens + [91001, 91002, 91003, 91004]
        restored = checkpoint.restore(state, incoming, consumed)
        assert restored is not None
        np.testing.assert_array_equal(asnumpy(restored), asnumpy(actual_prompt[-1]))
        assert state.length == b.length == a.length == len(tokens)
        assert b.staged_prefix_length == 0

        # Four replay rows overwrite all three discarded branch rows and its
        # completed pooled block, making full-capacity state equality meaningful.
        expected = xp.stack([attention.step(row, a, position=a.length) for row in suffix[:-1]])
        actual = _qsa(model, 0, attention, suffix[:-1], b)
        state.length = b.length
        np.testing.assert_array_equal(asnumpy(actual), asnumpy(expected))
        assert state.length == a.length == len(tokens) + suffix_rows
        _assert_state_exact(a, b)
        assert attention.prefill_counters['qsa_prefill_sparse_batched_calls'] == 3
        assert attention.prefill_counters['qsa_prefill_sparse_batched_rows'] == prompt_rows + 2 + suffix_rows
        expected_next = attention.step(suffix[-1], a, position=a.length)
        actual_next = attention.step(suffix[-1], b, position=b.length)
        state.length = b.length
        np.testing.assert_array_equal(asnumpy(actual_next), asnumpy(expected_next))
        assert state.length == a.length == len(tokens) + suffix_rows + 1
        _assert_state_exact(a, b)
    finally:
        sparse.clear_batched_attention_cache()


def test_sparse_large_history_bounded_selected_union_exact(monkeypatch):
    monkeypatch.setenv('MINI_LLM_QSA_SPARSE_PREFILL', 'batched')
    monkeypatch.setenv('MINI_LLM_QSA_WARP_DOTS', '1')
    monkeypatch.setenv('MINI_LLM_LINEAR_GPU_Q8', '1')
    monkeypatch.setenv('MINI_LLM_QSA_NATIVE_SELECT', '0')
    monkeypatch.setenv('MINI_LLM_QSA_FRONTEND_GRAPH', '0')
    attention = _packed_attention(256, 4, 'strata')
    start, rows = 17000, 3
    a, b = _seed_states(attention, start, start + rows + 2)
    c = attention.config
    width = c.index_topk + c.block_size - 1
    kv_row_bytes = c.n_kv_heads * c.head_dim * np.dtype(np.float32).itemsize * 2
    assert (start + rows) * kv_row_bytes > 64 << 20
    hidden = xp.asarray(np.random.default_rng(5750).normal(0, .1, (rows + 1, 256)),
                        dtype=xp.float32)
    expected_ids, actual_ids = [], []
    reference_select = attention_module.select_cells
    batch_select = sparse.select_batch

    def record_reference(scores, selected_width, policy='ggml_cpu'):
        ids = reference_select(scores, selected_width, policy)
        expected_ids.append(asnumpy(ids).copy())
        return ids

    def record_batch(*args, **kwargs):
        ids = batch_select(*args, **kwargs)
        actual_ids.extend(asnumpy(ids).copy())
        return ids

    def no_fallback(*args, **kwargs):
        pytest.fail('bounded selected-union path must not use sequential attention')

    try:
        with monkeypatch.context() as reference_patch:
            reference_patch.setattr(attention_module, 'select_cells', record_reference)
            expected = xp.stack([attention.step(row, a, position=a.length) for row in hidden[:-1]])
        model = SimpleNamespace(weights=None)
        counters = sparse._stats(model, attention)
        before = counters.copy()
        with monkeypatch.context() as candidate_patch:
            candidate_patch.setattr(sparse, 'select_batch', record_batch)
            candidate_patch.setattr(attention, 'step', no_fallback)
            candidate_patch.setattr(attention, 'forward', no_fallback)
            candidate_patch.setattr(sparse, 'selected_attention', no_fallback)
            actual = _qsa(model, 0, attention, hidden[:-1], b)
        np.testing.assert_array_equal(asnumpy(actual), asnumpy(expected))
        assert a.length == b.length == start + rows
        _assert_state_exact(a, b)
        assert len(actual_ids) == len(expected_ids) == rows
        np.testing.assert_array_equal(np.stack(actual_ids), np.stack(expected_ids))
        delta = counters - before
        assert delta['qsa_prefill_sparse_batched_calls'] == 1
        assert delta['qsa_prefill_sparse_batched_rows'] == rows
        assert delta['qsa_prefill_selection_batches'] == 1
        assert delta['qsa_prefill_selection_batch_readbacks'] == 1
        assert delta['qsa_prefill_attention_graph_batches'] == 1
        h2d = delta['qsa_prefill_h2d_bytes']
        old_ids = np.unique(np.stack(actual_ids))
        old_ids = old_ids[old_ids < start]
        assert len(old_ids) <= width * rows
        # Besides selected KV, this path uploads at most an incomplete raw
        # index block and one dead-index vector; never the full old KV history.
        index_bytes = ((start % c.block_size) + 1) * c.index_dim * 4
        assert 0 < h2d <= len(old_ids) * kv_row_bytes + index_bytes
        assert h2d <= width * rows * kv_row_bytes + index_bytes
        assert h2d < start * kv_row_bytes
        assert delta['qsa_prefill_sparse_execution_errors'] == 0
        expected_next = attention.step(hidden[-1], a, position=a.length)
        actual_next = attention.step(hidden[-1], b, position=b.length)
        np.testing.assert_array_equal(asnumpy(actual_next), asnumpy(expected_next))
        assert a.length == b.length == start + rows + 1
        _assert_state_exact(a, b)
    finally:
        sparse.clear_batched_attention_cache()
