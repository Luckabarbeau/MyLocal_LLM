"""Opt-in source arithmetic/radix policy; canonical FP32 decode state stays exact."""
from types import SimpleNamespace

import numpy as np
import pytest

from mini_llm.backend import BACKEND_NAME, asnumpy, xp
from mini_llm.ops import native_qsa_prefill as native
from mini_llm.ops import qsa_prefill_gpu as dense
from mini_llm.ops import qsa_sparse_prefill_gpu as sparse
from mini_llm.external.qwen4exp_prefill import _qsa
from test_native_qsa_prefill import quantize, unpage
from test_qsa_sparse_batched import _packed_attention, _seed_states, _assert_state_exact

pytestmark = [pytest.mark.gpu,
              pytest.mark.skipif(BACKEND_NAME != 'cupy', reason='CuPy required')]


@pytest.fixture(autouse=True)
def policy(monkeypatch):
    monkeypatch.setenv('MINI_LLM_QSA_PROMPT_ATTN', '0')
    monkeypatch.setenv('MINI_LLM_QSA_SOURCE_SCORES', '0')
    monkeypatch.setenv('MINI_LLM_QSA_SOURCE_SELECT', '0')
    monkeypatch.setenv('MINI_LLM_QSA_SPARSE_PREFILL', 'batched')
    monkeypatch.setenv('MINI_LLM_QSA_WARP_DOTS', '1')
    monkeypatch.setenv('MINI_LLM_LINEAR_GPU_Q8', '1')
    monkeypatch.setenv('MINI_LLM_QSA_NATIVE_SELECT', '0')
    monkeypatch.setenv('MINI_LLM_QSA_FRONTEND_GRAPH', '0')


def test_source_cache_quantization_and_native_oracle():
    rng = np.random.default_rng(771)
    keys = rng.normal(size=(2073, 2, 256)).astype(np.float32)
    values = rng.normal(size=keys.shape).astype(np.float32)
    keys[0] = 0
    keys[1, 0, :64] = 1e-9
    values[2, 0, :64] = 0
    values[2, 0, :5] = [127, .5, 1.5, -.5, -1.5]
    cache = dense._source_prompt_cache(xp.asarray(keys), xp.asarray(values))
    for a, name in ((keys, 'k'), (values, 'v')):
        codes, scales = quantize(a)
        np.testing.assert_array_equal(unpage(xp, cache, name, len(keys)), codes)
        np.testing.assert_array_equal(unpage(xp, cache, name+'_scale', len(keys)), scales)
    oracle = native.allocate_cache(519)
    native.kv_append(xp.asarray(keys), xp.asarray(values), 0, oracle)
    q = xp.asarray(rng.normal(size=(2, 24, 256)), dtype=xp.float32)
    qg = xp.asarray(rng.normal(size=(2, 24, 512)), dtype=xp.float32)
    ids = xp.stack((xp.arange(21, 2072), xp.arange(22, 2073))).astype(xp.int32)
    steps = xp.asarray(native.make_steps(2071, 2))
    expected = native.prompt_attn_batch_gated(q, oracle, ids, steps, qg, check=True)
    got = dense._source_prompt_attention(q, qg, cache, ids, 2071)
    assert got.dtype == xp.float32
    np.testing.assert_array_equal(asnumpy(got).reshape(2, -1), asnumpy(expected).astype(np.float32))


@pytest.mark.parametrize('tie_policy', ['ggml_cpu', 'strata'])
@pytest.mark.parametrize('start,rows', [(3, 5), (2050, 5), (4096, 9)])
def test_source_dispatch_state_selection_and_next_decode(monkeypatch, tie_policy, start, rows):
    attention = _packed_attention(256, 24, tie_policy)
    a, b = _seed_states(attention, start, start+rows+2)
    hidden = xp.asarray(np.random.default_rng(772).normal(0, .1, (rows+1, 256)), dtype=xp.float32)
    model = SimpleNamespace(weights=None)
    expected_ids, actual_ids = [], []
    select = sparse.select_batch

    def record(target):
        def call(*args):
            ids = select(*args)
            target.extend(asnumpy(ids))
            return ids
        return call

    monkeypatch.setattr(sparse, 'select_batch', record(expected_ids))
    _qsa(model, 0, attention, hidden[:rows], a)
    monkeypatch.setenv('MINI_LLM_QSA_PROMPT_ATTN', 'source')
    # Source all-cell attention must not require the FP32 warp-dots opt-in.
    monkeypatch.setenv('MINI_LLM_QSA_WARP_DOTS', '0')
    monkeypatch.setattr(sparse, 'select_batch', record(actual_ids))
    calls = []
    source_attention = dense._source_prompt_attention

    def checked(q, qg, cache, ids, pos):
        expected = native.prompt_attn_batch_gated(
            xp.ascontiguousarray(q), cache, xp.ascontiguousarray(ids, dtype=xp.int32),
            xp.asarray(native.make_steps(pos, len(q))), xp.ascontiguousarray(qg), check=True)
        got = source_attention(q, qg, cache, ids, pos)
        np.testing.assert_array_equal(asnumpy(got).reshape(len(q), -1),
                                      asnumpy(expected).astype(np.float32))
        calls.append((pos, len(q)))
        return got

    def forbidden(*args, **kwargs):
        pytest.fail('source opt-in must not gather FP32 selected K/V or run FP32 attention')

    monkeypatch.setattr(dense, '_source_prompt_attention', checked)
    monkeypatch.setattr(sparse, '_source_prompt_attention', checked)
    monkeypatch.setattr(sparse, 'selected_attention_batched', forbidden)
    monkeypatch.setattr(sparse, 'gather_batch', forbidden)
    monkeypatch.setattr(dense, 'attention_chunk', forbidden)
    before = attention.prefill_counters.copy()
    got = _qsa(model, 0, attention, hidden[:rows], b)
    assert bool(xp.all(xp.isfinite(got)))
    assert sum(n for _, n in calls) == rows
    np.testing.assert_array_equal(actual_ids, expected_ids)
    _assert_state_exact(a, b)
    # Quantize each cell once per dispatched chunk, not once per query/batch.
    assert (attention.prefill_counters['qsa_prefill_source_quantized_cells']
            - before['qsa_prefill_source_quantized_cells']) == sum(pos+n for pos, n in
                ([(start, 2051-start), (2051, start+rows-2051)]
                 if start < 2051 < start+rows else [(start, rows)]))
    monkeypatch.setenv('MINI_LLM_QSA_WARP_DOTS', '1')
    expected_next = attention.step(hidden[-1], a, position=a.length)
    actual_next = attention.step(hidden[-1], b, position=b.length)
    np.testing.assert_array_equal(asnumpy(actual_next), asnumpy(expected_next))
    _assert_state_exact(a, b)


@pytest.mark.parametrize('wide_select', ['0', '1'])
@pytest.mark.parametrize('rows', [1, 127, 128, 129, 257])
def test_source_attention_selection_slabs_exact_vs_old_tiles(monkeypatch, wide_select, rows):
    monkeypatch.setenv('MINI_LLM_QSA_PROMPT_ATTN', 'source')
    monkeypatch.setenv('MINI_LLM_QSA_WIDE_SELECT', wide_select)
    start = 4096
    attention = _packed_attention(256, 24, 'strata')
    a, b = _seed_states(attention, start, start+rows+1)
    hidden = xp.asarray(np.random.default_rng(773).normal(0, .1, (rows, 256)), dtype=xp.float32)
    model = SimpleNamespace(weights=None)
    source_attention = sparse._source_prompt_attention
    # Previous source attention used the FP32 gathered-workspace query tile.
    width = attention.config.index_topk + attention.config.block_size - 1
    old_tile = min(16, (64 << 20)//(4*width*2*256*4),
                   (32 << 20)//(((start+rows)//4)*128*4))
    old_calls = []

    def tiled(q, qg, cache, ids, pos):
        pieces = []
        for begin in range(0, len(q), old_tile):
            stop = min(len(q), begin+old_tile)
            pieces.append(source_attention(q[begin:stop], qg[begin:stop], cache,
                                           ids[begin:stop], pos+begin))
            old_calls.append((pos+begin, stop-begin))
        return xp.concatenate(pieces)

    monkeypatch.setattr(sparse, '_source_prompt_attention', tiled)
    expected = _qsa(model, 0, attention, hidden, a)
    calls, selections = [], []
    select = sparse.select_batch

    def record_select(*args):
        ids = select(*args)
        selections.append((args[1], len(ids)))
        return ids

    def grouped(q, qg, cache, ids, pos):
        assert len(q) == len(qg) == len(ids)
        calls.append((pos, len(q)))
        return source_attention(q, qg, cache, ids, pos)

    monkeypatch.setattr(sparse, 'select_batch', record_select)
    monkeypatch.setattr(sparse, '_source_prompt_attention', grouped)
    before = attention.prefill_counters.copy()
    actual = _qsa(model, 0, attention, hidden, b)
    np.testing.assert_array_equal(asnumpy(actual), asnumpy(expected))
    _assert_state_exact(a, b)
    expected_calls = [(start+i, min(128, rows-i)) for i in range(0, rows, 128)]
    assert calls == selections == expected_calls
    assert [pos+i for pos, count in calls for i in range(count)] == list(range(start, start+rows))
    counters = attention.prefill_counters
    assert counters['qsa_prefill_source_attention_batches'] - before['qsa_prefill_source_attention_batches'] == len(expected_calls)
    assert counters['qsa_prefill_selection_batches'] - before['qsa_prefill_selection_batches'] == len(expected_calls)
    assert counters['qsa_prefill_source_quantized_cells'] - before['qsa_prefill_source_quantized_cells'] == start+rows
    if rows > old_tile:
        assert len(calls) < len(old_calls)


@pytest.mark.parametrize('setting,value,error', [
    ('MINI_LLM_QSA_PROMPT_ATTN', 'typo', 'must be 0 or source'),
    ('MINI_LLM_QSA_SPARSE_PREFILL', '0', 'requires MINI_LLM_QSA_SPARSE_PREFILL=batched'),
    ('MINI_LLM_QSA_SPARSE_PREFILL', '1', 'requires MINI_LLM_QSA_SPARSE_PREFILL=batched'),
])
def test_explicit_configuration_errors(monkeypatch, setting, value, error):
    attention = _packed_attention(256, 24, 'strata')
    _, state = _seed_states(attention, 2052, 2056)
    monkeypatch.setenv('MINI_LLM_QSA_PROMPT_ATTN', 'source')
    monkeypatch.setenv(setting, value)
    with pytest.raises(ValueError, match=error):
        sparse.try_sparse_qsa_chunk(SimpleNamespace(weights=None), 0, attention,
                                    xp.zeros((1, 256), xp.float32), state)
    assert state.length == 2052


def test_unsupported_geometry_is_not_fallback(monkeypatch):
    attention = _packed_attention(256, 4, 'strata')
    state = attention.create_state(8)
    monkeypatch.setenv('MINI_LLM_QSA_PROMPT_ATTN', 'source')
    with pytest.raises(ValueError, match='24/2 heads'):
        dense.try_qsa_chunk(SimpleNamespace(weights=None), 0, attention,
                            xp.zeros((1, 256), xp.float32), state)
    assert state.length == 0


def test_source_failure_does_not_commit_or_fallback(monkeypatch):
    attention = _packed_attention(256, 24, 'strata')
    a, b = _seed_states(attention, 2052, 2056)
    monkeypatch.setenv('MINI_LLM_QSA_PROMPT_ATTN', 'source')

    def fail(*args):
        raise RuntimeError('source launch failed')

    monkeypatch.setattr(sparse, '_source_prompt_attention', fail)
    with pytest.raises(RuntimeError, match='source launch failed'):
        _qsa(SimpleNamespace(weights=None), 0, attention, xp.zeros((1, 256), xp.float32), b)
    _assert_state_exact(a, b)


@pytest.mark.parametrize('value', [np.nan, np.inf, 1e8])
def test_source_quantizer_rejects_invalid_scales(value):
    keys = xp.full((1, 2, 256), value, xp.float32)
    with pytest.raises(ValueError, match='representable FP16 scales'):
        dense._source_prompt_cache(keys, xp.zeros_like(keys))


@pytest.mark.parametrize('start,rows', [(0, 3), (3, 5), (2051, 129), (2052, 128)])
@pytest.mark.parametrize('kind', ['random', 'ties'])
def test_source_scores_native_oracle_and_causal_tail(start, rows, kind):
    end = start+rows
    rng = np.random.default_rng(774)
    iq = xp.asarray(rng.normal(size=(rows, 4, 128)), dtype=xp.float32)
    blocks = xp.asarray(rng.normal(size=(end//4, 128)), dtype=xp.float32)
    dead = xp.asarray(rng.normal(size=128), dtype=xp.float32)
    if kind == 'ties':
        iq.fill(0)
    adapted = sparse._source_score_state(iq, blocks, dead, end)
    np.testing.assert_array_equal(asnumpy(adapted.pooled[:end//4]), asnumpy(blocks))
    np.testing.assert_array_equal(asnumpy(adapted.dead), asnumpy(dead))
    oracle = native.allocate_indexer(end)
    oracle.pooled[:end//4] = blocks
    oracle.dead[:] = dead
    steps = native.make_steps(start, rows)
    raw = native.score_blocks(iq, oracle, xp.asarray(steps), active_blocks=end//4+1)
    columns = np.arange(raw.shape[1])[None, :]
    active = ((columns < steps[:, 2:3]) |
              ((columns == steps[:, 2:3]) & (steps[:, 1:2] % 4 != 0)))
    expected = np.where(active, asnumpy(raw), np.float32(-np.inf))
    actual = sparse._source_score_batch(iq, adapted, start)
    np.testing.assert_array_equal(asnumpy(actual), expected)
    assert np.isfinite(expected[active]).all()
    assert np.isneginf(expected[~active]).all()
    if kind == 'ties':
        tails = steps[:, 1] % 4 != 0
        for row in range(rows):
            completed = steps[row, 2]
            np.testing.assert_array_equal(expected[row, :completed], 0)
            if tails[row]:
                assert expected[row, completed] == np.float32(1e9)
    if start >= 2051:
        for policy in ('ggml_cpu', 'strata'):
            ids = asnumpy(sparse.select_batch(actual, start, 2051, 4, policy))
            # Independent existing cell selector retains each configured tie rule.
            for row in (0, rows-1):
                cells = xp.repeat(actual[row], 4)[:start+row+1]
                wanted = asnumpy(sparse.select_cells(cells, 2051, policy))
                np.testing.assert_array_equal(ids[row], np.sort(wanted))
                assert ids[row, -1] <= start+row
                tail_start = (start+row+1)//4*4
                assert np.isin(np.arange(tail_start, start+row+1), ids[row]).all()


@pytest.mark.parametrize('tie_policy', ['ggml_cpu', 'strata'])
def test_source_scores_group_dispatch_and_state(monkeypatch, tie_policy):
    monkeypatch.setenv('MINI_LLM_QSA_PROMPT_ATTN', 'source')
    attention = _packed_attention(256, 24, tie_policy)
    start, rows = 2051, 129
    a, b = _seed_states(attention, start, start+rows+1)
    hidden = xp.asarray(np.random.default_rng(775).normal(0, .1, (rows, 256)), dtype=xp.float32)
    model = SimpleNamespace(weights=None)
    _qsa(model, 0, attention, hidden, a)
    monkeypatch.setenv('MINI_LLM_QSA_SOURCE_SCORES', '1')
    calls = []
    score = sparse._source_score_batch
    select = sparse.select_batch

    def grouped(iq, state, pos):
        calls.append((pos, len(iq)))
        return score(iq, state, pos)

    def selected(scores, pos, width, block_size, selected_policy):
        assert selected_policy == tie_policy
        ids = select(scores, pos, width, block_size, selected_policy)
        got = asnumpy(ids)
        assert np.all(got >= 0)
        assert np.all(got <= np.arange(pos, pos+len(scores))[:, None])
        return ids

    def forbidden(*args):
        pytest.fail('source score opt-in must not call the small FP32 score_batch')

    monkeypatch.setattr(sparse, '_source_score_batch', grouped)
    monkeypatch.setattr(sparse, 'select_batch', selected)
    monkeypatch.setattr(sparse, 'score_batch', forbidden)
    before = attention.prefill_counters.copy()
    result = _qsa(model, 0, attention, hidden, b)
    assert bool(xp.all(xp.isfinite(result)))
    assert calls == [(start, 128), (start+128, 1)]
    counters = attention.prefill_counters
    assert counters['qsa_prefill_source_score_batches'] - before['qsa_prefill_source_score_batches'] == 2
    assert counters['qsa_prefill_source_score_rows'] - before['qsa_prefill_source_score_rows'] == rows
    assert counters['qsa_prefill_source_attention_batches'] - before['qsa_prefill_source_attention_batches'] == 2
    _assert_state_exact(a, b)


@pytest.mark.parametrize('operand', ['iq', 'blocks', 'dead'])
@pytest.mark.parametrize('value', [np.nan, np.inf, -np.inf])
def test_source_score_nonfinite_inputs_rejected(operand, value):
    inputs = dict(iq=xp.zeros((3, 4, 128), xp.float32),
                  blocks=xp.zeros((2, 128), xp.float32), dead=xp.zeros(128, xp.float32))
    inputs[operand].flat[0] = value
    with pytest.raises(ValueError, match='score inputs must be finite'):
        sparse._source_score_state(inputs['iq'], inputs['blocks'], inputs['dead'], 8)


@pytest.mark.parametrize('source,scores,error', [
    ('0', '1', 'requires MINI_LLM_QSA_PROMPT_ATTN=source'),
    ('source', 'typo', 'MINI_LLM_QSA_SOURCE_SCORES must be 0 or 1'),
])
def test_source_scores_explicit_opt_in_errors(monkeypatch, source, scores, error):
    monkeypatch.setenv('MINI_LLM_QSA_PROMPT_ATTN', source)
    monkeypatch.setenv('MINI_LLM_QSA_SOURCE_SCORES', scores)
    with pytest.raises(ValueError, match=error):
        dense._source_prompt_enabled()


@pytest.mark.parametrize('failure', ['input_nan', 'score_inf', 'launch'])
def test_source_score_failure_preserves_committed_state(monkeypatch, failure):
    monkeypatch.setenv('MINI_LLM_QSA_PROMPT_ATTN', 'source')
    monkeypatch.setenv('MINI_LLM_QSA_SOURCE_SCORES', '1')
    attention = _packed_attention(256, 24, 'strata')
    a, b = _seed_states(attention, 2052, 2056)
    if failure == 'input_nan':
        a.pooled[0, 0] = b.pooled[0, 0] = xp.nan
    else:
        score = sparse._source_score_batch

        def fail(iq, state, start):
            if failure == 'launch':
                raise RuntimeError('source score launch failed')
            result = score(iq, state, start)
            result[:, 0] = xp.inf
            return result

        monkeypatch.setattr(sparse, '_source_score_batch', fail)
    error = RuntimeError if failure == 'launch' else ValueError
    with pytest.raises(error, match='source score launch failed|must be finite'):
        _qsa(SimpleNamespace(weights=None), 0, attention, xp.zeros((1, 256), xp.float32), b)
    _assert_state_exact(a, b)


@pytest.mark.parametrize('start,rows', [(2051, 5), (4095, 129)])
@pytest.mark.parametrize('kind', ['random', 'ties'])
def test_source_radix_ids_oracle_and_tie_boundary(start, rows, kind):
    rng = np.random.default_rng(776)
    end = start+rows
    iq = xp.asarray(rng.normal(size=(rows, 4, 128)), dtype=xp.float32)
    if kind == 'ties':
        iq.fill(0)
    blocks = xp.asarray(rng.normal(size=(end//4, 128)), dtype=xp.float32)
    dead = xp.asarray(rng.normal(size=128), dtype=xp.float32)
    state = sparse._source_score_state(iq, blocks, dead, end)
    scores = sparse._source_score_batch(iq, state, start)
    actual = sparse._source_select_batch(scores, start)
    oracle = native.score_select(iq, state, start)
    assert actual.dtype == xp.int32
    assert actual.shape == (rows, 2051)
    np.testing.assert_array_equal(asnumpy(actual), asnumpy(oracle.ids))
    host_scores, ids = asnumpy(scores), asnumpy(actual)
    for row in range(rows):
        n = start+row+1
        cells = np.repeat(host_scores[row], 4)[:n]
        # Independent cell oracle: descending score, then lower cell index.
        wanted = np.sort(np.lexsort((np.arange(n), -cells))[:2051])
        np.testing.assert_array_equal(ids[row], wanted)
        assert np.all(np.diff(ids[row]) > 0)
        assert ids[row, 0] >= 0 and ids[row, -1] < n
        tail = n % 4
        np.testing.assert_array_equal(ids[row, -tail:] if tail else [],
                                      np.arange(n-tail, n))
        if kind == 'ties':
            np.testing.assert_array_equal(ids[row, :2051-tail], np.arange(2051-tail))


@pytest.mark.parametrize('tie_policy', ['ggml_cpu', 'strata'])
def test_source_radix_dispatch_attention_state_next_decode(monkeypatch, tie_policy):
    monkeypatch.setenv('MINI_LLM_QSA_PROMPT_ATTN', 'source')
    monkeypatch.setenv('MINI_LLM_QSA_SOURCE_SCORES', '1')
    attention = _packed_attention(256, 24, tie_policy)
    config = attention.config
    start, rows = 4095, 129
    a, b = _seed_states(attention, start, start+rows+1)
    hidden = xp.asarray(np.random.default_rng(777).normal(0, .1, (rows+1, 256)), dtype=xp.float32)
    model = SimpleNamespace(weights=None)
    expected_ids, actual_ids = [], []
    heap = sparse.select_batch

    def lower_index_heap(scores, pos, width, block_size, policy):
        assert policy == tie_policy
        ids = heap(scores, pos, width, block_size, 'strata')
        expected_ids.extend(asnumpy(ids))
        return ids

    # Reference source scores/attention with the declared lower-index tie rule,
    # without mutating the decoder's independently configured next-step policy.
    monkeypatch.setattr(sparse, 'select_batch', lower_index_heap)
    expected = _qsa(model, 0, attention, hidden[:rows], a)
    monkeypatch.setenv('MINI_LLM_QSA_SOURCE_SELECT', '1')
    radix = sparse._source_select_batch
    source_attention = sparse._source_prompt_attention
    calls = []

    def selected(scores, pos):
        ids = radix(scores, pos)
        actual_ids.extend(asnumpy(ids))
        calls.append((pos, len(ids)))
        return ids

    def checked(q, qg, cache, ids, pos):
        oracle = native.prompt_attn_batch_gated(
            xp.ascontiguousarray(q), cache, ids,
            native.make_steps_device(pos, len(q)), xp.ascontiguousarray(qg), check=True)
        got = source_attention(q, qg, cache, ids, pos)
        np.testing.assert_array_equal(asnumpy(got).reshape(len(q), -1),
                                      asnumpy(oracle).astype(np.float32))
        return got

    def forbidden(*args, **kwargs):
        pytest.fail('source radix must not use heap selection, sorting, or FP32 attention')

    monkeypatch.setattr(sparse, '_source_select_batch', selected)
    monkeypatch.setattr(sparse, '_source_prompt_attention', checked)
    monkeypatch.setattr(sparse, 'select_batch', forbidden)
    monkeypatch.setattr(sparse, '_select_kernel', forbidden)
    monkeypatch.setattr(sparse, 'gather_batch', forbidden)
    monkeypatch.setattr(sparse, 'selected_attention_batched', forbidden)
    before = attention.prefill_counters.copy()
    actual = _qsa(model, 0, attention, hidden[:rows], b)
    assert calls == [(start, 128), (start+128, 1)]
    np.testing.assert_array_equal(actual_ids, expected_ids)
    np.testing.assert_array_equal(asnumpy(actual), asnumpy(expected))
    assert attention.config is config and config.tie_policy == tie_policy
    _assert_state_exact(a, b)
    counters = attention.prefill_counters
    assert counters['qsa_prefill_source_selection_batches'] - before['qsa_prefill_source_selection_batches'] == 2
    assert counters['qsa_prefill_source_selection_rows'] - before['qsa_prefill_source_selection_rows'] == rows
    expected_next = attention.step(hidden[-1], a, position=a.length)
    actual_next = attention.step(hidden[-1], b, position=b.length)
    np.testing.assert_array_equal(asnumpy(actual_next), asnumpy(expected_next))
    _assert_state_exact(a, b)


@pytest.mark.parametrize('source,scores,select,error', [
    ('source', '1', 'typo', 'MINI_LLM_QSA_SOURCE_SELECT must be 0 or 1'),
    ('source', '0', '1', 'MINI_LLM_QSA_SOURCE_SELECT=1 requires'),
    ('0', '0', '1', 'MINI_LLM_QSA_SOURCE_SELECT=1 requires'),
])
def test_source_radix_explicit_opt_in_errors(monkeypatch, source, scores, select, error):
    monkeypatch.setenv('MINI_LLM_QSA_PROMPT_ATTN', source)
    monkeypatch.setenv('MINI_LLM_QSA_SOURCE_SCORES', scores)
    monkeypatch.setenv('MINI_LLM_QSA_SOURCE_SELECT', select)
    with pytest.raises(ValueError, match=error):
        dense._source_prompt_enabled()


def test_source_radix_unset_is_off(monkeypatch):
    monkeypatch.delenv('MINI_LLM_QSA_SOURCE_SELECT')
    monkeypatch.setenv('MINI_LLM_QSA_PROMPT_ATTN', 'source')
    monkeypatch.setenv('MINI_LLM_QSA_SOURCE_SCORES', '1')
    assert dense._source_prompt_enabled()


def test_source_radix_failure_preserves_committed_state(monkeypatch):
    monkeypatch.setenv('MINI_LLM_QSA_PROMPT_ATTN', 'source')
    monkeypatch.setenv('MINI_LLM_QSA_SOURCE_SCORES', '1')
    monkeypatch.setenv('MINI_LLM_QSA_SOURCE_SELECT', '1')
    attention = _packed_attention(256, 24, 'ggml_cpu')
    a, b = _seed_states(attention, 2052, 2056)

    def fail(*args, **kwargs):
        raise RuntimeError('source radix launch failed')

    monkeypatch.setattr(native, 'block_select', fail)
    with pytest.raises(RuntimeError, match='source radix launch failed'):
        _qsa(SimpleNamespace(weights=None), 0, attention, xp.zeros((1, 256), xp.float32), b)
    _assert_state_exact(a, b)
    assert attention.config.tie_policy == 'ggml_cpu'
