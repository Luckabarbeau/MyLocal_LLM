"""Opt-in Model B hardware check; the analytical tests run without weights or CUDA."""
import os
from pathlib import Path

import numpy as np
import pytest


CHECKPOINT_ENV = 'MINI_LLM_NATURAL_GPU_TEST_CHECKPOINT'


@pytest.mark.skipif(not os.environ.get(CHECKPOINT_ENV), reason=f'set {CHECKPOINT_ENV} to Model B weights')
def test_native_model_b_65k_causality_and_context_isolation():
    from benchmarks.evaluate_generation import load_generator
    from benchmarks.natural_long_context import NativeScorer, load_corpus, window
    from mini_llm.backend import BACKEND_NAME

    assert BACKEND_NAME == 'cupy', 'Run this hardware check with MINI_LLM_BACKEND=cupy'
    generator, _ = load_generator(Path(os.environ[CHECKPOINT_ENV]), None, None)
    root = Path(__file__).resolve().parents[1]
    _, docs = load_corpus(root / 'data/natural_long_context/manifest.json', generator.tokenizer,
                          tier='smoke', domains=['LongCode'])
    row, tokens, _ = docs[0]
    start = row['target_block_positions'][0]
    short, targets = window(tokens, start, 128, 8192)
    long, labels = window(tokens, start, 128, 65536)
    np.testing.assert_array_equal(targets, labels)
    scorer = NativeScorer(generator.model, 65536)
    before, _ = scorer.score(short, targets)
    original, _ = scorer.score(long, targets)
    changed = long.copy()
    changed[-127:] = (changed[-127:] + 1) % len(generator.tokenizer)
    modified, _ = scorer.score(changed, targets)
    after, _ = scorer.score(short, targets)
    np.testing.assert_allclose(before, after, atol=1e-6, rtol=0)
    np.testing.assert_allclose(original[0], modified[0], atol=1e-3, rtol=0)
    assert np.max(np.abs(original[1:] - modified[1:])) > 0.01
