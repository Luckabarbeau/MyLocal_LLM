"""Opt-in identical-input diagnosis using original GGUF and captured layer 0.

Run research/native_engine/diagnose_native_placement_trajectory.py first; raw activation captures
are intentionally gitignored. No new inference engine or acceptance policy.
"""
from contextlib import ExitStack
import json
import os
from pathlib import Path

import numpy as np
import pytest

from mini_llm.native import Runtime
from native_moe_arithmetic_probe import build_probe
from native_moe_checkpoint_helpers import CheckpointMoE
from native_moe_placement_probe import probe_placements
from test_native_engine_moe import cp, libraries, selected_library


@pytest.mark.skipif(os.environ.get('MINI_LLM_DECODER_CHECKPOINT') != '1',
                    reason='explicit actual checkpoint diagnosis')
def test_first_actual_placement_divergence(cp, libraries, tmp_path):
    trajectory = json.loads(Path('docs/native_engine/perf_recovery/PLACEMENT_TRAJECTORY.json').read_text())
    capture = trajectory['tokens_report'][0]['parent_identical_input_replay']['path']
    inventory = json.loads(Path('docs/native_engine/WP2_GGUF_INVENTORY.json').read_text())
    shim = build_probe(tmp_path/'shim')
    with np.load(capture, allow_pickle=False) as original, ExitStack() as stack:
        x = original['none_0_input']
        np.testing.assert_array_equal(x, original['static_0_input'])
        runtime = Runtime()
        engine = stack.enter_context(runtime.engine(budget_bytes=256*2**20))
        store = stack.enter_context(runtime.gguf(inventory['shards'][0]['path']))
        checkpoint = CheckpointMoE(stack, engine, store, 0)
        def make_owner(placement):
            return checkpoint.native(stack, placement, libraries)
        report, captures, probes = probe_placements(make_owner, checkpoint.expert, x,
            scale=checkpoint.scale, ggml_library=libraries['ggml_library'], shim=shim,
            workdir=tmp_path/'experts')
        # The actual static factory promotes expert 5 at this first boundary.
        # Verify the standalone controlled decomposition reproduces BOTH actual
        # trajectory outputs before attributing the full model's first drift.
        assert report['placements'][1]['resident_ids'] == (5,)
        for key in ('input','logits','probabilities','ids','weights','terms','routed','shared','output'):
            np.testing.assert_array_equal(captures['resident0_'+key], original['none_0_'+key],
                                          err_msg='actual CPU/'+key)
            np.testing.assert_array_equal(captures['resident1_'+key], original['static_0_'+key],
                                          err_msg='actual static/'+key)
        report.update(synthetic=False, layer=0, token=1,
            first_divergence_reproduced_exact=True, source_capture=capture,
            original_weight_identity=checkpoint.identity,
            engine_peak_bytes=int(engine.stats.peak_bytes),
            full_model_acceptance=False, performance_benchmark_authorized=False)
        destination = os.environ.get('MINI_LLM_ACTUAL_PLACEMENT_REPORT')
        if destination:
            Path(destination).write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
        raw = os.environ.get('MINI_LLM_ACTUAL_PLACEMENT_RAW')
        if raw:
            for i, probe in zip(report['ids'], probes):
                for side in ('cpu','gpu'):
                    for key, value in probe[side].items():
                        captures[f'expert{i}_{side}_{key}'] = value
                for key, q in probe['activation_q8'].items():
                    for field in ('encoded','scales','codes','bsums','reconstructed'):
                        if q[field] is not None:
                            captures[f'expert{i}_{key}_{field}'] = q[field]
            np.savez(raw, **captures)
