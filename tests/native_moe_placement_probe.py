"""Test-only controlled placement diagnosis; does not modify runtime arithmetic."""
from pathlib import Path
import numpy as np

from native_decoder_divergence import snapshot
from native_moe_arithmetic_probe import errors, probe_expert


def ordered_sum(rows):
    total = np.zeros(rows.shape[1], np.float32)
    for row in rows:
        total = np.add(total, row, dtype=np.float32)
    return total


def probe_placements(make_owner, expert, x, *, scale, ggml_library, shim, workdir):
    """Compare 0/1/2/10 selected resident experts on identical input/route.

    make_owner(placement) retains the returned native owner for this call.
    Each expert decomposition is independently verified against actual native
    CPU row pools and actual GPU gate_up/down by probe_expert.
    """
    x = np.ascontiguousarray(x, dtype=np.float32).reshape(1, -1)
    baseline_owner = make_owner(())
    with baseline_owner.submit(x.ravel(), scale=scale) as job:
        job.wait()
    baseline = snapshot(baseline_owner, x.size, 640)
    ids = [int(i) for i in baseline['ids']]
    probes = [probe_expert(expert(i), x, ggml_library=ggml_library, shim=shim,
                          workdir=Path(workdir)/f'expert-{i}') for i in ids]
    cpu_rows = np.concatenate([p['cpu']['down'] for p in probes])
    gpu_rows = np.concatenate([p['gpu']['down'] for p in probes])
    np.testing.assert_array_equal(cpu_rows, baseline['cpu_rows'])
    np.testing.assert_array_equal(baseline['input'], x.ravel())
    report = {'input_shape': list(x.shape), 'ids': ids, 'expert_scale': float(scale),
              'policy': 'cpu_ggml_q8_gpu_reference_fp32',
              'first_semantic_difference': 'CPU Q8_K activation quantization; absent on GPU',
              'first_differing_projection': 'gate',
              'experts': {str(i): p['metrics'] for i, p in zip(ids, probes)},
              'placements': []}
    captures = {'cpu_rows': cpu_rows, 'gpu_rows': gpu_rows}
    for count in (0, 1, 2, 10):
        resident = tuple(ids[:count])
        if count == 0:
            actual = baseline
        else:
            owner = make_owner(resident)
            with owner.submit(x.ravel(), scale=scale) as job:
                job.wait()
            actual = snapshot(owner, x.size, 640)
        for key in ('input', 'logits', 'probabilities', 'ids', 'weights', 'shared'):
            np.testing.assert_array_equal(actual[key], baseline[key], err_msg=key)
        raw = cpu_rows.copy()
        raw[:count] = gpu_rows[:count]
        expected_terms = np.multiply(raw, baseline['weights'][:, None], dtype=np.float32)
        expected_routed = ordered_sum(expected_terms)
        expected_output = np.add(expected_routed, baseline['shared'], dtype=np.float32)
        # Exact reconstruction is the test: no CPU/GPU cross-policy tolerance
        # or approximate omission is introduced to explain mixed placement.
        for key, expected in (('terms', expected_terms), ('routed', expected_routed),
                              ('output', expected_output)):
            np.testing.assert_array_equal(actual[key], expected, err_msg=f'{count}/{key}')
        for slot in range(count, 10):
            np.testing.assert_array_equal(actual['cpu_rows'][slot], cpu_rows[slot])
        item = {'resident_count': count, 'resident_ids': resident,
                'invariants_exact': ['input', 'logits', 'probabilities', 'ids', 'weights', 'shared'],
                'decomposition_exact': True,
                'individual_expert_difference': errors(raw, cpu_rows),
                'weighted_contributions': errors(actual['terms'], baseline['terms']),
                'routed_output': errors(actual['routed'], baseline['routed']),
                'complete_moe_output': errors(actual['output'], baseline['output']),
                'shared_output': errors(actual['shared'], baseline['shared'])}
        report['placements'].append(item)
        for key, value in actual.items():
            captures[f'resident{count}_{key}'] = value
    return report, captures, probes
