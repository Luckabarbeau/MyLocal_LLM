"""0/1/2/10 expert placement decomposition, exact within each declared path."""
from contextlib import ExitStack
import json
import os
from pathlib import Path

import pytest

from mini_llm.backend import BACKEND_NAME
from native_moe_arithmetic_probe import build_probe
from native_moe_placement_probe import probe_placements
from test_native_engine_moe import ACTUAL_TRIPLES, cp, libraries, native_setup, selected_library
from test_native_moe_residency import sparse_fixture

pytestmark = pytest.mark.skipif(BACKEND_NAME != 'cupy', reason='real CUDA diagnosis')


def test_controlled_production_placement_boundaries(cp, libraries, tmp_path):
    shim = build_probe(tmp_path/'shim')
    cases = []
    for index, formats in enumerate(ACTUAL_TRIPLES):
        directory = tmp_path/str(index)
        directory.mkdir()
        path = directory/'bank.gguf'
        data = sparse_fixture(path, formats)
        with ExitStack() as stack:
            def make_owner(placement):
                return native_setup(stack, path, data, libraries, placement,
                                    budget=128*2**20)[-2]
            report, _, _ = probe_placements(make_owner, data['expert'], data['x'],
                scale=.37, ggml_library=libraries['ggml_library'], shim=shim,
                workdir=directory/'probes')
            report['formats'] = formats
            cases.append(report)
        assert [p['resident_count'] for p in report['placements']] == [0,1,2,10]
        assert all(p['decomposition_exact'] for p in report['placements'])
    destination = os.environ.get('MINI_LLM_PLACEMENT_PROBE_REPORT')
    if destination:
        Path(destination).write_text(json.dumps({'synthetic':True, 'd':2560, 'f':640,
            'diagnostic_only':True, 'cross_placement_accepted':False,
            'cases':cases}, indent=2, allow_nan=False)+'\n')
