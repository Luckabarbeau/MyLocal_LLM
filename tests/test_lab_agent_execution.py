"""CPU-only planning over real tiny native checkpoints captured into private tmpfs."""
import builtins
from dataclasses import asdict, replace
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import pytest

from devtools.diagnostics import lab_agent_execution as execution, lab_ram, ram_storage
from devtools.diagnostics.lab_agent_tools import HELP, query, valid
from devtools.diagnostics.lab_samples import examples


SAMPLE = 'code_python_medium'


def unchanged(root):
    return {str(p.relative_to(root)): (p.lstat().st_mode, p.stat().st_mtime_ns,
            p.read_bytes() if p.is_file() else None) for p in root.rglob('*')}


@pytest.fixture
def captured(tmp_path, monkeypatch):
    from mini_llm.config import ModelConfig
    from mini_llm.model.decoder_lm import DecoderLanguageModel
    from mini_llm.tokenizer.tokenizer import SimpleBPETokenizer
    from mini_llm.checkpoint import save_checkpoint

    monkeypatch.setenv('MINI_LLM_BACKEND', 'numpy')
    monkeypatch.setattr(ram_storage, 'capacity', lambda: 2**40)
    corpus = ''.join(row['prompt'] for row in examples().values())
    tokenizer = SimpleBPETokenizer(vocab_size=3 + len(set(corpus)))
    tokenizer.train([corpus])  # Real character-level canonical tokenizer; no invented encode stub.
    try:
        folder = tempfile.TemporaryDirectory(dir='/dev/shm', prefix='lab-plan-test-')
    except OSError as exc:
        pytest.skip(f'Private /dev/shm fixture unavailable: {exc}')
    with folder:
        def create(family='D', context=32):
            base = ModelConfig.model_d() if family == 'D' else ModelConfig.model_b()
            dual = replace(base.dual_resolution, block_size=min(context, 2 if family == 'D' else 4),
                           local_window=4, long_local_window=8)
            if family == 'B':
                dual = replace(dual, global_head_dim=64, max_blocks=8, global_query_chunk=4,
                               sparse_retrieval_layers=(1,))
            options = dict(d_model=24, n_q_heads=6, n_kv_heads=6, d_head=4, d_ff=36,
                           convolution_groups=3, convolution_projection_dim=4) if family == 'D' else dict(
                           d_model=256, n_q_heads=4, n_kv_heads=4, d_head=64, d_ff=32)
            cfg = replace(base, tokenizer_vocab_size=len(tokenizer), context_length=context,
                          n_layers=2, dual_resolution=dual, **options)
            model = DecoderLanguageModel(cfg, rng_seed=13, dtype='float32')
            source = tmp_path / f'tiny_{family}_{context}'
            source.mkdir()
            (source / 'config.json').write_text(json.dumps(asdict(cfg)))
            tokenizer.save(str(source / 'tokenizer.json'))
            save_checkpoint(source, {p.name: p.data for p in model.parameters()}, {}, {'step': 37})
            lab_ram.capture(source, Path(folder.name))
            return Path(folder.name) / source.name, source, cfg, tokenizer
        yield create


def plan(root, source, mode='snapshot', spec='default', sample=SAMPLE):
    return execution.prepare_execution(root, source, mode, sample, spec)['execution']


def edit_json(path, data):
    path.chmod(0o600)
    path.write_text(json.dumps(data))
    path.chmod(0o400)


def test_samples_are_bounded_paired_and_do_not_generate():
    result = query({}, 'samples')
    assert valid('samples') and valid(f'run snapshot {SAMPLE} default')
    assert 'run MODE SAMPLE SPEC' in HELP and 'NEVER launches' in HELP
    assert 0 < len(result['samples']) <= execution.SAMPLE_LIMIT
    bank = examples()
    assert result['total'] == len(bank)
    for row in result['samples']:
        assert row['id'] in bank and row['description'] and len(row['preview']) <= 160
    assert result['recommendations']['snapshot'] == result['recommendations']['convolution']
    assert result['recommendations']['snapshot']['sample'] in {row['id'] for row in result['samples']}
    json.dumps(result, allow_nan=False)


def test_paired_plans_current_ram_step_headers_only_and_no_writes(captured, monkeypatch):
    from mini_llm import model_loading
    from mini_llm.model.decoder_lm import DecoderLanguageModel
    root, source, cfg, tokenizer = captured()
    # The published checkpoint and pinned reports can disagree; only loaded RAM is authoritative.
    edit_json(source / 'training_state.json', {'step': 99})
    before_source, before_ram = unchanged(source), unchanged(root)
    report = {'R1': {'report': {'step': 2}}}
    original_open, original_load = builtins.open, np.load
    mapped = []

    def no_execute(*args, **kwargs):
        pytest.fail('Planner attempted model construction, launch, tensor conversion, or a hash')

    def readonly_open(file, mode='r', *args, **kwargs):
        if isinstance(file, (str, os.PathLike)) and Path(file).is_relative_to(source):
            pytest.fail('Planner read the live checkpoint')
        assert not any(flag in mode for flag in ('w', 'a', '+', 'x'))
        return original_open(file, mode, *args, **kwargs)

    def headers(file, *args, **kwargs):
        assert kwargs == {'mmap_mode': 'r', 'allow_pickle': False}
        array = original_load(file, *args, **kwargs)
        assert isinstance(array, np.memmap)
        mapped.append((array.size, array._mmap))
        return array

    with monkeypatch.context() as guard:
        guard.setattr(builtins, 'open', readonly_open)
        guard.setattr(DecoderLanguageModel, '__init__', no_execute)
        guard.setattr(model_loading, 'load_native_checkpoint', no_execute)
        guard.setattr(subprocess, 'Popen', no_execute)
        guard.setattr(np, 'load', headers)
        guard.setattr(np.memmap, '__getitem__', no_execute)
        guard.setattr(np.memmap, 'astype', no_execute)
        import hashlib
        guard.setattr(hashlib, 'sha256', no_execute)
        snapshot = query(report, f'run snapshot {SAMPLE} default', ram_root=root, ram_source=source)['execution']
        convolution = query(report, f'run convolution {SAMPLE} default', ram_root=root, ram_source=source)['execution']
    assert snapshot['arguments'] == ['snapshot', str(root), '--frozen', '--manifest', '--example', SAMPLE, '--details']
    assert snapshot['options'] == {}
    assert snapshot['loaded_step'] == convolution['loaded_step'] == 37
    assert snapshot['sample'] == convolution['sample'] == SAMPLE
    assert snapshot['sample_info'] == convolution['sample_info']
    sample = snapshot['sample_info']
    encoded = tokenizer.encode(examples()[SAMPLE]['prompt'])
    assert sample['encoded_tokens'] == len(encoded)
    assert sample['prefix_tokens'] == min(len(encoded), cfg.context_length + 1, 513)
    assert sample['prediction_positions'] == sample['prefix_tokens'] - 1
    assert sample['truncated']
    options = dict(layer=0, position=sample['prefix_tokens'] - 2, lag=1, group=0)
    assert convolution['options'] == options and options['position'] > 1
    assert convolution['arguments'] == ['snapshot', str(root), '--frozen', '--manifest', '--example', SAMPLE,
                                       '--study', 'convolution', '--layer', '0', '--position', str(options['position']),
                                       '--lag', '1', '--group', '0']
    assert mapped and all(mapping.closed for _, mapping in mapped)
    expected_weights = sum(size * 4 for size, _ in mapped) // 2
    assert snapshot['memory_estimate_bytes']['fp32_weights'] == expected_weights
    for result in (snapshot, convolution):
        assert result['estimated_mib'] > expected_weights / 2**20 > 0
        assert result['estimated_mib'] == (sum(result['memory_estimate_bytes'].values()) + 2**20 - 1) // 2**20
        assert all(value > 0 for value in result['memory_estimate_bytes'].values())
        assert 'not a hard guarantee' in result['limitation'] and 'nothing launched' in result['limitation']
        json.dumps(result, allow_nan=False)
    assert unchanged(source) == before_source and unchanged(root) == before_ram


def test_explicit_and_auto_convolution_bounds(captured):
    root, source, cfg, _ = captured()
    auto = plan(root, source, 'convolution', '1,auto,2,2')
    assert auto['options'] == dict(layer=1, position=31, lag=2, group=2)
    explicit = plan(root, source, 'convolution', '1,3,2,2')
    assert explicit['options']['position'] == 3
    for spec, reason in [('2,3,1,0', 'layer'), ('0,32,1,0', 'position'),
                         ('0,0,1,0', 'beyond'), ('0,3,0,0', 'lag'),
                         (f'0,31,{cfg.convolution_window},0', 'lag'), ('0,3,1,3', 'group'),
                         ('-1,3,1,0', 'SPEC'), ('0,auto,1', 'SPEC'),
                         ('0,auto,1,0,1', 'SPEC'), ('0,auto,one,0', 'SPEC')]:
        with pytest.raises(ValueError, match=reason):
            plan(root, source, 'convolution', spec)


def test_prediction_cap_and_too_short_convolution(captured):
    root, source, _, _ = captured(context=1024)
    result = plan(root, source, sample='code_cpp_long')
    assert result['sample_info']['prediction_limit'] == 512
    prefix = min(result['sample_info']['encoded_tokens'], 513)
    assert result['sample_info']['prefix_tokens'] == prefix
    assert plan(root, source, 'convolution', sample='code_cpp_long')['options']['position'] == prefix - 2
    short_root, short_source, _, _ = captured(context=1)
    assert plan(short_root, short_source)['sample_info']['prediction_positions'] == 1
    with pytest.raises(ValueError, match='beyond'):
        plan(short_root, short_source, 'convolution')


def test_native_model_b_and_unsupported_family(captured):
    from mini_llm.config import ModelConfig
    root, source, _, _ = captured('B')
    assert plan(root, source)['estimated_mib'] > 0
    with pytest.raises(ValueError, match='requires Model D'):
        plan(root, source, 'convolution')
    edit_json(root / 'config.json', asdict(ModelConfig()))
    with pytest.raises(ValueError, match='fixed-depth Model D or dense matrix-pool Model B'):
        plan(root, source)


@pytest.mark.parametrize('root,source', [(None, None), ('/dev/shm/not-loaded', None), (None, '/unused')])
def test_run_requires_loaded_ram(root, source):
    with pytest.raises(ValueError, match='load RAM snapshot'):
        query({}, f'run snapshot {SAMPLE} default', ram_root=root, ram_source=source)


def test_reject_unsupported_input_preserve_design(captured):
    root, source, _, _ = captured()
    for mode, spec, sample in [('geometry', 'default', SAMPLE), ('meaning', 'default', SAMPLE),
                               ('snapshot', '1', SAMPLE), ('snapshot', 'default', 'not_in_bank'),
                               ('snapshot', 'default', '../file'), ('snapshot', '--spectra', SAMPLE)]:
        with pytest.raises(ValueError):
            execution.prepare_execution(root, source, mode, sample, spec)
    for command in ['samples extra', f'run snapshot {SAMPLE}', f'run snapshot {SAMPLE} default --gradients',
                    'run snapshot /etc/passwd default', f'run snapshot {SAMPLE} default;ls']:
        assert not valid(command)
        with pytest.raises(ValueError, match='Invalid report query'):
            query({}, command)
    assert query({}, 'design geometry default')['plan']['study'] == 'geometry'
    with pytest.raises(InterruptedError):
        query({}, 'samples', lambda: True)
    with pytest.raises(InterruptedError):
        query({}, f'run snapshot {SAMPLE} default', lambda: True, ram_root=root, ram_source=source)


def test_marker_readonly_and_native_vocabulary_checks(captured):
    root, source, _, _ = captured()
    with pytest.raises(ValueError, match='provenance'):
        plan(root, source.with_name('different'))
    marker_path = root / 'ram_snapshot.json'
    marker = json.loads(marker_path.read_text())
    edit_json(marker_path, dict(marker, inference_only=False))
    with pytest.raises(ValueError, match='provenance'):
        plan(root, source)
    edit_json(marker_path, marker)
    root.chmod(0o700)
    with pytest.raises(ValueError, match='read-only'):
        plan(root, source)
    root.chmod(0o500)
    token_path = root / 'tokenizer.json'
    token_path.chmod(0o600)
    with pytest.raises(ValueError, match='read-only'):
        plan(root, source)
    token_path.chmod(0o400)
    embedding = root / 'model_params/embedding.W.npy'
    embedding.chmod(0o600)
    np.save(embedding, np.zeros((1, 1), dtype=np.float32))
    embedding.chmod(0o400)
    with pytest.raises(ValueError, match='embedding vocabulary'):
        plan(root, source)


def test_header_estimate_counts_bf16_as_fp32(captured):
    root, source, cfg, _ = captured()
    before = plan(root, source)
    path = root / 'model_params/embedding.W.npy'
    path.chmod(0o600)
    # Native BF16 on disk is raw V2. Planning must not decode/convert it.
    np.save(path, np.zeros((cfg.tokenizer_vocab_size, cfg.d_model), dtype='V2'))
    path.chmod(0o400)
    after = plan(root, source)
    assert after['memory_estimate_bytes']['fp32_weights'] == before['memory_estimate_bytes']['fp32_weights']
    assert after['memory_estimate_bytes']['mapped_checkpoint'] < before['memory_estimate_bytes']['mapped_checkpoint']


def test_cold_import_does_not_select_gpu_and_refuses_gpu_environment():
    script = '''
import sys
from devtools.diagnostics.lab_agent_execution import samples
assert 'mini_llm' not in sys.modules
try:
    samples()
except ValueError as exc:
    assert 'MINI_LLM_BACKEND=numpy' in str(exc)
else:
    raise AssertionError('GPU environment was accepted')
assert 'mini_llm' not in sys.modules
assert not any(name.split('.')[0] in ('cupy', 'torch') for name in sys.modules)
'''
    result = subprocess.run([sys.executable, '-c', script], check=False, capture_output=True,
                            text=True, timeout=20, env=dict(os.environ, MINI_LLM_BACKEND='cupy',
                                                          PYTHONDONTWRITEBYTECODE='1'))
    assert result.returncode == 0, result.stderr
