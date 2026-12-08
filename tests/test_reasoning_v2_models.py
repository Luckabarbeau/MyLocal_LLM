"""Offline inventory/adapter contracts. No checkpoint or network is required."""
from contextlib import contextmanager
import json
from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np
import pytest

from benchmarks.compare_foundation_hf import HFModelAdapter, HFTokenizerAdapter
from benchmarks.reasoning_v2 import models


def test_sibling_root():
    assert models.ROOT == Path(__file__).resolve().parents[2] / 'pretrained_models'
    assert models.storage_root(models.ROOT) == models.ROOT.resolve()
    with pytest.raises(ValueError):
        models.storage_root(Path('/tmp/wrong-store'))


def test_nearest_available_milestones():
    branches = [{'name': f'step{s}', 'targetCommit': str(s)}
                for s in [0, 5000, 12000, 23000, 24000, 48000, 143000]]
    values = models.milestones(branches)
    assert [v['optimizer_step'] for v in values] == [5000, 12000, 24000, 48000, 143000]
    assert values[2]['actual_tokens'] == 50_331_648_000
    assert values[2]['difference_tokens'] == 331_648_000
    assert values[-1]['actual_tokens'] == 299_892_736_000
    assert values[-1]['requested_tokens'] is None


def test_one_weight_format_and_no_auxiliary_copies():
    names = ['config.json', 'model.safetensors', 'pytorch_model.bin',
             'optimizer.pt', 'foo.gguf', 'onnx/model.onnx', 'tokenizer.json']
    fmt, files = models.selected_files([{'rfilename': n} for n in names])
    assert fmt == 'safetensors'
    assert files == ['config.json', 'model.safetensors', 'tokenizer.json']
    assert models.selected_files([{'rfilename': 'pytorch_model.bin'}])[0] == 'pytorch_bin'
    with pytest.raises(ValueError):
        models.selected_files([{'rfilename': 'instruct.gguf'}])


def test_offline_integrity(tmp_path):
    config = tmp_path / 'config.json'
    config.write_text('{}')
    entry = {'local_path': str(tmp_path), 'config_sha256': models.sha256(config),
             'files': {'config.json': {'size': 2, 'download_sha256': models.sha256(config)}}}
    assert models.verify_local(entry) == tmp_path
    config.write_text('[]')
    with pytest.raises(ValueError, match='hash mismatch'):
        models.verify_local(entry)


class Tokenizer:
    eos_token_id = 7
    pad_token_id = None
    bos_token_id = 6

    def encode(self, text, add_special_tokens=True, **kwargs):
        ids = [1 + ord(c) % 4 for c in text]
        return ([6] if add_special_tokens else []) + ids

    def __call__(self, text, **kwargs):
        import torch
        self.last_call = kwargs
        return {'input_ids': torch.tensor([self.encode(text, **kwargs)])}

    def decode(self, ids, **kwargs):
        return ' '.join(map(str, ids))


def test_explicit_raw_tokenizer_policy():
    tok = HFTokenizerAdapter(Tokenizer())
    assert tok.encode('Answer:') == tok.tokenizer.encode('Answer:', add_special_tokens=False)
    assert tok.bos_token_id not in tok.encode('Answer:')
    assert tok.encode('Answer:', add_special_tokens=True)[0] == tok.bos_token_id


def test_mocked_offline_loader_flags_and_rng(monkeypatch, tmp_path):
    """Mock all HF factories; retain real Torch to detect RNG mutations."""
    torch = pytest.importorskip('torch')
    calls = []

    class Factory:
        def __init__(self, value):
            self.value = value

        def from_pretrained(self, path, **kwargs):
            calls.append((path, kwargs))
            torch.rand(3)
            return self.value

    class Model:
        def __init__(self):
            self.weight = torch.zeros(1)

        def to(self, device):
            return self

        def eval(self):
            return self

        def parameters(self):
            return iter([self.weight])

    fake = SimpleNamespace(AutoConfig=Factory(SimpleNamespace(max_position_embeddings=32)),
                           AutoTokenizer=Factory(Tokenizer()), AutoModelForCausalLM=Factory(Model()))
    monkeypatch.setitem(sys.modules, 'transformers', fake)
    # Config/tokenizer are intentionally mocked as RNG consumers too, so the
    # model-load guard is checked against the state immediately before weights.
    original = fake.AutoModelForCausalLM.from_pretrained
    state = []

    def weight_load(*a, **kw):
        state.append(torch.random.get_rng_state().clone())
        return original(*a, **kw)

    monkeypatch.setattr(fake.AutoModelForCausalLM, 'from_pretrained', weight_load)
    adapter = models.load_local(tmp_path, context_length=16)
    assert adapter.context_length == 16
    assert adapter.raw_completion is True
    assert isinstance(adapter.tokenizer, HFTokenizerAdapter)
    assert adapter.tokenizer.tokenizer is fake.AutoTokenizer.value
    assert adapter.tokenizer.encode('Answer:') == fake.AutoTokenizer.value.encode(
        'Answer:', add_special_tokens=False)
    assert torch.equal(state[0], torch.random.get_rng_state())
    assert len(calls) == 3
    assert all(kw['local_files_only'] is True and kw['trust_remote_code'] is False for _, kw in calls)
    with pytest.raises(ValueError, match='exceeds native'):
        models.load_local(tmp_path, context_length=33)


@pytest.mark.parametrize('raw_completion', [False, True])
def test_mock_generation_scoring_parity_rng_and_no_truncation(raw_completion):
    torch = pytest.importorskip('torch')

    class Model:
        def __init__(self):
            self.weight = torch.zeros(1)
            self.prompts = []

        def parameters(self):
            return iter([self.weight])

        def __call__(self, input_ids, **kwargs):
            self.prompts.append(input_ids.clone())
            logits = torch.zeros((*input_ids.shape, 8))
            logits[..., 5] = 10
            return SimpleNamespace(logits=logits)

        def generate(self, input_ids, **kwargs):
            self.prompts.append(input_ids.clone())
            torch.rand(9)
            return torch.cat([input_ids, torch.full((1, kwargs['max_new_tokens']), 5)], dim=1)

    model = Model()
    original_tokenizer = Tokenizer()
    options = {'raw_completion': True} if raw_completion else {}
    adapter = HFModelAdapter(model, original_tokenizer, torch, 32, context_limit=32, **options)
    assert adapter.raw_completion is raw_completion
    if not raw_completion:
        assert adapter.tokenizer is original_tokenizer
    tok = adapter.tokenizer
    prompt = 'Answer:'
    before = torch.random.get_rng_state().clone()
    generator = adapter.create_benchmark_generator()
    text, timing = generator.generate(prompt=prompt, max_new_tokens=2)
    assert torch.equal(before, torch.random.get_rng_state())
    ids = tok.encode(prompt)
    logits = adapter.forward(np.asarray([ids], dtype=np.int64))
    assert model.prompts[0].tolist() == model.prompts[1].tolist() == [ids]
    assert timing['generated_token_ids'] == [int(logits[0, -1].argmax())] * 2
    assert original_tokenizer.last_call['truncation'] is False
    assert original_tokenizer.last_call['add_special_tokens'] is not raw_completion
    assert (ids[0] == original_tokenizer.bos_token_id) is not raw_completion
    with pytest.raises(ValueError, match='exceeds'):
        generator.generate(prompt=prompt, max_new_tokens=32)
    with pytest.raises(ValueError, match='exceeds'):
        adapter.forward(np.ones((1, 33), dtype=np.int64))
    with pytest.raises(ValueError, match='stateless'):
        adapter.forward(np.asarray([ids]), return_cache=True)
    if raw_completion:
        with pytest.raises(ValueError, match='nonempty'):
            generator.generate(prompt='', max_new_tokens=1)
    else:
        generator.generate(prompt='', max_new_tokens=1)
        assert model.prompts[-1].tolist() == [[original_tokenizer.bos_token_id]]


@pytest.mark.parametrize('tier', ['pilot', 'fast', 'standard', 'full'])
def test_run_suite_dispatches_actual_frozen_config(monkeypatch, tmp_path, tier):
    config_path = Path(__file__).resolve().parents[1] / 'benchmarks' / 'configs' / f'reasoning_v2_{tier}.json'
    expected = json.loads(config_path.read_text())
    local_model = tmp_path / 'local-model'
    local_model.mkdir()
    (local_model / 'config.json').write_text('{}')
    parameter = SimpleNamespace(device='cpu', dtype='float32', numel=lambda: 17)
    adapter = SimpleNamespace(tokenizer=object(), device='cpu',
                              model=SimpleNamespace(parameters=lambda: iter([parameter])))
    loads = []
    dispatched = []

    def load(path, **kwargs):
        loads.append((path, kwargs))
        return adapter

    class Scheduler:
        def __init__(self, suite, tokenizer, initial_tokens, *, suite_path):
            assert suite == expected
            assert tokenizer is adapter.tokenizer
            assert initial_tokens == 0
            assert json.loads(suite_path.read_text()) == expected
            self.suite = suite

        def run_selected(self, model, **kwargs):
            dispatched.append((model, kwargs, self.output_root))

    monkeypatch.setattr(models, 'load_local', load)
    monkeypatch.setitem(sys.modules, 'benchmarks.live_suite',
                        SimpleNamespace(LiveBenchmarkScheduler=Scheduler))
    output = tmp_path / 'results'
    models.run_suite(SimpleNamespace(suite=config_path, tier=None, model_path=local_model,
                                    model=None, manifest=None, device='cpu', output_root=output))
    horizon = max(b['parameters']['max_context'] for b in expected['benchmarks'])
    assert loads == [(local_model, {'context_length': horizon, 'device': 'cpu'})]
    assert len(dispatched) == 1
    model, kwargs, actual_output = dispatched[0]
    assert model is adapter and actual_output == output
    assert kwargs == {'step': 0, 'supervised_tokens_total': 0.0,
                      'provenance': 'unknown_local_model_exposure',
                      'checkpoint_id': models.sha256(local_model / 'config.json'),
                      'checkpoint_path': str(local_model.resolve())}
    identity = json.loads((output / 'hf_model.json').read_text())
    assert identity['parameters_actual_loaded'] == 17
    assert identity['manifest_entry'] is None
    assert identity['tokenizer_policy_version'] == 'hf_raw_completion_v1'
    assert json.loads(config_path.read_text()) == expected


@pytest.mark.parametrize('jobs', [[], [{'type': 'corpus', 'enabled': True}]])
def test_run_suite_rejects_non_reasoning_before_model_load(monkeypatch, tmp_path, jobs):
    suite_path = tmp_path / 'suite.json'
    suite_path.write_text(json.dumps({'benchmarks': jobs}))
    monkeypatch.setitem(sys.modules, 'benchmarks.live_suite',
                        SimpleNamespace(LiveBenchmarkScheduler=object))
    with pytest.raises(ValueError, match='only opt-in frozen reasoning'):
        models.run_suite(SimpleNamespace(suite=suite_path))


def test_foundation_legacy_scoring_and_manifest_are_preserved(tmp_path):
    from benchmarks import compare_foundation_hf as foundation
    from benchmarks.capability_suite import _token_logprobs

    class PrefixSensitiveModel:
        def parameters(self):
            return iter([SimpleNamespace(device='cpu')])

        def forward(self, inputs, return_cache=False):
            assert return_cache is False
            logits = np.zeros((*inputs.shape, 8))
            logits[..., 3] = 4.0 if inputs[0, 0] == 6 else -4.0
            return logits

    class RawDefaultTokenizer(Tokenizer):
        def encode(self, text, add_special_tokens=False, **kwargs):
            return super().encode(text, add_special_tokens=add_special_tokens, **kwargs)

    model = PrefixSensitiveModel()
    tokenizer = Tokenizer()
    legacy = _token_logprobs(model, tokenizer, 'a', 'b', max_context=32)
    default_adapter = HFModelAdapter(model, tokenizer, None, 32)
    assert default_adapter.tokenizer is tokenizer
    assert _token_logprobs(model, default_adapter.tokenizer, 'a', 'b', max_context=32) == legacy
    reasoning_adapter = HFModelAdapter(model, tokenizer, None, 32, raw_completion=True)
    raw = _token_logprobs(model, reasoning_adapter.tokenizer, 'a', 'b', max_context=32)
    assert legacy['sum_logprob'] != raw['sum_logprob']
    already_raw = RawDefaultTokenizer()
    assert _token_logprobs(model, already_raw, 'a', 'b', max_context=32) == raw
    assert _token_logprobs(model, HFTokenizerAdapter(already_raw), 'a', 'b', max_context=32) == raw

    source = tmp_path / 'suite.json'
    source.write_text(json.dumps({'benchmarks': []}))
    output = tmp_path / 'foundation'
    assert foundation.main(['--suite', str(source), '--output-root', str(output), '--dry-run']) == 0
    manifest = json.loads((output / 'manifest.json').read_text())
    assert manifest['format_version'] == 'foundation_cross_model_1024_v1'
    assert 'hf_tokenization_policy' not in manifest
    derived = json.loads((output / 'fair_suite_1024.json').read_text())
    assert derived['suite_name'] == 'foundation_capabilities_0097_cross_model_1024'


def test_run_hf_model_keeps_legacy_tokenizer_and_generation(monkeypatch, tmp_path):
    from benchmarks import compare_foundation_hf as foundation
    torch = pytest.importorskip('torch')
    tokenizer = Tokenizer()
    tokenizer.eos_token = '<eos>'
    calls = []

    class Model:
        def __init__(self):
            self.weight = torch.zeros(1)

        def parameters(self):
            return iter([self.weight])

        def to(self, device):
            return self

        def eval(self):
            return self

        def generate(self, input_ids, **kwargs):
            assert input_ids.tolist() == [tokenizer.encode('Answer:')]
            assert input_ids[0, 0].item() == tokenizer.bos_token_id
            return torch.cat([input_ids, torch.full((1, 1), 5)], dim=1)

    class Factory:
        def __init__(self, value):
            self.value = value

        def from_pretrained(self, *args, **kwargs):
            assert kwargs['local_files_only'] is True
            assert kwargs['trust_remote_code'] is False
            return self.value

    class Scheduler:
        def __init__(self, suite, received_tokenizer, initial_tokens, *, suite_path):
            assert received_tokenizer is tokenizer
            assert tokenizer.pad_token == tokenizer.eos_token

        def run_selected(self, adapter, **kwargs):
            assert adapter.tokenizer is tokenizer
            assert adapter.raw_completion is False
            _, timing = adapter.create_benchmark_generator().generate(
                prompt='Answer:', max_new_tokens=1)
            assert timing['generated_token_ids'] == [5]
            calls.append(kwargs)

    monkeypatch.setitem(sys.modules, 'transformers', SimpleNamespace(
        AutoConfig=Factory(SimpleNamespace(max_position_embeddings=2048)),
        AutoTokenizer=Factory(tokenizer), AutoModelForCausalLM=Factory(Model())))
    monkeypatch.setitem(sys.modules, 'benchmarks.live_suite',
                        SimpleNamespace(LiveBenchmarkScheduler=Scheduler))
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    spec = foundation.MODELS['pythia-410m-step6000']
    foundation.run_hf_model('legacy', spec, {}, tmp_path / 'suite.json', tmp_path, 'cpu')
    assert len(calls) == 1
    assert calls[0]['step'] == spec.optimizer_step
    assert not (tmp_path / 'legacy' / 'model_error.json').exists()


def test_real_tiny_standard_hf_model(tmp_path):
    """Real random GPT-2 + standard tokenizer saved/loaded offline, CPU only."""
    torch = pytest.importorskip('torch')
    transformers = pytest.importorskip('transformers')
    tokenizers = pytest.importorskip('tokenizers')
    backend = tokenizers.Tokenizer(tokenizers.models.WordLevel(
        {'[UNK]': 0, 'Hello': 1, 'world': 2, '[EOS]': 3}, unk_token='[UNK]'))
    backend.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    tokenizer = transformers.PreTrainedTokenizerFast(tokenizer_object=backend,
                                                      unk_token='[UNK]', eos_token='[EOS]')
    tokenizer.save_pretrained(tmp_path)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(7)
        model = transformers.GPT2LMHeadModel(transformers.GPT2Config(
            vocab_size=4, n_positions=32, n_embd=16, n_layer=1, n_head=2,
            eos_token_id=3, bos_token_id=None)).eval()
        model.save_pretrained(tmp_path)
    adapter = models.load_local(tmp_path, context_length=32)
    state = torch.random.get_rng_state().clone()
    _, timing = adapter.create_benchmark_generator().generate(prompt='Hello world', max_new_tokens=3)
    prefix = adapter.tokenizer.encode('Hello world')
    for emitted in timing['generated_token_ids']:
        logits = adapter.forward(np.asarray([prefix], dtype=np.int64))
        assert emitted == int(logits[0, -1].argmax())
        prefix.append(emitted)
    assert torch.equal(state, torch.random.get_rng_state())
