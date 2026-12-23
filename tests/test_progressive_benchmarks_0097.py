"""0097 regression / oracle / fake-inference tests; no model weights required."""
from __future__ import annotations
import contextlib
import csv
import json
import re
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from benchmarks.capability_suite import _load
from mini_llm.backend import asnumpy, BACKEND_NAME
from benchmarks.long_retrieval_0097 import _build_prefix, _one_token_choices, run_long_retrieval
from mini_llm_eval.metrics.progression_0097 import summarize_progression
from benchmarks.live_suite import LiveBenchmarkScheduler

BASE=Path(__file__).resolve().parents[1]
TASK=BASE/'benchmarks/tasks'
CONFIG=BASE/'benchmarks/configs'


def test_banks_have_unique_ids_and_difficulty_ramps():
    files={'math_ladders_0097.json':('math',180),
           'logic_ladders_0097.json':('logic',150),
           'narrative_ladders_0097.json':('narrative',216),
           'terminal_advanced_0097.json':('terminal',30),
           'python_advanced_0097.json':('python',20),
           'cpp_advanced_0097.json':('cpp',12),
           'long_retrieval_0097.json':('long_retrieval',8)}
    for file,(family,expected) in files.items():
        if family == 'long_retrieval':
            raw=(TASK/file).read_bytes()
            rows=json.loads(raw)['tasks']; digest=__import__('hashlib').sha256(raw).hexdigest()
        else:
            rows,digest=_load(TASK/file,family)
        assert len(rows)==expected and len(digest)==64
        assert len({r['id'] for r in rows})==len(rows)
        if family in {'math','logic','narrative'}:
            groups={}
            for r in rows:
                assert 1<=int(r['stage'])<=6
                assert r['difficulty'] in {'basic','intermediate','hard','expert','extreme'}
                assert len(r['choices'])==4 and len(set(r['choices']))==4
                assert r['choices'][r['answer']].startswith(' ')
                groups.setdefault(r['scenario_id'],set()).add(r['stage'])
            assert all(group==set(range(1,len(group)+1)) for group in groups.values())
            assert sum(len(group) for group in groups.values())==expected
            # Choice positions not predictably fixed by stage.
            assert all(Counter(r['answer'] for r in rows)[i]>20 for i in range(4))
    refs=json.loads((TASK/'reference_texts_advanced_0097.json').read_text())['references']
    assert len(refs)==64 and len({r['id'] for r in refs})==64
    assert len({r['category'] for r in refs})==8


def test_simple_and_hard_suites_remain_unchanged():
    assert len(_load(TASK/'narrative_basic_0095.json','narrative')[0])==20
    assert len(_load(TASK/'narrative_challenge_0096.json','narrative')[0])==126
    assert len(_load(TASK/'math_basic_0095.json','math')[0])==67
    assert len(_load(TASK/'logic_basic_0095.json','logic')[0])==52


def test_progression_can_recover_after_a_failed_stage_without_hiding_first_failure():
    cases=[{'id':f'case{i}', 'scenario_id':'one','stage':i,'correct':result,
            'category':'logic','difficulty':level}
           for i,(result,level) in enumerate([(True,'basic'),(False,'intermediate'),
                                               (True,'hard'),(False,'expert')],1)]
    diag=summarize_progression(cases)
    ladder=diag['ladders'][0]
    assert ladder['first_failed_stage']==2 and ladder['passed_prefix_length']==1
    assert ladder['stages'][2]['correct'] is True
    assert diag['by_difficulty']['basic']['accuracy']==1
    assert diag['all_stages_passed_rate']==0
    with pytest.raises(ValueError):
        summarize_progression(cases+[dict(cases[0],id='other')])


def test_config_accepts_new_type_and_preserves_previous_tests():
    old=json.loads((CONFIG/'foundation_capabilities_0096_challenges.json').read_text())
    new_path=CONFIG/'foundation_capabilities_0097_progressive.json'
    new=json.loads(new_path.read_text())
    ids={r['id'] for r in new['benchmarks']}
    assert {r['id'] for r in old['benchmarks']}<=ids
    generation=next(r for r in new['benchmarks'] if r['id']=='generation_full')
    assert generation['parameters']['use_kv_cache'] is True
    assert generation['parameters']['require_native_cuda_graph_decode'] is True
    assert generation['parameters']['prefer_native_cuda_graph_decode'] is True
    LiveBenchmarkScheduler(new, object(), 7_000_000_000, suite_path=new_path)
    assert any(r['type']=='long_retrieval' for r in new['benchmarks'])
    core=next(r for r in new['benchmarks'] if r['id']=='long_retrieval_0097')
    exhaustive=next(r for r in new['benchmarks']
                    if r['id']=='long_retrieval_exhaustive_0097')
    counterfactual=next(r for r in new['benchmarks']
                        if r['id']=='long_retrieval_counterfactual_0097')
    assert core['enabled'] and core['parameters']['distances']==[
        1000,4000,8000,16000,24000,32000]
    assert core['parameters']['repetitions']==2
    assert not exhaustive['enabled']
    assert exhaustive['parameters']['distances'][-1]==32000
    assert exhaustive['parameters']['repetitions']==2
    assert not counterfactual['enabled']
    smoke_path=CONFIG/'foundation_capabilities_0097_smoke.json'
    smoke=json.loads(smoke_path.read_text())
    assert len(smoke['benchmarks'])>=7
    LiveBenchmarkScheduler(smoke, object(), 7_000_000_000, suite_path=smoke_path)


class FakeTokenizer:
    def __init__(self):
        self.tokens={};self.texts={}
    def encode(self,text):
        parts=re.findall(r' ?[A-Za-z0-9]+|[^A-Za-z0-9 ]| +',text)
        result=[]
        for part in parts:
            if part not in self.tokens:
                index=len(self.tokens)+1
                self.tokens[part]=index;self.texts[index]=part
            result.append(self.tokens[part])
        return result
    def decode(self,ids):
        return ''.join(self.texts[int(i)] for i in ids)


class FakeImpl:
    def __init__(self,tokenizer):
        self.tok=tokenizer
        self.prefills=[]
    def create_generation_state(self,batch_size,max_length):
        return SimpleNamespace(max_length=max_length,long_memory_enabled=max_length>4096)
    def prefill(self,ids,state):
        text=self.tok.decode(ids[0])
        assert len(ids[0]) <= state.max_length
        self.prefills.append((len(ids[0]),state.long_memory_enabled))
        actual=re.search(r'Archived entry: project .*? has verification word (\w+)',text)
        assert actual, text[:130]
        logits=np.full((1,len(self.tok.tokens)+32),-9.0)
        target=self.tok.tokens[' '+actual.group(1)]
        logits[0,target]=9.0
        return logits


class FakeGen:
    def __init__(self,tok):
        self._inference_model=FakeImpl(tok)
    def _ensure_inference_model(self,reset=False):
        pass


def test_token_distance_retrieval_and_counterfactual(monkeypatch):
    from benchmarks import long_retrieval_0097 as mod
    tok=FakeTokenizer()
    fake=FakeGen(tok)
    monkeypatch.setattr(mod,'_generator',lambda model,tk,max_context=None:fake)
    cfg=SimpleNamespace(enabled=True,integration_mode='historical_read',memory_length=65536)
    model=SimpleNamespace(config=SimpleNamespace(context_length=4096,memory_context=cfg))
    out=run_long_retrieval(model,tok,tasks=TASK/'long_retrieval_0097.json',
        task_ids=['archive_00'],distances=[1000,4000,16000],include_counterfactual=True)
    assert out['count']==3
    assert [r['measured_distance_tokens'] for r in out['cases']]==[1000,4000,16000]
    assert all(r['correct'] for r in out['cases'])
    assert all(r['counterfactual']['follows_replacement'] for r in out['cases'])
    assert all(r['counterfactual']['original_answer_logprob_change'] < -10
               for r in out['cases'])
    assert out['by_distance']['16000']['accuracy']==1
    assert max(length for length,_ in fake._inference_model.prefills)>16000


def test_cannot_silently_truncate_long_prompt():
    tok=FakeTokenizer()
    cfg=SimpleNamespace(enabled=False,integration_mode='plain',memory_length=65536)
    model=SimpleNamespace(config=SimpleNamespace(context_length=4096,memory_context=cfg))
    with pytest.raises(NotImplementedError,match='never truncate'):
        run_long_retrieval(model,tok,tasks=TASK/'long_retrieval_0097.json',
                           task_ids=['archive_00'],distances=[16000])


def test_bounded_context_runs_supported_retrieval_distances(monkeypatch):
    from benchmarks import long_retrieval_0097 as mod
    tok=FakeTokenizer()
    fake=FakeGen(tok)
    monkeypatch.setattr(mod,'_generator',lambda model,tk,max_context=None:fake)
    cfg=SimpleNamespace(enabled=False,integration_mode='plain',memory_length=65536)
    model=SimpleNamespace(config=SimpleNamespace(context_length=4096,memory_context=cfg))
    out=run_long_retrieval(model,tok,tasks=TASK/'long_retrieval_0097.json',
        task_ids=['archive_00'],distances=[1000,16000],
        skip_unsupported_distances=True)
    assert out['count']==1
    assert [r['requested_distance_tokens'] for r in out['cases']]==[1000]
    assert out['by_distance']['1000']['supported'] is True
    assert out['by_distance']['16000']['supported'] is False
    assert out['by_distance']['16000']['accuracy'] is None
    assert out['by_distance']['16000']['cross_entropy'] is None
    assert out['unsupported_cases']==[{
        'id':'archive_00',
        'base_case_id':'archive_00',
        'repetition':0,
        'requested_distance_tokens':16000,
        'prompt_tokens':out['unsupported_cases'][0]['prompt_tokens'],
        'reason':'historical_read is required beyond the working context',
    }]


def test_matrix_pool_bounded_retrieval_uses_last_token_only_logits(monkeypatch):
    from benchmarks import long_retrieval_0097 as mod
    tok = FakeTokenizer()
    class Projection:
        def forward(self, x):
            assert x.shape[1] == 1, 'full-context vocab projection is forbidden'
            return x, None
    class Model:
        config = SimpleNamespace(
            context_length=4096,
            memory_context=SimpleNamespace(enabled=False, integration_mode='plain',
                                           memory_length=4096),
            dual_resolution=SimpleNamespace(enabled=True, compression_mode='matrix_pool',
                                            max_blocks=512, block_size=128,
                                            sparse_retrieval_stride=16),
        )
        output_proj = Projection()
        def __init__(self):
            self.seen = []
        def forward_body(self, ids, return_cache=False):
            text = tok.decode(asnumpy(ids)[0])
            actual = re.search(r'Archived entry: project .*? has verification word (\w+)', text)
            assert actual
            self.seen.append(ids.shape[1])
            logits = np.full((1, ids.shape[1], len(tok.tokens)+32), -9.0)
            logits[0, -1, tok.tokens[' '+actual.group(1)]] = 9.0
            return logits
        def forward(self, *args, **kwargs):
            pytest.fail('Do not materialize all-time-step vocabulary logits')
    model = Model()
    monkeypatch.setattr(mod, '_generator', lambda *args, **kwargs:
                        pytest.fail('Model B used slow per-token generator'))
    out = run_long_retrieval(
        model, tok, tasks=TASK/'long_retrieval_0097.json',
        task_ids=['archive_00'], distances=[1000, 16000, 32000],
        repetitions=2, skip_unsupported_distances=True)
    assert out['mode'] == 'native_full_sequence_bounded_context'
    assert out['count'] == 6
    assert all(r['correct'] for r in out['cases'])
    assert all(not r['history_path_active'] for r in out['cases'])
    assert max(model.seen) > 32000
    assert out['by_distance']['32000']['count'] == 2
    assert out['by_distance']['32000']['mean_full_vocab_rank'] == 1
    assert out['by_distance']['32000']['full_vocab_top128_rate'] == 1
    assert {r['source_answer_phase_mod16'] for r in out['cases']} == {0,1}


def test_model_d_8k_live_retrieval_metrics(tmp_path):
    from dataclasses import replace
    from mini_llm.config import ModelConfig

    base = json.loads((CONFIG/'foundation_capabilities_0097_model_d_4k.json').read_text())
    path = CONFIG/'foundation_capabilities_0097_model_d_8k.json'
    suite = json.loads(path.read_text())
    assert suite['output_root'] != base['output_root']
    expected = [b for b in base['benchmarks'] if b['enabled']]
    generation = next(b for b in expected if b['id'] == 'generation_quick')
    generation['parameters']['strategies'].append('lookahead')
    generation['parameters']['lookahead'] = dict(lookahead_depth=3, root_candidates=2,
        branch_width=2, beam_width=2, future_weight=0.25, commit_tokens=1,
        ngram_size=4, ngram_penalty=2.0, model_d_shared_prefix=True)
    assert suite['benchmarks'][:-2] == expected
    probe, natural = suite['benchmarks'][-2:]
    original = next(b for b in base['benchmarks'] if b['id'] == 'long_retrieval_0097')
    assert probe == dict(original, enabled=True)
    assert natural['id'] == 'natural_smoke' and natural['enabled']
    assert natural['every_supervised_tokens'] == probe['every_supervised_tokens'] == 500_000_000
    standalone = json.loads((CONFIG/'natural_long_context_utilization.json').read_text())
    smoke = next(b for b in standalone['benchmarks'] if b['id'] == 'natural_smoke')
    assert natural['type'] == smoke['type']
    assert natural['parameters'] == dict(smoke['parameters'],
        manifest='benchmarks/datasets/natural_long_context/v1/manifest.json')
    tok = FakeTokenizer()
    red, = tok.encode(' red')
    unrelated, = tok.encode(' unrelated')

    class Model:
        config = replace(ModelConfig.model_d(), context_length=8192)

        def forward_body(self, ids, *, return_cache):
            assert not return_cache and ids.shape[1] <= 65536
            return np.zeros((1, ids.shape[1], 1))

        class Projection:
            @staticmethod
            def forward(x):
                assert x.shape == (1, 1, 1)
                logits = np.zeros((1, 1, 256))
                logits[0, 0, red] = 2
                logits[0, 0, unrelated] = 3
                return logits, None
        output_proj = Projection()

    # Exercise the live dispatcher without running unrelated corpus benchmarks.
    suite.update(benchmarks=[probe], output_root=str(tmp_path))
    probe['parameters']['tasks'] = str(BASE/probe['parameters']['tasks'])
    scheduler = LiveBenchmarkScheduler(suite, tok, 9_900_000_000, suite_path=path)
    trainer = SimpleNamespace(model=Model(), step=42, supervised_tokens_total=10_000_000_001,
                              supervised_tokens_provenance='measured')
    scheduler.maybe_run(trainer)
    event_path, = tmp_path.glob('step_*/**/result.json')
    event = json.loads(event_path.read_text())
    result = event['results']
    assert result['training_context_length'] == trainer.model.config.context_length == 8192
    assert result['evaluation_horizon'] == 65536
    assert result['count'] == 96 and not result['unsupported_cases']
    # Red wins among the four choices twice per distance. An unrelated token
    # always wins over the whole vocabulary, whose normalizer includes all 256.
    expected = np.log(254 + np.exp(2) + np.exp(3)) - 2 / 8
    assert event['summary_metrics']['long_retrieval_ce'] == pytest.approx(expected)
    assert event['summary_metrics']['long_retrieval_accuracy'] == 1 / 8
    with (tmp_path/'metrics.csv').open() as stream:
        row, = csv.DictReader(stream)
    for d in ('1000', '4000', '8000', '16000', '24000', '32000'):
        metrics = result['by_distance'][d]
        assert metrics['count'] == 16 and len(metrics['by_source_phase_mod16']) == 16
        assert metrics['cross_entropy'] == pytest.approx(expected)
        assert float(row['retrieval_ce_'+d]) == pytest.approx(expected)
        assert float(row['retrieval_accuracy_'+d]) == 1 / 8
        assert float(row['retrieval_vocab_top1_'+d]) == 0
    assert 'Answer CE (nats)' in (event_path.parent/'report.html').read_text()
    with (event_path.parent/'retrieval_by_case.csv').open() as stream:
        cases = list(csv.DictReader(stream))
    assert len(cases) == 96
    assert all(float(r['cross_entropy']) == -float(r['correct_logprob']) for r in cases)


@pytest.mark.skipif(BACKEND_NAME != 'numpy', reason='tiny native Model D CPU check')
def test_model_d_retrieval_matches_full_forward():
    from dataclasses import replace
    from mini_llm.model.decoder_lm import DecoderLanguageModel
    from test_model_d import _tiny

    model = DecoderLanguageModel(replace(_tiny(), tokenizer_vocab_size=256), rng_seed=7)
    tok = FakeTokenizer()
    result = run_long_retrieval(model, tok, tasks=TASK/'long_retrieval_0097.json',
                                task_ids=['archive_00'], distances=[80])
    case, = result['cases']
    assert not case['model_b_full_sequence'] and case['sparse_phase'] == 0
    assert model.config.context_length == 32 < case['prompt_tokens']
    assert result['evaluation_horizon'] == 2 * 512
    fact = json.loads((TASK/'long_retrieval_0097.json').read_text())['tasks'][0]
    ids, *_ = _build_prefix(tok, fact, 80)
    pad = case['prompt_tokens'] - len(ids)
    ids, *_ = _build_prefix(tok, fact, 80, lead_tokens=pad)
    logits = model.forward(np.asarray([ids], dtype=np.int32), return_cache=False)[0, -1].astype(np.float64)
    target, = tok.encode(' '+case['answer'])
    assert case['cross_entropy'] == pytest.approx(np.logaddexp.reduce(logits) - logits[target], abs=1e-6)


def test_full_phase_coverage_and_rank_export(monkeypatch, tmp_path):
    from benchmarks import long_retrieval_0097 as mod
    from benchmarks.live_report import long_retrieval_case_csv, long_retrieval_html
    tok = FakeTokenizer()
    class Model:
        config = SimpleNamespace(
            context_length=8192,
            memory_context=SimpleNamespace(enabled=False),
            dual_resolution=SimpleNamespace(enabled=True, compression_mode='matrix_pool',
                                            max_blocks=512, block_size=128,
                                            sparse_retrieval_stride=16),
        )
        class Projection:
            @staticmethod
            def forward(x):
                assert x.shape[1] == 1
                return x, None
        output_proj = Projection()
        def forward_body(self, ids, return_cache=False):
            text = tok.decode(asnumpy(ids)[0])
            fact = re.search(r'Archived entry: project .*? has verification word (\w+)', text)
            logits = np.full((1, 1, len(tok.tokens)+32), -9.0)
            logits[0, 0, tok.tokens[' '+fact.group(1)]] = 9.0
            return logits
    out = run_long_retrieval(Model(), tok, tasks=TASK/'long_retrieval_0097.json',
                             distances=[4608], repetitions=2)
    assert out['count'] == 16
    assert {r['source_answer_phase_mod16'] for r in out['cases']} == set(range(16))
    assert all(r['measured_distance_tokens'] == 4608 for r in out['cases'])
    assert out['by_distance']['4608']['median_full_vocab_rank'] == 1
    assert len(out['by_distance']['4608']['by_source_phase_mod16']) == 16
    assert out['timing']['processed_prompt_tokens'] > 0
    assert out['timing']['prompt_tokens_per_second'] > 0
    assert all(row['elapsed_seconds'] >= 0 for row in out['cases'])
    path = tmp_path/'cases.csv'
    long_retrieval_case_csv(out, path)
    assert 'full_vocab_rank' in path.read_text()
    assert 'correct_logprob' in path.read_text()
    assert 'source_answer_phase_mod16' in path.read_text()
    assert 'Vocab rank' in long_retrieval_html(out)


def test_progression_metadata_roundtrip_is_stable():
    from benchmarks.capability_suite import run_choices
    from benchmarks import capability_suite as mod
    monkeypatch=pytest.MonkeyPatch()
    try:
        monkeypatch.setattr(mod,'_plain_4096_model',lambda model:contextlib.nullcontext())
        monkeypatch.setattr(mod,'_token_logprobs',lambda model,tok,prefix,choice,max_context:
            {'mean_logprob': -0.1 if choice.endswith(' 42') else -1.0, 'sum_logprob':-0.1 if choice.endswith(' 42') else -1.0})
        cases=[{'id':'stage1','prompt':'x','choices':[' 42',' 43'],'answer':0,
                'scenario_id':'s','stage':1,'category':'arithmetic','difficulty':'basic'},
               {'id':'stage2','prompt':'y','choices':[' 43',' 42'],'answer':0,
                'scenario_id':'s','stage':2,'category':'algebra','difficulty':'hard'}]
        monkeypatch.setattr(mod,'_load',lambda p,f:(cases,'f'*64))
        result=run_choices(None,None,tasks='not_used',family='math')
        assert result['progression']['ladders'][0]['first_failed_stage']==2
        assert result['progression']['ladders'][0]['passed_prefix_length']==1
    finally:
        monkeypatch.undo()


@pytest.mark.skipif(BACKEND_NAME != 'numpy',
                    reason='legacy historical reference uses 8-wide heads; GPU Triton requires 64')
def test_real_small_historical_decoder_prefill_0097():
    # Verifies that the new scorer reaches the actual InferenceModel historical
    # prefill path; it does not assert that an untrained random model knows facts.
    from mini_llm.config import ModelConfig, MemoryContextConfig
    from mini_llm.model.decoder_lm import DecoderLanguageModel
    cfg=ModelConfig(tokenizer_vocab_size=512,context_length=16,n_layers=16,
      d_model=128,n_q_heads=16,n_kv_heads=4,d_head=8,n_experts=1,top_k=1,
      d_ff=256,ffn_mode='dense',memory_context=MemoryContextConfig(
      enabled=True,memory_length=528,recent_length=16,target_length=16,
      block_size=32,top_k_blocks=1,router_query_length=16,router_dim=16,
      read_heads=2,read_kv_heads=1,integration_mode='historical_read'))
    model=DecoderLanguageModel(cfg,dtype='float32')
    tok=FakeTokenizer()
    outcome=run_long_retrieval(model,tok,tasks=TASK/'long_retrieval_0097.json',
             task_ids=['archive_00'],distances=[80,160])
    assert len(outcome['cases'])==2
    assert [x['measured_distance_tokens'] for x in outcome['cases']]==[80,160]
    assert all(x['fact_in_historical_store'] for x in outcome['cases'])
    assert all(x['history_path_active'] for x in outcome['cases'])


def test_progression_csv_exports(tmp_path):
    from benchmarks.live_report import progression_detail_csv
    sample={'progression':summarize_progression(
        [{'id':'s1','scenario_id':'story','stage':1,'correct':True,
          'category':'recall','difficulty':'basic'},
         {'id':'s2','scenario_id':'story','stage':2,'correct':False,
          'category':'two_hop','difficulty':'expert'}])}
    progression_detail_csv(sample,tmp_path)
    assert 'first_failed_stage' in (tmp_path/'progression_by_scenario.csv').read_text()
    assert 'story,2,1,False,2' in (tmp_path/'progression_by_scenario.csv').read_text()
    assert 'expert,1,0.0' in (tmp_path/'progression_by_difficulty.csv').read_text()

def test_generated_banks_are_reproducible_without_regenerating_old_banks(tmp_path, monkeypatch):

    from research.challenge_banks_0097 import generate_challenge_banks_0097 as generator


    assert generator.ROOT == TASK.resolve()
    files = [p for version in ('0095', '0096', '0097') for p in TASK.glob(f'*{version}.json')]
    before = {p.name: p.read_bytes() for p in files}
    for name, content in before.items():
        (tmp_path / name).write_bytes(content)
    monkeypatch.setattr(generator, 'ROOT', tmp_path)
    generator.main()
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == before
