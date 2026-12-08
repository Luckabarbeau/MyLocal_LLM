"""CPU groundwork tests: actual autoregression + existing live scheduler."""
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
from benchmarks.reasoning_v2.bank import build, load, digest
from benchmarks.reasoning_v2.verify import verify, expression, graph_answer, implication_answer, validate_case
from benchmarks.reasoning_v2.evaluate import run_reasoning_pilot, _score_ids, score_choice
from benchmarks.live_suite import LiveBenchmarkScheduler

ROOT=Path(__file__).resolve().parents[1]
TASKS=ROOT/'benchmarks/tasks'

class ByteTokenizer:
    eos_token='\x02'
    def encode(self,text): return list(text.encode('utf-8'))
    def decode(self,ids): return bytes(ids).decode('utf-8',errors='replace')

@pytest.mark.parametrize('domain',['math','logic'])
def test_bank_reproducible_and_valid(domain):
    bank=build(domain); stored=load(TASKS/f'{domain}_reasoning_v2_pilot.json')
    # JSON lists versus Python tuples are equivalent canonical serialization.
    assert digest(bank)==digest(stored)
    assert len(bank['cases'])==60
    assert [sum(c['correct_choice']==i for c in bank['cases']) for i in range(4)]==[15]*4
    for case in stored['cases']: validate_case(case)

def test_symbolic_equivalence_and_domain_safety():
    case=build('math')['cases'][0]
    assert verify(case,'x=c/a-b/a')['correct']
    assert not verify(case,'(c+b)/a')['correct']
    assert not verify(case,'(c-b)*x/(a*x)')['correct']
    assert not verify(case,'(c-b)/a + 0/(x)')['correct']
    for bad in ('__import__("os").system("echo unsafe")','a.__class__','a**999999','a/0','(a+b)**2'):
        with pytest.raises((ValueError,SyntaxError)): expression(bad,['a','b'])

def test_order_and_implication_ground_truth():
    bank={c['id']:c for c in build('logic')['cases']}
    assert graph_answer(bank['logic_chain_max_0']['formal'])=='Alice'
    assert graph_answer(bank['logic_partial_max_0']['formal'])=='cannot be determined'
    assert graph_answer(bank['logic_partial_min_0']['formal'])=='Charlie'
    assert graph_answer(bank['logic_cycle_0']['formal'])=='inconsistent premises'
    assert implication_answer(bank['logic_modus_tollens_0']['formal'])=='no'
    assert implication_answer(bank['logic_converse_0']['formal'])=='cannot be determined'
    assert verify(bank['logic_partial_max_0'],'Cannot be determined.')['correct']
    assert not verify(bank['logic_chain_max_0'],'Alice is not the tallest; Bob is.')['correct']

def test_score_target_alignment_and_no_truncation():
    class Next:
        def forward(self,ids,return_cache=False):
            assert not return_cache
            arr=np.zeros((*ids.shape,256)); arr[:,:,ord('a')]=2; arr[:,:,ord('b')]=1
            return arr
    model=Next(); tok=ByteTokenizer()
    score=score_choice(model,tok,'x','ab',10,3)
    assert score['token_ranks']==[1,2]
    assert score['first_token_top'][0]['text']=='a'
    assert score['sum_logprob']==pytest.approx(sum(score['token_logprobs']))
    with pytest.raises(ValueError): _score_ids(model,tok,[1]*9,[2]*5,10)

def real_small_model():
    from mini_llm.config import ModelConfig
    from mini_llm.model.decoder_lm import DecoderLanguageModel
    cfg=ModelConfig(tokenizer_vocab_size=256,context_length=512,n_layers=1,d_model=32,
        n_q_heads=4,n_kv_heads=2,d_head=8,n_experts=1,top_k=1,d_ff=64,ffn_mode='dense')
    return DecoderLanguageModel(cfg,dtype='float32')

def test_real_model_generation_and_scheduler(tmp_path):
    # This uses actual repository TextGenerator, not a mock returning the key.
    model=real_small_model(); tok=ByteTokenizer()
    bank=TASKS/'logic_reasoning_v2_pilot.json'; case='logic_chain_max_0'
    config={'version':1,'on_error':'raise','output_root':str(tmp_path/'results'),'benchmarks':[
      {'id':'logic_reasoning_v2_pilot','type':'reasoning_v2_pilot','every_supervised_tokens':500,
       'parameters':{'tasks':str(bank),'task_ids':[case],'max_context':512,'max_new_tokens':3,'top_k_predictions':3}}]}
    path=tmp_path/'suite.json'; path.write_text(json.dumps(config))
    trainer=SimpleNamespace(step=1,supervised_tokens_total=499,supervised_tokens_provenance='test',model=model)
    scheduler=LiveBenchmarkScheduler.from_file(path,tok,trainer)
    scheduler.maybe_run(trainer)
    assert not (tmp_path/'results').exists()
    trainer.step=2; trainer.supervised_tokens_total=501
    state=np.random.get_state()
    weights=[(p.data.copy(),p.grad.copy() if p.grad is not None else None) for p in model.parameters()]
    scheduler.maybe_run(trainer)
    for param,(data,grad) in zip(model.parameters(),weights):
        assert np.array_equal(param.data,data)
        if grad is not None: assert np.array_equal(param.grad,grad)
    after=np.random.get_state(); assert np.array_equal(state[1],after[1]) and state[2:]==after[2:]
    dest=tmp_path/'results/step_00000002/logic_reasoning_v2_pilot'
    event=json.loads((dest/'result.json').read_text()); assert event['status']=='complete'
    assert event['threshold_crossed']==500
    assert (dest/'report.html').is_file()
    c=event['results']['cases'][0]
    for mode in ('completion_free','open_free'):
        assert c[mode]['generated_token_ids']
        assert len(c[mode]['actual_prefix_reference_forward']['token_logprobs'])==len(c[mode]['generated_token_ids'])
        assert c[mode]['prompt'] not in (c['mcq_prompt'],)
        # Greedy output at every actual prefix must be a top-ranked token for this CPU model.
        assert c[mode]['actual_prefix_reference_forward']['token_ranks']==[1]*len(c[mode]['generated_token_ids'])
    assert c['completion_free']['prompt']==c['completion_prompt']
    assert len(c['completion_candidates']['scores'])==4
    assert len(c['explicit_mcq']['scores'])==4
    assert 'completion_free_accuracy' in (tmp_path/'results/metrics.csv').read_text().splitlines()[0]
    # Compatible results reuse; a missing report cannot masquerade as complete.
    (dest/'report.html').unlink()
    with pytest.raises(ValueError,match='missing report'):
        scheduler._evaluate_one(config['benchmarks'][0],model,dest,step=2,total=501,
                                provenance='test',crossed=500,unit='supervised_tokens')


def test_actual_math_generation_and_counterfactual_metrics():
    model=real_small_model(); tok=ByteTokenizer()
    result=run_reasoning_pilot(model,tok,tasks=TASKS/'math_reasoning_v2_pilot.json',
        task_ids=['math_linear0_0','math_scale1_0','math_validity0_0'],max_context=512,max_new_tokens=4)
    assert result['count']==3
    assert all(c['completion_free']['generated_token_ids'] and c['open_free']['generated_token_ids'] for c in result['cases'])
    assert result['summary']['overall']['count']==3
    result=run_reasoning_pilot(model,tok,tasks=TASKS/'logic_reasoning_v2_pilot.json',
        task_ids=['logic_chain_max_0','logic_partial_max_0'],max_context=512,max_new_tokens=4)
    assert result['summary']['counterfactual_pairs']['count']==1
    assert set(result['summary']['by_answerability'])=={'answerable','undetermined'}
