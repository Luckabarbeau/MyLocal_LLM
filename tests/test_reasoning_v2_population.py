"""Exact full-population and adversarial verifier tests; no model or GPU needed."""
import copy
import json
from collections import Counter

import pytest
import sympy as sp

from benchmarks.reasoning_v2.bank import digest, load as load_pilot_schema
from benchmarks.reasoning_v2.formal import (expected_answer, expression,
                                            validate_case, verify_answer)
from benchmarks.reasoning_v2.population import (TARGETS, TASKS, TIER_SIZES, build,
                                               load_bank, load_population,
                                               validate_population, _dependency_clusters)


@pytest.fixture(scope='module', params=['math','logic'])
def population(request):
    return load_bank(TASKS/f'{request.param}_reasoning_v2_full.json')


def test_exact_counts_and_reproducibility(population):
    domain=population['domain']
    assert digest(build(domain))==digest(population)
    assert Counter(c['category'] for c in population['cases'])==Counter(TARGETS[domain])
    assert len(population['cases'])==TIER_SIZES[domain]['full']
    assert {c['difficulty'] for c in population['cases']}==set(range(1,7))
    assert len({c['template_id'] for c in population['cases']})==5*len(TARGETS[domain])
    # Reusing the frozen pilot loader is safe for schema/hash inspection only.
    assert load_pilot_schema(TASKS/f'{domain}_reasoning_v2_full.json')['cases_sha256']==population['cases_sha256']
    counts=Counter(c['correct_choice'] for c in population['cases'])
    assert counts==Counter({i:len(population['cases'])//4 for i in range(4)})


@pytest.mark.parametrize('domain,unseen,identity_hash,problem_hash',[
    ('math',False,'5fb39711fdd7c164cf1c0835f65b02ae2f0d80c6f2c8a1762de85d670d127a9b',
     '38a5aefa1f5005203f9570fdcba2cc3ced771669781fdc28289811a02805c531'),
    ('logic',False,'cca9fc1d689a1f1cd6e172dddbedb71e43d91d3954809f371708c8c9f3b9b2fc',
     '33b5a87712891d2195ae261cd43747543d253fe2cb67fa24dd9c2e1ae35ebb58'),
    ('math',True,'437d0f7e746238a9264db474509e8c10591a4acf94f83f9a9711c8e4aabf5f33',
     '6aeed03e1107cd3bd96f1d40e37f0cce2f6e3c39fe19c3fb376d50d9a3cba9f7'),
    ('logic',True,'73944de29c2645c9ccc4cf1c7a11c47491d1703f333e395c7cce831a16a83239',
     '2ba2d2187a4f6ae6bce0d7f4e3d86be35c48a1a876f69d199fc125c69a13c245'),
])
def test_v3_preserves_ids_questions_families_and_problems(domain,unseen,identity_hash,problem_hash):
    bank=build(domain,unseen=unseen)
    assert bank['population_version']==3
    assert digest(sorted(c['id'] for c in bank['cases']))==identity_hash
    fields=('id','formal','question','family_id','expected','difficulty','template_id')
    problems=[{**{k:c[k] for k in fields},'choices':sorted(c['choices'])} for c in bank['cases']]
    assert digest(sorted(problems,key=lambda c:c['id']))==problem_hash


@pytest.mark.parametrize('domain,unseen',[(d,u) for d in ('math','logic') for u in (False,True)])
def test_candidates_share_canonical_syntax(domain,unseen):
    bank=build(domain,unseen=unseen)
    for case in bank['cases']:
        if case['answer_type']!='expression':
            continue
        f=case['formal']
        values=[expression(text,f.get('symbols',[]),f.get('nonzero',[])) for text in case['choices']]
        # The same transformation applies to all positions, with no padding,
        # unevaluated offset suffixes, or privileged correct-only simplification.
        assert case['choices']==[str(sp.expand(sp.cancel(v))) for v in values]
        assert all(sp.cancel(a-b)!=0 for i,a in enumerate(values) for b in values[i+1:])
        assert case['expected']==case['choices'][case['correct_choice']]


@pytest.mark.parametrize('unseen',[False,True])
def test_math_character_length_shortcuts(unseen):
    cases=build('math',unseen=unseen)['cases']
    # A gross shortcut guard (not a claim of statistical independence or absence
    # of bias): also test the inverse heuristic so the leak is not just reversed.
    for direction in (1,-1):
        correct=sum(min(range(4),key=lambda i:(direction*len(c['choices'][i]),i))==c['correct_choice']
                    for c in cases)
        assert correct/len(cases)<0.4


def test_nested_frozen_membership(population):
    domain=population['domain']
    previous=set()
    for tier,size in TIER_SIZES[domain].items():
        members=population['tier_ids'][tier]
        assert len(members)==size
        indexed={c['id']:c for c in population['cases']}
        rows=[indexed[identity] for identity in members]
        assert Counter(c['correct_choice'] for c in rows)==Counter({i:size//4 for i in range(4)})
        assert {c['category'] for c in rows}==set(TARGETS[domain])
        assert {c['template_id'] for c in rows}=={c['template_id'] for c in population['cases']}
        assert {c['difficulty'] for c in rows}==set(range(1,7))
        if domain=='logic':
            assert {'entailed','contradicted','undetermined','inconsistent'}<={c['inference_class'] for c in rows}
        assert previous<=set(members)
        previous=set(members)
    for tier in ('fast','standard'):
        selected=load_population(domain,tier)
        assert [c['id'] for c in selected['cases']]==population['tier_ids'][tier]
        assert selected['cases_sha256']==digest(selected['cases'])
        assert selected['source_cases_sha256']==population['cases_sha256']
        assert validate_population(selected)['count']==TIER_SIZES[domain][tier]


@pytest.mark.parametrize('domain,unseen',[(d,u) for d in ('math','logic') for u in (False,True)])
def test_completion_and_open_conditions_are_distinct(domain,unseen):
    for c in build(domain,unseen=unseen)['cases']:
        assert c['completion'].startswith(c['question']+'\n')
        cue=c['completion'][len(c['question'])+1:]
        assert cue in {'The requested result is','The resulting expression is','The conclusion is','Thus x ='}
        assert c['completion'].rstrip()!=(c['question']+'\nAnswer:').rstrip()
        assert 'Answer:' not in cue
        assert not verify_answer(c,cue)['correct']


def test_dependency_clusters_are_connected_not_renamed(population):
    clusters=population['dependency_clusters']
    family_cluster={family:cluster for cluster,members in clusters.items() for family in members}
    assert population['recommended_sampling_unit']=='dependency_cluster_id'
    assert digest(clusters)==population['dependency_clusters_sha256']
    worlds={}
    for c in population['cases']:
        cluster=c['dependency_cluster_id']
        assert cluster==family_cluster[c['family_id']]
        world=digest(c['formal'])
        if world in worlds:
            assert worlds[world]==cluster
        worlds[world]=cluster
    assert len(clusters)<len(family_cluster)
    assert clusters==_dependency_clusters(list(reversed(population['cases'])))


def test_dependency_clusters_include_transitive_family_links():
    cases=[{'family_id':f,'formal':{'world':w}} for f,w in [('A',1),('B',1),('B',2),('C',2),('D',3)]]
    clusters=_dependency_clusters(cases)
    assert sorted(sorted(members) for members in clusters.values())==[['A','B','C'],['D']]


def test_mapping_and_answer_certification(population):
    indexed={c['id']:c for c in population['cases']}
    robust=counterfactual=changed=0
    for c in population['cases']:
        assert verify_answer(c,c['expected'])['correct']
        assert verify_answer(c,'Answer: '+c['expected']+'\nuncertified later prose')['correct']
        base_id=c['robustness']['of']
        if base_id:
            base=indexed[base_id]
            assert c['formal']==base['formal']
            assert c['question']!=base['question']
            robust+=1
        if c['counterfactual_of']:
            assert len(c['counterfactual']['changed_paths'])==1
            counterfactual+=1
            changed+=c['counterfactual']['answer_changed']
    assert robust>=len(indexed)//3
    assert counterfactual>=len(indexed)//5
    assert changed>50


@pytest.mark.parametrize('domain',['math','logic'])
def test_structurally_held_out_unseen(domain):
    unseen=load_population(domain,'unseen')
    full=build(domain)
    assert digest(unseen)==digest(build(domain,unseen=True))
    assert len(unseen['cases'])==12*len(TARGETS[domain])
    assert not ({c['template_id'] for c in full['cases']} & {c['template_id'] for c in unseen['cases']})
    assert not ({c['id'] for c in full['cases']} & {c['id'] for c in unseen['cases']})
    assert {c['category'] for c in unseen['cases']}==set(TARGETS[domain])


@pytest.mark.parametrize('text',[
    '__import__("os").system("false")','x.__class__','[x for x in ()]',
    'lambda: 1','sin(x)','x**10000','(x**6)**6','1/0','0/x',
    'x/x','1/(x-1)','(1000000**6)**6','True','1e999',
])
def test_bounded_untrusted_expression(text):
    with pytest.raises((ValueError,SyntaxError,TypeError)):
        expression(text,['x'])


def test_exact_equivalence_and_domain_preservation():
    c=next(c for c in build('math')['cases'] if c['category']=='symbolic')
    assert verify_answer(c,c['formal']['expression'])['correct']
    assert not verify_answer(c,'('+c['expected']+')+1')['correct']
    assert not verify_answer(c,'('+c['expected']+')+0/x')['correct']
    assert expression('0.125')==expression('1/8')
    assert expression('2/r/r',['r'],['r'])==expression('2/r**2',['r'],['r'])
    assert verify_answer(c,'')['status']=='incomplete'
    assert verify_answer(c,'This is probably '+c['expected'])['status']=='unparseable'
    assert not verify_answer(c,'wrong\n'+c['expected'])['correct']


def test_ground_truth_is_recomputed_not_trusted():
    c=copy.deepcopy(build('math')['cases'][0])
    wrong=c['choices'][(c['correct_choice']+1)%4]
    c['expected']=wrong
    c['correct_choice']=c['choices'].index(wrong)
    with pytest.raises(ValueError,match='ground truth mismatch'): validate_case(c)
    c=copy.deepcopy(next(c for c in build('logic')['cases'] if c['expected']!='inconsistent premises'))
    c['expected']='inconsistent premises'
    with pytest.raises(ValueError): validate_case(c)


def test_independent_oracle_examples():
    assert expected_answer({'kind':'matrix','matrix':[[2,3],[4,5]],'operation':'determinant'})=='-2'
    assert expected_answer({'kind':'probability','outcomes':[0,1,2], 'weights':[1,2,1],
                            'operation':'variance'})=='1/2'
    assert expected_answer({'kind':'numerical','symbols':['x'],'expression':'x**2-2',
                            'interval':['2','1'],'method':'newton'})=='3/2'
    boolean={'kind':'boolean','entities':['P','Q'],
             'constraints':[['implies','P','Q'],'Q'],'query':'P'}
    assert expected_answer(boolean)=='cannot be determined'
    boolean['constraints']+=['P',['not','Q']]
    assert expected_answer(boolean)=='inconsistent premises'
    causal={'kind':'causal','inputs':{'A':True},'equations':[['B','A'],['C','B']],
            'interventions':{'B':False},'query':'C'}
    assert expected_answer(causal)=='no'


def test_hash_and_membership_tampering(tmp_path):
    data=build('math')
    data['cases'][0]['expected']='42'
    path=tmp_path/'bad.json'; path.write_text(json.dumps(data))
    with pytest.raises(ValueError,match='hash mismatch'): load_bank(path)
    data=build('math')
    data['tier_ids']['fast'][0]='nonexistent'
    with pytest.raises(ValueError,match='membership hash'): validate_population(data)


@pytest.mark.parametrize('domain,tier',[('other','full'),('math','pilot'),('logic','giant')])
def test_reject_invalid_selection(domain,tier):
    with pytest.raises(ValueError): load_population(domain,tier)
