"""Small offline fixtures in the logical-pair campaign's two gzip formats."""
import gzip
import hashlib
import json
from collections import Counter

import pytest
from tokenizers import Tokenizer, models, processors

from mini_llm.data.jepa import Pair, PairStream
from mini_llm.tokenizer import FastBPETokenizer


def digest(obj):
    data = json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(',', ':'))
    return hashlib.sha256(data.encode()).hexdigest()


@pytest.fixture
def campaign(tmp_path):
    vocab = ['<|pad|>', '<|eos|>', '<|unk|>', '<|bos|>', 'a', 'b', 'english', 'math']
    tok = Tokenizer(models.WordLevel(dict(zip(vocab, range(len(vocab)))), unk_token='<|unk|>'))
    tok.post_processor = processors.TemplateProcessing(
        single='<|bos|> $A <|eos|>', special_tokens=[('<|bos|>', 3), ('<|eos|>', 1)])
    path = tmp_path / 'tokenizer.json'
    tok.save(str(path))
    manifest = dict(first=100, count=12, shard_size=6,
                    export=dict(seed=42, split_by='structure', eval_fraction=.1),
                    source=dict(tokenizer=hashlib.sha256(path.read_bytes()).hexdigest()))
    (tmp_path / 'manifest.json').write_text(json.dumps(manifest))
    (tmp_path / '000000000099').mkdir()
    (tmp_path / '.work-100').mkdir()
    (tmp_path / '.work-100' / 'verified.json').write_text('not published')
    return tmp_path


def publish(root, first=100, *, change=None, reverse=False):
    folder = root / f'{first:012d}'
    folder.mkdir(exist_ok=True)
    compact, full = [], []
    for i, split in enumerate(('train', 'eval', 'train', 'eval', 'train', 'eval')):
        index = first + i
        group = next(digest(n) for n in range(1000)
                     if (int(digest([42, digest(n)])[:16], 16) < .1 * 2**64) == (split == 'eval'))
        label = 'a_entails_b' if i == 1 else 'incompatible'
        row = dict(index=index, verification=dict(label='equivalent'),
                   negative=None if i == 5 else dict(mutation='edit', verification=dict(label=label)),
                   english=dict(negative=None if i == 5 else dict(text='english')))
        if i == 3:
            row['representations'] = dict(negative=dict(text='math', format='math'))
        positive = dict(index=index, source_line=index - 99, ids_a=[4, 5], ids_b=[5],
                        split=split, split_by='structure', split_seed=42, eval_fraction=.1,
                        split_group=group, split_hash=digest([42, group])[:16],
                        verification=dict(smt='equivalent', controlled_english='checked'))
        if change:
            change(i, positive, row)
        positive.setdefault('id', digest(row))
        compact.append(positive)
        full.append(row)
    hashes = {}
    if reverse:
        full.reverse()
    for name, rows in [('positives.jsonl.gz', compact), ('pairs.jsonl.gz', full)]:
        path = folder / name
        with gzip.open(path, 'wt') as f:
            for row in rows:
                f.write(json.dumps(row) + '\n')
        hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    report = dict(first=first, count=6, splits=Counter(r['split'] for r in compact), sha256=hashes)
    (folder / 'verified.json').write_text(json.dumps(report))
    return folder


def stream(root, split='train', seed=11):
    return PairStream(root, split=split, seed=seed, tokenizer=root / 'tokenizer.json')


def test_training_never_opens_research_or_encodes_positives(campaign):
    folder = publish(campaign)
    (folder / 'pairs.jsonl.gz').unlink()
    tok = FastBPETokenizer.load(str(campaign / 'tokenizer.json'))
    data = PairStream(campaign, split='train', seed=1, tokenizer=tok)
    assert set(data.take(3)) == {Pair(i, (4, 5), (5,)) for i in (100, 102, 104)}
    assert data.take(0) == []
    with pytest.raises(ValueError, match='distinct'):
        data.take(4)


def test_eval_join_label_selected_representation_and_no_special_tokens(campaign):
    publish(campaign, reverse=True)
    tok = Tokenizer.from_file(str(campaign / 'tokenizer.json'))
    assert tok.encode('math').ids == [3, 7, 1]
    data = PairStream(campaign, split='eval', seed=1, tokenizer=tok)
    assert set(data.take(3)) == {
        Pair(101, (4, 5), (5,), (6,), 'a_entails_b'),
        Pair(103, (4, 5), (5,), (7,), 'incompatible'),
        Pair(105, (4, 5), (5,)),
    }


@pytest.mark.parametrize('split', ['train', 'eval'])
def test_json_cursor_across_shards_and_wrap(campaign, split):
    publish(campaign, 106)
    publish(campaign)
    data = stream(campaign, split)
    cycle = data.take(6)
    assert len({p.index for p in cycle}) == 6
    assert cycle == stream(campaign, split).take(6)
    assert cycle != stream(campaign, split, seed=97).take(6)
    for size in (2, 1, 2):
        data.take(size)
        state = json.loads(json.dumps(data.state_dict()))
        restored = stream(campaign, split)
        restored.load_state_dict(state)
        expected = data.take(6)
        assert len({p.index for p in expected}) == 6
        assert restored.take(1) + restored.take(5) == expected
        assert restored.state_dict() == data.state_dict()


def test_random_validation_is_uniform_over_train_indices_and_disjoint(campaign):
    import random
    publish(campaign, reverse=True)
    publish(campaign, 106)
    population = [100, 102, 104, 106, 108, 110]
    for seed in (11, 42, 97):
        options = dict(seed=seed, tokenizer=campaign/'tokenizer.json', random_holdout=2)
        train = PairStream(campaign, split='train', **options)
        val = PairStream(campaign, split='eval', **options)
        expected = set(random.Random(f'jepa-holdout-v1:{seed}').sample(population, 2))
        held = val.take(2)
        assert {p.index for p in held} == expected
        assert all(p.negative == (6,) for p in held)
        assert val.take(2) == held
        items = train.take(4)
        assert {p.index for p in items} == set(population) - expected
        assert all(p.negative is None for p in items)
        train.take(1)
        resumed = PairStream(campaign, split='train', **options)
        resumed.load_state_dict(train.state_dict())
        assert resumed.take(4) == train.take(4)
        with pytest.raises(ValueError, match='cursor'):
            stream(campaign, seed=seed).load_state_dict(train.state_dict())
    with pytest.raises(ValueError, match='leave training'):
        PairStream(campaign, split='train', seed=42, tokenizer=campaign/'tokenizer.json', random_holdout=6)


@pytest.mark.parametrize('prefix', [1, 2, 3, 4])
def test_random_fork_preserves_original_order(campaign, prefix):
    publish(campaign)
    publish(campaign, 106)
    for seed in range(10):
        original = stream(campaign, seed=seed)
        order = original.take(6)
        options = dict(seed=seed, tokenizer=campaign/'tokenizer.json', random_holdout=2, holdout_after=prefix)
        train = PairStream(campaign, split='train', **options)
        held = {p.index for p in PairStream(campaign, split='eval', **options).take(2)}
        assert len(held) == 2 and held <= {p.index for p in order[prefix:]}
        expected = [p for p in order if p.index not in held]
        assert train.take(4) == expected
        if prefix < 4:
            train.seek_first_pass(prefix)
            assert train.take(4-prefix) == expected[prefix:]
            restored = PairStream(campaign, split='train', **options)
            restored.load_state_dict(train.state_dict())
            assert restored.take(4) == expected


def test_reject_cursor_drift_and_bad_offsets(campaign):
    publish(campaign)
    data = stream(campaign)
    state = data.state_dict()
    for change in [dict(split='eval'), dict(seed=0), dict(offset=3), dict(shard=-1), dict(offset=True)]:
        with pytest.raises(ValueError, match='cursor'):
            data.load_state_dict(dict(state, **change))
    assert data.state_dict() == state
    publish(campaign, 106)
    with pytest.raises(ValueError, match='cursor'):
        stream(campaign).load_state_dict(state)


def test_manifest_tokenizer_and_empty_inventory(campaign):
    with pytest.raises(ValueError, match='no verified'):
        stream(campaign)
    publish(campaign)
    tok = Tokenizer.from_file(str(campaign / 'tokenizer.json'))
    tok.add_tokens(['wrong'])
    with pytest.raises(ValueError, match='tokenizer'):
        PairStream(campaign, split='train', seed=1, tokenizer=tok)
    (campaign / 'tokenizer.json').write_bytes(b'{}')
    with pytest.raises(ValueError, match='tokenizer'):
        stream(campaign, 'eval')


@pytest.mark.parametrize('split,name', [('train', 'positives'), ('eval', 'pairs')])
def test_lazy_digest_check_and_atomic_cursor(campaign, split, name):
    folder = publish(campaign)
    data = stream(campaign, split)
    before = data.state_dict()
    with (folder / f'{name}.jsonl.gz').open('ab') as f:
        f.write(b'corrupt')
    with pytest.raises(ValueError, match='SHA-256'):
        data.take(1)
    assert data.state_dict() == before


@pytest.mark.parametrize('bad', [[], [True], [-1], [8], [1], [3, 4], [4.0], '4'])
def test_reject_malformed_content(campaign, bad):
    publish(campaign, change=lambda i, p, r: p.update(ids_b=bad) if i == 4 else None)
    with pytest.raises(ValueError, match='content IDs'):
        stream(campaign).take(1)


def test_balanced_split_swap_is_not_silently_trained(campaign):
    def swap(i, positive, row):
        if i < 2:
            positive['split'] = ('eval', 'train')[i]
    publish(campaign, change=swap)
    with pytest.raises(ValueError, match='split provenance'):
        stream(campaign).take(1)


@pytest.mark.parametrize('change', [
    lambda p, r: p.update(id='unrelated'),
    lambda p, r: r.update(index=100),
    lambda p, r: r.update(negative=None),
    lambda p, r: r['negative']['verification'].update(label='equivalent'),
    lambda p, r: r['english']['negative'].update(text=''),
    lambda p, r: r.update(representations=dict(negative=None)),
])
def test_reject_malformed_or_mismatched_eval(campaign, change):
    publish(campaign, change=lambda i, p, r: change(p, r) if i == 1 else None)
    with pytest.raises(ValueError, match='malformed JEPA shard'):
        stream(campaign, 'eval').take(1)
