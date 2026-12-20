"""Model D train-only vocabulary statistics and temporary BPE trial."""
import csv
import gzip
import hashlib
import json

import numpy as np
import pytest
from tokenizers import Tokenizer, decoders, models, pre_tokenizers

from research.model_d import vocabulary_analysis as audit


def corpus(root):
    root.mkdir()
    symbols = ['<|pad|>', '<|eos|>', '<|unk|>'] + sorted(pre_tokenizers.ByteLevel.alphabet())
    tok = Tokenizer(models.BPE({s: i for i, s in enumerate(symbols)}, []))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tok.save(str(root / 'tokenizer.json'))
    sha = audit.file_sha256(root / 'tokenizer.json')
    sources = {'long_usgpo': {'weight': .75}, 'other': {'weight': .25}}
    manifest = dict(format_version='weighted_packed_mixture_v1', sources=sources,
                    vocab_size=len(symbols), token_dtype='uint16', eos_token_id=1, tokenizer_sha256=sha)
    (root / 'mixture_manifest.json').write_text(json.dumps(manifest))
    for name in sources:
        folder = root / name
        folder.mkdir()
        info = dict(dataset='common-pile/usgpo_filtered', revision='fixture', tokenizer_sha256=sha, eos_token_id=1)
        (folder / 'source_manifest.json').write_text(json.dumps(info))
        np.array(tok.encode('(validationOnly)').ids + [1], np.uint16).tofile(folder / 'val_shard_00000.bin')
        with gzip.open(folder / 'provenance.jsonl.gz', 'wt') as stream, (folder / 'train_shard_00000.bin').open('wb') as f:
            for i in range(100):
                text = ('(ab) my_var \\alpha ab ' if name == 'long_usgpo' else '(cd) myVar \\beta cd ') * 9 + str(i)
                ids = tok.encode(text).ids
                np.array(ids + [1], np.uint16).tofile(f)
                row = dict(id=f'BILLS-{i}', split='train', tokens_excluding_eos=len(ids),
                           text_sha256=audit.normalized_text_hash(text),
                           metadata={'url': 'https://www.govinfo.gov/example', 'license': 'Public Domain' if i else 'unspecified'})
                stream.write(json.dumps(row) + '\n')
    return sha


def test_train_only_reproducible_audit(tmp_path):
    root, out = tmp_path / 'mix', tmp_path / 'audit'
    sha = corpus(root)
    opts = dict(tokens=12000, holdout=2000, bills=2, additions=2)
    result = audit.run(root, out, **opts)
    assert result['trial_merges'] == 2 and result['original_tokens'] > result['expanded_tokens']
    assert result['weighted_reduction'] > 0
    assert audit.file_sha256(root / 'tokenizer.json') == sha and not list(root.rglob('*.npy'))
    with (out / 'word_frequency.csv').open() as f:
        rows = {r['surface']: r for r in csv.DictReader(f)}
    assert 'validationOnly' not in rows and ' ab' in rows and 'ab' in rows
    assert rows[' my_var']['category'] == rows[' myVar']['category'] == 'identifier'
    assert rows[' \\alpha']['category'] == 'math'
    samples = json.loads((out / 'corpus_sampling_manifest.json').read_text())['sources']
    row = rows['ab']
    assert float(row['weighted_per_million']) == pytest.approx(
        .75 * 1e6 * int(row['count']) / samples['long_usgpo']['discovery']['tokens'])
    assert int(row['distinct_spans']) == samples['long_usgpo']['discovery']['distinct_spans']
    with (out / 'token_frequency.csv').open() as f:
        counts = list(csv.DictReader(f))
    assert int(counts[1]['count']) == 0
    assert sum(int(r['count']) for r in counts) == result['discovery_tokens']
    assert sum(float(r['weighted_per_million']) for r in counts) == pytest.approx(1e6)
    text = (out / 'licensed_corpus_sample.txt').read_bytes()
    records = [json.loads(line) for line in (out / 'licensed_corpus_provenance.jsonl').read_text().splitlines()]
    assert [r['id'] for r in records] == ['BILLS-1', 'BILLS-2']
    for r in records:
        start = r['byte_start']
        assert hashlib.sha256(text[start:start+r['byte_length']]).hexdigest() == r['exported_sha256']
    with pytest.raises(FileExistsError):
        audit.run(root, out, **opts)
    second = tmp_path / 'repeat'
    audit.run(root, second, **opts)
    for f in out.iterdir():
        assert f.read_bytes() == (second / f.name).read_bytes()


def test_refuse_unverified_text(tmp_path):
    root = tmp_path / 'mix'
    corpus(root)
    path = root / 'long_usgpo' / 'provenance.jsonl.gz'
    with gzip.open(path, 'rt') as f:
        record = json.loads(next(f))
    record['metadata']['license'] = 'Public Domain'
    record['text_sha256'] = 'unverified'
    with gzip.open(path, 'wt') as f:
        f.write(json.dumps(record) + '\n')
    with pytest.raises(ValueError, match='Provenance mismatch'):
        audit.export_sample(root, tmp_path, 1)
    assert not (tmp_path / 'licensed_corpus_sample.txt').read_bytes()
