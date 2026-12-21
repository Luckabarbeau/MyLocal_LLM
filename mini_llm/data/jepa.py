"""Read the verified structural-split JEPA campaign, one shard at a time."""
from __future__ import annotations

import gzip
import hashlib
import json
import random
from dataclasses import dataclass, replace
from pathlib import Path

from mini_llm.tokenizer import FastBPETokenizer


@dataclass(frozen=True)
class Pair:
    index: int
    a: tuple[int, ...]
    b: tuple[int, ...]
    negative: tuple[int, ...] | None = None
    classification: str | None = None


@dataclass(frozen=True)
class _Shard:
    path: Path
    first: int
    count: int
    selected: int
    hashes: dict[str, str]


def _digest(value) -> str:
    # Same canonical JSON as logical_pairs.export (split hashes and research IDs).
    raw = json.dumps(value, ensure_ascii=False, separators=(',', ':'), sort_keys=True, allow_nan=False)
    return hashlib.sha256(raw.encode()).hexdigest()


def _tokenizer(tokenizer, expected):
    if isinstance(tokenizer, (str, Path)):
        from tokenizers import Tokenizer

        raw = Path(tokenizer).read_bytes()
        if hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError('tokenizer SHA-256 does not match campaign manifest')
        return Tokenizer.from_str(raw.decode('utf-8'))
    if isinstance(tokenizer, FastBPETokenizer):
        tokenizer = tokenizer._tokenizer
    if not hasattr(tokenizer, 'to_str') or not any(
        hashlib.sha256(tokenizer.to_str(pretty=pretty).encode()).hexdigest() == expected
        for pretty in (True, False)
    ):
        raise ValueError('tokenizer does not match campaign manifest; pass the original tokenizer.json path')
    return tokenizer


def _rows(shard, name):
    path = shard.path / name
    with path.open('rb') as raw:
        digest = hashlib.sha256()
        for chunk in iter(lambda: raw.read(1024 * 1024), b''):
            digest.update(chunk)
        if digest.hexdigest() != shard.hashes.get(name):
            raise ValueError(f'{path}: SHA-256 mismatch')
        raw.seek(0)
        with gzip.GzipFile(fileobj=raw) as stream:
            count = 0
            for count, line in enumerate(stream, 1):
                row = json.loads(line)
                if not isinstance(row, dict) or count > shard.count:
                    raise ValueError(f'{path}:{count}: invalid record or excess rows')
                yield row
            if count != shard.count:
                raise ValueError(f'{path}: expected {shard.count} rows, got {count}')


class PairStream:
    """Cycle a fixed seeded permutation of verified shards and their selected rows.

    ``tokenizer`` is the campaign tokenizer.json path, a tokenizers.Tokenizer or
    a loaded FastBPETokenizer. Eval includes positives without a negative too.
    The cursor names the next row; no examples or RNG objects enter checkpoints.
    """

    def __init__(self, root, *, split, seed, tokenizer, random_holdout=0, holdout_after=None):
        if split not in ('train', 'eval') or type(seed) is not int:
            raise ValueError('expected split train or eval and an integer seed')
        if type(random_holdout) is not int or random_holdout < 0:
            raise ValueError('random_holdout must be a nonnegative pair count')
        if holdout_after is not None and (not random_holdout or type(holdout_after) is not int or holdout_after < 0):
            raise ValueError('expected a nonnegative prefix for a random holdout')
        self._holdout = random_holdout
        self._ordered_holdout = holdout_after is not None
        self._reserved = {}
        source_split = 'train' if random_holdout else split
        root = Path(root)
        raw = (root / 'manifest.json').read_bytes()
        identity = hashlib.sha256(raw)
        manifest = json.loads(raw)
        try:
            self._tokenizer = _tokenizer(tokenizer, manifest['source']['tokenizer'])
            self._first, size, total = (manifest[k] for k in ('first', 'shard_size', 'count'))
            export = manifest['export']
            self._split_seed, self._fraction = export['seed'], export['eval_fraction']
            if (any(type(n) is not int for n in (self._first, size, total, self._split_seed))
                    or self._first < 0 or min(size, total) < 1 or export['split_by'] != 'structure'
                    or not 0 <= self._fraction <= 1 or export.get('holdout_min_facts') is not None
                    or export.get('holdout_min_number') is not None):
                raise ValueError('invalid campaign range or structural split')
        except (KeyError, TypeError) as exc:
            raise ValueError(f'invalid campaign manifest or tokenizer: {exc}') from exc
        self._vocab = self._tokenizer.get_vocab_size()
        self._special = {i for i, token in self._tokenizer.get_added_tokens_decoder().items() if token.special}
        self._special.update(self._tokenizer.token_to_id(f'<|{name}|>') for name in ('pad', 'bos', 'eos', 'unk'))
        self._split, self._seed = split, seed
        self._shards = []
        previous_end = self._first
        folders = (p for p in root.iterdir() if p.name.isascii() and p.name.isdecimal() and p.is_dir())
        for path in sorted(folders, key=lambda p: int(p.name)):
            marker = path / 'verified.json'
            if not marker.is_file():
                continue
            raw = marker.read_bytes()
            report = json.loads(raw)
            first = int(path.name)
            count = min(size, self._first + total - first)
            try:
                splits = report['splits']
                if (first < previous_end or count <= 0 or (first - self._first) % size
                        or report['first'] != first or report['count'] != count
                        or not isinstance(splits, dict) or set(splits) - {'train', 'eval'}
                        or any(type(n) is not int or n < 0 for n in splits.values())
                        or sum(splits.values()) != count or not isinstance(report['sha256'], dict)):
                    raise ValueError(f'{marker}: inconsistent range or split counts')
            except (KeyError, TypeError) as exc:
                raise ValueError(f'{marker}: invalid shard report: {exc}') from exc
            previous_end = first + count
            identity.update(hashlib.sha256(raw).digest())
            if splits.get(source_split, 0):
                self._shards.append(_Shard(path, first, count, splits[source_split], report['sha256']))
        if random_holdout:
            # Sample global train-row ordinals, not shards or symbolic templates.
            # Map them to shard-local ordinals without opening the corpus at startup.
            population = sum(s.selected for s in self._shards)
            if random_holdout >= population:
                raise ValueError('random holdout must leave training pairs available')
            rng = random.Random(f'jepa-holdout-v1:{seed}')
            if self._ordered_holdout:
                # A fork samples positions in the original shuffled first pass, not file order.
                if population - holdout_after < random_holdout:
                    raise ValueError('insufficient unseen pairs for random validation')
                random.Random(seed).shuffle(self._shards)
                identity.update(_digest(['remaining-v1', holdout_after]).encode())
            ranks = sorted(rng.sample(range(holdout_after or 0, population), random_holdout), reverse=True)
            identity.update(_digest(['random-holdout-v1', ranks]).encode())
            selected = []
            base = 0
            for shard in self._shards:
                reserved = set()
                while ranks and ranks[-1] < base + shard.selected:
                    reserved.add(ranks.pop() - base)
                if reserved:
                    self._reserved[shard.first] = reserved
                base += shard.selected
                count = len(reserved) if split == 'eval' else shard.selected - len(reserved)
                if count:
                    selected.append(replace(shard, selected=count))
            self._shards = selected
        self._size = sum(s.selected for s in self._shards)
        if not self._size:
            raise ValueError(f'no verified {split} pairs')
        if not self._ordered_holdout:
            random.Random(seed).shuffle(self._shards)
        self._identity = identity.hexdigest()
        self._shard = self._offset = 0
        self._cached = None
        self._pairs = []

    def _content(self, ids, index):
        if not isinstance(ids, list) or not ids or any(
            type(i) is not int or not 0 <= i < self._vocab or i in self._special for i in ids
        ):
            raise ValueError(f'index {index}: invalid content IDs')
        return tuple(ids)

    def _read(self, shard):
        pairs = {}
        research_ids = {}
        ordinal = 0
        reserved = self._reserved.get(shard.first, ())
        order = None
        if self._ordered_holdout and reserved:
            count = shard.selected + len(reserved) if self._split == 'train' else None
            if count is not None:
                order = list(range(count))
                random.Random(f'{self._seed}:{shard.first}').shuffle(order)
                reserved = {order[i] for i in reserved}
        for index, row in enumerate(_rows(shard, 'positives.jsonl.gz'), shard.first):
            # Do not trust a relabelled eval row even if the two split totals still balance.
            h = _digest([self._split_seed, row['split_group']])[:16]
            split = 'eval' if int(h, 16) < self._fraction * 2**64 else 'train'
            proof = row['verification']
            if (type(row['index']) is not int or row['index'] != index
                    or row['source_line'] != index - self._first + 1
                    or row['split'] != split or row['split_hash'] != h
                    or row['split_by'] != 'structure' or row['split_seed'] != self._split_seed
                    or row['eval_fraction'] != self._fraction or not isinstance(row['split_group'], str)
                    or proof['smt'] != 'equivalent' or proof['controlled_english'] != 'checked'
                    or proof.get('decoded_smt', 'equivalent') != 'equivalent'
                    or 'negative' in row or 'classification' in row):
                raise ValueError(f'index {index}: invalid positive, verification or split provenance')
            if self._holdout:
                if split != 'train':
                    continue
                if self._ordered_holdout and self._split == 'eval':
                    split = 'eval'
                else:
                    split = 'eval' if ordinal in reserved else 'train'
                ordinal += 1
            if split == self._split:
                pairs[index] = Pair(index, self._content(row['ids_a'], index), self._content(row['ids_b'], index))
                if split == 'eval':
                    research_ids[index] = row['id']
        if self._holdout and self._split == 'train' and ordinal != shard.selected + len(reserved):
            raise ValueError('verified train count mismatch')
        if self._ordered_holdout and self._split == 'eval':
            indices = list(pairs)
            random.Random(f'{self._seed}:{shard.first}').shuffle(indices)
            pairs = {indices[i]: pairs[indices[i]] for i in sorted(reserved)}
        if len(pairs) != shard.selected:
            raise ValueError('verified split count mismatch')
        if self._split == 'eval':
            self._join(shard, pairs, research_ids)
        result = list(pairs.values())
        if order is not None:
            selected = dict(zip((i for i in range(len(order)) if i not in reserved), result, strict=True))
            return [selected[i] for i in order if i in selected]
        random.Random(f'{self._seed}:{shard.first}').shuffle(result)
        return result

    def seek_first_pass(self, processed):
        """Position a verified first-pass stream without rereading earlier payloads."""
        if self._ordered_holdout and processed == self._size:
            # Reserving the entire remaining suffix completes the filtered pass.
            processed = 0
        if self._split != 'train' or not 0 <= processed < self._size:
            raise ValueError('expected an incomplete first training pass')
        for pos, shard in enumerate(self._shards):
            if processed < shard.selected:
                self._shard, self._offset = pos, processed
                return
            processed -= shard.selected

    def _join(self, shard, pairs, research_ids):
        seen = set()
        for row in _rows(shard, 'pairs.jsonl.gz'):
            index = row['index']
            if (type(index) is not int or not shard.first <= index < shard.first + shard.count
                    or index in seen):
                raise ValueError(f'invalid or duplicate research index {index}')
            seen.add(index)
            if index not in pairs:
                continue
            expected = 'train' if self._holdout else 'eval'
            if research_ids[index] != _digest(row) or row.get('split', expected) != expected:
                raise ValueError(f'index {index}: eval research record mismatch')
            negative = row['negative']
            views = row['representations'] if 'representations' in row else row['english']
            view = views['negative']
            if negative is None and view is None:
                continue
            text = view['text']
            label = negative['verification']['label']
            if (not isinstance(text, str) or not text.strip()
                    or label not in ('incompatible', 'partial_compatibility', 'a_entails_b', 'b_entails_a')):
                raise ValueError(f'index {index}: invalid negative text or classification')
            ids = self._tokenizer.encode(text, add_special_tokens=False).ids
            pairs[index] = replace(pairs[index], negative=self._content(ids, index), classification=label)

    def take(self, count: int) -> list[Pair]:
        if type(count) is not int or not 0 <= count <= self._size:
            raise ValueError(f'count must be between 0 and {self._size} for distinct indices')
        result = []
        pos, offset = self._shard, self._offset
        while len(result) < count:
            shard = self._shards[pos]
            if pos != self._cached:
                try:
                    self._pairs = self._read(shard)
                except (KeyError, TypeError, ValueError, EOFError, gzip.BadGzipFile) as exc:
                    raise ValueError(f'{shard.path}: malformed JEPA shard: {exc}') from exc
                self._cached = pos
            end = min(shard.selected, offset + count - len(result))
            result.extend(self._pairs[offset:end])
            offset = end
            if offset == shard.selected:
                pos, offset = (pos + 1) % len(self._shards), 0
        self._shard, self._offset = pos, offset
        return result

    def state_dict(self) -> dict:
        return dict(version=1, campaign=self._identity, split=self._split, seed=self._seed,
                    shard=self._shard, offset=self._offset)

    def load_state_dict(self, state: dict) -> None:
        if not isinstance(state, dict):
            raise ValueError('invalid JEPA cursor')
        pos, offset = state.get('shard'), state.get('offset')
        if (type(pos) is not int or type(offset) is not int or type(state.get('seed')) is not int
                or state != dict(self.state_dict(), shard=pos, offset=offset)
                or not 0 <= pos < len(self._shards) or not 0 <= offset < self._shards[pos].selected):
            raise ValueError('invalid or incompatible JEPA cursor')
        self._shard, self._offset = pos, offset
