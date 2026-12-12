#!/usr/bin/env python3
"""Offline train-corpus overlap audit; absence from local indexes is not holdout."""
from __future__ import annotations

import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tempfile
import unicodedata
from urllib.parse import urlsplit
from zipfile import ZipFile

import numpy as np
from tokenizers import Tokenizer

from apps.data.benchmark_datasets.prepare_natural_long_context import ensure_build_directory
from benchmarks.natural_long_context import PUBLISHED_METADATA_ROOT, corpus_payload_root, resolve_manifest_path

ROOT = Path(__file__).resolve().parents[2]
ENSEMBLE = ROOT / 'token_shards_ensemble_32k_mixed'
PACKED = ('technical_docs', 'c_edu', 'cpp_edu')
CHECKPOINTS = ('model_b_batch1_8k_norecompute_long_15.5B.zip',
               'model_b_batch1_8k_norecompute_long_17B.zip',
               'model_b_parallel_fork_migration_long_23950.zip')
WORD = re.compile(r'[^\W_]+', re.UNICODE)
HEX = re.compile(r'[a-f0-9]{64}')
MAX_HITS = 12
MAX_SPANS = 12


def sha(data):
    return hashlib.sha256(data).hexdigest()


def words(text):
    return WORD.findall(unicodedata.normalize('NFKC', text).casefold())


def records(payload):
    if isinstance(payload, dict):
        payload = payload.get('documents', payload.get('candidates'))
    if isinstance(payload, dict):
        return [dict(row, doc_id=key) for key, row in payload.items()]
    if not isinstance(payload, list):
        raise ValueError('expected a documents/candidates list or mapping')
    return payload


def doc_id(row):
    result = row.get('doc_id') or row.get('document_id') or row.get('id')
    if not isinstance(result, str) or not result:
        raise ValueError('document is missing a string doc_id/document_id/id')
    return result


def fields(row):
    yield row
    for key in ('metadata', 'provenance', 'identifiers'):
        if isinstance(row.get(key), dict):
            yield row[key]


def url_keys(value):
    if not isinstance(value, str):
        return
    url = urlsplit(value.strip())
    if url.scheme not in ('http', 'https') or not url.hostname:
        return
    host = url.netloc.lower().removeprefix('www.')
    path = url.path.rstrip('/')
    lower = path.lower()
    for domain, ns, pattern in (
        ('gutenberg.org', 'gutenberg', r'/(?:ebooks|files|cache/epub)/(\d+)(?:[./-]|$)'),
        ('govinfo.gov', 'govinfo', r'/(?:content/pkg|app/details)/([^/]+)'),
        ('rfc-editor.org', 'rfc', r'/(?:rfc|info)/rfc(\d+)(?:[.]|$)'),
        ('ntrs.nasa.gov', 'ntrs', r'/citations/(\d+)(?:/|$)'),
        ('arxiv.org', 'arxiv', r'/(?:abs|pdf|html)/(.+?)(?:v\d+)?(?:\.pdf)?$'),
        ('doi.org', 'doi', r'/(10\.\d{4,}/.+)'),
    ):
        if host == domain and (match := re.search(pattern, lower)):
            yield ns, match[1]
    if host in ('github.com', 'raw.githubusercontent.com', 'codeload.github.com'):
        parts = path.lstrip('/').split('/')
        if len(parts) >= 2:
            repo = '/'.join(parts[:2]).lower().removesuffix('.git')
            yield 'repo', repo
            file_parts = (parts[3:] if host == 'raw.githubusercontent.com' else
                          parts[4:] if host == 'github.com' and parts[2:3] == ['blob'] else [])
            if file_parts:
                yield 'repo_path', repo + ':' + '/'.join(file_parts)
                ref = parts[2 if host == 'raw.githubusercontent.com' else 3].lower()
                if re.fullmatch(r'[a-f0-9]{40}', ref):
                    yield 'pinned_repo_file', repo + '@' + ref + ':' + '/'.join(file_parts)
            # Repo roots, archive URLs, branch URLs and issues are not file identity.
        return
    if path and host not in ('huggingface.co', 'creativecommons.org'):
        yield 'url', host + path + (f'?{url.query}' if url.query else '')


def keys(row, source=None):
    """Identity keys are typed; generic row IDs, titles and repo names are hints."""
    result = set()
    ident = row.get('doc_id') or row.get('document_id') or row.get('id')
    if isinstance(ident, str):
        if match := re.fullmatch(r'(?:pg19|gutenberg|pg)-(\d+)', ident.lower()):
            result.add(('gutenberg', match[1]))
        if match := re.fullmatch(r'rfc-?(\d+)', ident.lower()):
            result.add(('rfc', match[1]))
        if source == 'long_project_gutenberg' and ident.isdecimal():
            result.add(('gutenberg', ident))
        elif source == 'long_usgpo':
            result.add(('govinfo', ident.lower()))
        elif len(ident) >= 8 and not ident.isdecimal():
            result.add(('row_id_hint', ident.casefold()))
        if ident.startswith(('http://', 'https://')):
            result.update(url_keys(ident))
    for group in fields(row):
        for name in ('source_url', 'url', 'original_url', 'canonical_url', 'work_url',
                     'repo_url', 'repository_url', 'book_url', 'hathi_url', 'ia_url'):
            result.update(url_keys(group.get(name)))
        for name, namespace in (('gutenberg_id', 'gutenberg'), ('ebook_id', 'gutenberg'),
                                ('govinfo_package_id', 'govinfo'), ('package_id', 'govinfo'),
                                ('rfc_number', 'rfc'), ('doi', 'doi'), ('arxiv_id', 'arxiv'),
                                ('ntrs_id', 'ntrs'), ('work_id', 'work_id_hint'),
                                ('htid', 'hathi_id'), ('ia_ark_id', 'ia_ark_id')):
            value = group.get(name)
            if isinstance(value, (str, int)) and str(value).strip():
                result.add((namespace, str(value).strip().casefold()))
        for name, kind in (('text_sha256', 'text_hash'), ('text_utf8_sha256', 'text_hash'),
                           ('normalized_text_sha256', 'text_hash'), ('source_utf8_sha256', 'text_hash'),
                           ('source_sha256', 'file_hash'),
                           ('source_file_sha256', 'file_hash'), ('token_sequence_hash', 'token_hash')):
            value = group.get(name)
            if isinstance(value, str) and HEX.fullmatch(value.lower()):
                result.add((kind, value.lower()))
        for name in ('title', 'work_title', 'book_title'):
            value = group.get(name)
            if isinstance(value, str) and (tokens := words(value)):
                result.add(('title_hint', ' '.join(tokens)))
        for name in ('repo', 'repository', 'repo_name', 'source_repo', 'source_repository'):
            repo = group.get(name)
            if isinstance(repo, str) and repo.startswith(('http://', 'https://')):
                result.update(url_keys(repo))
            elif isinstance(repo, str) and re.fullmatch(r'[\w.-]+/[\w.-]+', repo):
                repo = repo.lower().removesuffix('.git')
                result.add(('repo', repo))
                path = (group.get('path') or group.get('source_path') or group.get('repository_path')
                        or group.get('file_path'))
                if isinstance(path, str) and path:
                    result.add(('repo_path', repo + ':' + path.lstrip('/')))
    return result


STRONG = {'gutenberg', 'govinfo', 'rfc', 'ntrs', 'arxiv', 'doi', 'hathi_id', 'ia_ark_id',
          'text_hash', 'file_hash', 'pinned_repo_file'}


def strong(key):
    kind, value = key
    # Generic URLs are discovery hints (landing pages can lead to different files).
    # A document-shaped URL is stronger; shared training dataset URLs are ignored above.
    return kind in STRONG or (kind == 'url' and bool(re.search(
        r'\.(?:pdf|txt|epub|xml|md|rst|c|cpp|py)(?:\?|$)', value, re.I)))


def mixtures(root):
    snapshots = []
    sources = {}
    for path in sorted(root.glob('mixture_manifest*.json*'), key=lambda p: (p.name == 'mixture_manifest.json', p.name)):
        raw = path.read_bytes()
        data = json.loads(raw)
        if not isinstance(data.get('sources'), dict):
            continue
        active = {name: row for name, row in data['sources'].items() if row.get('weight', 0) > 0}
        sources.update(active)
        snapshots.append({'file': path.name, 'sha256': sha(raw), 'complete': data.get('complete'),
                          'sources': sorted(active), 'tokenizer_sha256': data.get('tokenizer_sha256')})
    if not snapshots:
        raise ValueError(f'no mixture manifests found in {root}')
    return snapshots, sources


def checkpoint_inventory(root):
    result = []
    for name in CHECKPOINTS:
        path = root / name
        if not path.is_file():
            result.append({'file': name, 'availability': 'missing'})
            continue
        with ZipFile(path) as archive:
            member, = [n for n in archive.namelist() if n.rsplit('/', 1)[-1] == 'training_state.json']
            raw = archive.read(member)
        state = json.loads(raw)
        provenance = state.get('data_provenance', {})
        result.append({'file': name, 'step': state.get('step'), 'training_state_sha256': sha(raw),
                       'mixture_sha256': provenance.get('local_mixture_manifest_sha256'),
                       'mixture_history': [{
                           'start_step': phase.get('start_step'),
                           'previous_sha256': phase.get('previous', {}).get('local_mixture_manifest_sha256'),
                           'new_sha256': phase.get('new', {}).get('local_mixture_manifest_sha256'),
                       } for phase in provenance.get('mixture_history', [])],
                       'sample_trace_microbatches': provenance.get('sample_trace_microbatches'),
                       'train_source_batch_counts': state.get('train_source_batch_counts', {})})
    return result


def repo_inventory(root):
    result = []
    if root is not None:
        for path in sorted(root.iterdir()):
            if not (path / '.git').exists():
                continue
            def git(*args):
                return subprocess.check_output(['git', '--no-pager', '-C', str(path), *args], text=True).strip()
            remote = git('remote', 'get-url', 'origin')
            revision, date = git('show', '-s', '--format=%H%n%cs', 'HEAD').splitlines()
            result.append({'repo': dict(url_keys(remote)).get('repo'), 'remote': remote,
                           'revision': revision, 'commit_date': date})
    return result


def scan_index(path, name, wanted):
    counts, offsets, found = Counter(), Counter(), defaultdict(list)
    revisions = set()
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path, 'rt', encoding='utf-8') as stream:
        for line in stream:
            row = json.loads(line)
            split = row.get('split', 'unlabeled')
            counts[split] += 1
            metadata = row.get('metadata') or {}
            if isinstance(metadata.get('source_revision'), str):
                revisions.add(metadata['source_revision'])
            start = offsets[split]
            length = row.get('tokens_excluding_eos')
            if isinstance(length, int) and length >= 0:
                offsets[split] += length + 1
            hits = defaultdict(list)
            for key in keys(row, name):
                for document in wanted.get(key, ()):
                    hits[document].append(key)
            for document, matches in hits.items():
                found[document].append({'source': name, 'row_id': row.get('id'), 'split': split,
                                        'keys': sorted(matches), 'offset': start, 'length': length,
                                        'title': metadata.get('title'), 'author': metadata.get('author')})
    return counts, offsets, sorted(revisions), found


class Spans:
    """Map provenance offsets through the packed long-form stream, not raw file order."""
    def __init__(self, directory, total, eos):
        self.files = sorted(directory.glob('train_shard_*.bin'))
        self.ends = [0]
        for path in self.files:
            size = path.stat().st_size
            if size % 2:
                raise ValueError(f'unaligned uint16 shard: {path}')
            self.ends.append(self.ends[-1] + size // 2)
        if not self.files or self.ends[-1] != total:
            raise ValueError(f'packed size does not match provenance offsets: {directory}')
        self.eos = eos

    def get(self, start, length):
        index = bisect_right(self.ends, start) - 1
        position = start - self.ends[index]
        path = self.files[index]
        if position:
            ends = np.load(str(path) + '.docidx.npy', mmap_mode='r', allow_pickle=False)
            i = ends.searchsorted(position)
            if i == len(ends) or ends[i] != position:
                raise ValueError(f'offset is not a document boundary: {path}:{position}')
        stop = start + length + 1
        chunks = []
        for i in range(index, len(self.files)):
            shard = np.memmap(self.files[i], dtype='<u2', mode='r')
            chunks.append(shard[max(0, start - self.ends[i]):stop - self.ends[i]])
            if self.ends[i + 1] >= stop:
                break
        values = np.concatenate(chunks)
        if len(values) != length + 1 or values[-1] != self.eos:
            raise ValueError(f'invalid indexed EOS: {path}:{position}')
        return values[:-1], path.name, position


def block_bytes(tokens):
    return np.asarray(tokens, dtype='<u2').tobytes()


def exact_offsets(data, needle):
    offset = data.find(needle)
    while offset != -1:
        if offset % 2 == 0:
            yield offset // 2
        offset = data.find(needle, offset + 1)


def eval_blocks(row, manifest, parent, canonical_hash):
    stops = row.get('target_block_positions')
    path = row.get('token_path')
    if not isinstance(path, str) or not isinstance(stops, list) or not stops:
        return {}, 'no prepared token path or target positions'
    if (row.get('tokenizer_hash') or manifest.get('tokenizer_hash')) != canonical_hash:
        return {}, 'evaluation tokenizer differs from training tokenizer'
    values = np.load(parent / path, mmap_mode='r', allow_pickle=False)
    digest = row.get('token_sequence_hash')
    width = manifest.get('canonical_block_size', manifest.get('target_block_size', 128))
    if (values.ndim != 1 or values.dtype != np.dtype('<u2') or not digest
            or sha(block_bytes(values)) != digest or not isinstance(width, int) or width < 64):
        raise ValueError(f'{doc_id(row)}: invalid token shape, hash, or block size')
    if any(not isinstance(p, int) or p < 0 or p + width > len(values) for p in stops):
        raise ValueError(f'{doc_id(row)}: invalid target position')
    return {p: block_bytes(values[p:p+width]) for p in stops
            if len(set(values[p:p+width])) >= 8}, None


def check_span(span, blocks, tokenizer):
    data = block_bytes(span)
    exact = [p for p, needle in blocks.items() if next(exact_offsets(data, needle), None) is not None]
    normalized = []
    if len(exact) < len(blocks):
        text = ' ' + ' '.join(words(tokenizer.decode(span.tolist(), skip_special_tokens=False))) + ' '
        for p, needle in blocks.items():
            if p in exact:
                continue
            target = words(tokenizer.decode(np.frombuffer(needle, dtype='<u2').tolist(),
                                            skip_special_tokens=False))[1:-1]
            if any(' ' + ' '.join(target[i:i+24]) + ' ' in text and len(set(target[i:i+24])) >= 10
                   for i in range(0, len(target) - 23, 12)):
                normalized.append(p)
    return sorted(exact), sorted(normalized)


def scan_packed(name, directory, source, blocks):
    # These small sources have one shard (no cross-shard target ambiguity).
    # Require declared counts and sidecars; never record a cross-document hit.
    paths = sorted(directory.rglob('train_shard_*.bin'))
    if len(paths) != 1 or paths[0].stat().st_size != source.get('train_tokens', 0) * 2:
        return {}, {'status': 'unavailable: expected one matching train shard'}
    path = paths[0]
    sidecar = Path(str(path) + '.docidx.npy')
    if not sidecar.is_file():
        return {}, {'status': 'unavailable: no document sidecar'}
    data = path.read_bytes()
    ends = np.load(sidecar, allow_pickle=False)
    if (ends.ndim != 1 or ends.dtype.kind not in 'iu' or len(ends) != source.get('train_documents')
            or not len(ends) or ends[-1] != len(data) // 2 or ends[0] <= 0
            or (ends[1:] <= ends[:-1]).any()):
        raise ValueError(f'invalid document sidecar: {sidecar}')
    found = defaultdict(list)
    for document, targets in blocks.items():
        matches = []
        for pos, needle in targets.items():
            for offset in exact_offsets(data, needle):
                i = ends.searchsorted(offset, side='right')
                if i < len(ends) and offset + len(needle) // 2 <= ends[i] - 1:
                    matches.append({'target_position': pos, 'train_offset': offset, 'train_row': int(i)})
                    break
        if matches:
            found[document].append({'source': name, 'shard': path.name, 'exact_targets': matches})
    return found, {'status': 'scanned', 'train_tokens': len(data) // 2, 'train_documents': len(ends),
                   'targets_searched': sum(map(len, blocks.values())), 'shard_sha256': sha(data)}


def audit(args):
    manifest_path = resolve_manifest_path(args.manifest)
    raw = manifest_path.read_bytes()
    manifest = json.loads(raw)
    payload_root = corpus_payload_root(manifest_path)
    prepared = {}
    for row in records(manifest):
        ident = doc_id(row)
        if ident in prepared:
            raise ValueError(f'duplicate prepared document ID: {ident}')
        prepared[ident] = row
    candidates, fragment_inputs = {}, {}
    if args.screen_candidates:
        for path in sorted(args.candidate_dir.glob('natural_v2_*_candidates.json')):
            payload = path.read_bytes()
            fragment_inputs[path.name] = sha(payload)
            for row in records(json.loads(payload)):
                candidates[(path.name, doc_id(row))] = row
    wanted = defaultdict(set)
    for group in (prepared, candidates):
        for ident, row in group.items():
            for key in keys(row):
                wanted[key].add(ident)

    snapshots, sources = mixtures(args.training_root)
    repos = repo_inventory(args.repo_root)
    tokenizer_raw = (args.training_root / 'tokenizer.json').read_bytes()
    raw_hash = sha(tokenizer_raw)
    canonical = sha(json.dumps(json.loads(tokenizer_raw), sort_keys=True, separators=(',', ':'),
                               ensure_ascii=False).encode('utf-8'))
    tokenizer = Tokenizer.from_str(tokenizer_raw.decode('utf-8'))
    blocks, skipped = {}, {}
    for ident, row in prepared.items():
        try:
            blocks[ident], reason = eval_blocks(row, manifest, payload_root, canonical)
        except OSError as exc:
            reason = str(exc)
        if reason:
            skipped[ident] = reason

    coverage, metadata_hits, segment_hits = {}, defaultdict(list), defaultdict(list)
    unknown_sources = set(args.index_source) - set(sources)
    if unknown_sources:
        raise ValueError(f'not in an active historical mixture: {sorted(unknown_sources)}')
    for name, mixture_row in sorted(sources.items()):
        directory = args.training_root / mixture_row.get('relative_shard_dir', name)
        meta_path = directory / 'source_manifest.json'
        meta = json.loads(meta_path.read_bytes()) if meta_path.is_file() else {}
        index = directory / meta.get('provenance_file', mixture_row.get('provenance_file', 'provenance.jsonl.gz'))
        info = coverage[name] = {'dataset': meta.get('dataset', mixture_row.get('dataset')),
                                 'revision': meta.get('revision', mixture_row.get('revision')),
                                 'production_complete': meta.get('production_complete'),
                                 'finalized_at': meta.get('finalized_at'),
                                 'declared_train_rows': mixture_row.get('train_documents')}
        if name in PACKED and blocks and raw_hash in {s['tokenizer_sha256'] for s in snapshots if name in s['sources']}:
            packed, info['packed'] = scan_packed(name, directory, mixture_row, blocks)
            for ident, hits in packed.items():
                segment_hits[ident].extend(hits)
        if not index.is_file():
            info['index'] = 'missing'
            continue
        if not (name.startswith('long_') or name == 'jupyter_explained' or name in args.index_source):
            info['index'] = 'available, not scanned (use --index-source)'
            continue
        counts, offsets, revisions, matches = scan_index(index, name, wanted)
        counts_match = all(counts[split] == mixture_row.get(f'{split}_documents') for split in ('train', 'val'))
        linked = (counts_match and set(counts) <= {'train', 'val'} and meta.get('name') == name
                  and meta.get('train_tokens') == mixture_row.get('train_tokens')
                  and (not mixture_row.get('revision') or meta.get('revision') == mixture_row['revision']))
        info.update(index='scanned', index_file=index.name, index_rows=dict(counts),
                    mixture_counts_match=counts_match, index_linked_to_mixture=linked,
                    indexed_revisions=revisions)
        indexed_segments = (linked and meta.get('format_version') == 'common_pile_longform_source_v1'
                            and meta.get('token_dtype') == 'uint16' and meta.get('tokenizer_sha256') == raw_hash
                            and offsets['train'] == meta.get('train_tokens'))
        span_view = None
        for ident, hits in matches.items():
            hits.sort(key=lambda h: (h['split'] != 'train', not any(map(strong, h['keys'])), h['offset']))
            for hit in hits[:MAX_HITS]:
                metadata_hits[ident].append({**hit, 'confirmed_train_source': bool(
                    linked and hit['split'] == 'train' and any(map(strong, hit['keys'])))})
            if not indexed_segments or not blocks.get(ident):
                continue
            eligible = [h for h in hits if h['split'] == 'train' and h['length'] and
                        h['length'] <= 2_000_000][:MAX_SPANS]
            for hit in eligible:
                try:
                    if span_view is None:
                        span_view = Spans(directory, offsets['train'], meta['eos_token_id'])
                    span, shard, position = span_view.get(hit['offset'], hit['length'])
                except (OSError, ValueError) as exc:
                    info.setdefault('span_errors', [])
                    if len(info['span_errors']) < MAX_HITS:
                        info['span_errors'].append(str(exc))
                    continue
                exact, normalized = check_span(span, blocks[ident], tokenizer)
                segment_hits[ident].append({'source': name, 'row_id': hit['row_id'], 'shard': shard,
                                            'train_offset': position, 'exact_target_positions': exact,
                                            'normalized_anchor_target_positions': normalized})
    documents, known = {}, []
    for ident, row in sorted(prepared.items()):
        hits, spans = metadata_hits[ident], segment_hits[ident]
        confirmed = (any(h['confirmed_train_source'] for h in hits) or any(
            s.get('exact_targets') or s.get('exact_target_positions') or
            len(s.get('normalized_anchor_target_positions', [])) >= 2 for s in spans))
        if confirmed:
            known.append(ident)
        repo_keys = {value for kind, value in keys(row) if kind == 'repo'}
        documents[ident] = {'status': 'known_overlap' if confirmed else 'unknown', 'evidence': {
            'reason': 'confirmed train source identity or target passage' if confirmed else
                      'no confirmed overlap in checked scope; not evidence of holdout',
            'source_url': row.get('source_url'), 'publication_date': row.get('publication_date') or row.get('publication_year'),
            'token_sequence_hash': row.get('token_sequence_hash'), 'metadata_matches': hits, 'segment_checks': spans,
            'targets_searched_if_matching_span': len(blocks.get(ident, {})), 'target_check_unavailable': skipped.get(ident),
            'repo_snapshot_hints': [r for r in repos if r['repo'] in repo_keys],
        }}
    return {'schema_version': 1, 'state': 'scanned', 'manifest': {'file': args.manifest.name, 'sha256': sha(raw),
            'corpus_hash': manifest.get('corpus_hash'), 'documents': len(prepared)},
            'documents': documents, 'known_overlap': known, 'status_counts': dict(Counter(
                row['status'] for row in documents.values())),
            'coverage': {'sources': coverage, 'mixtures': snapshots, 'tokenizer_sha256': raw_hash,
                         'checkpoints': checkpoint_inventory(args.checkpoints), 'repo_snapshots': repos},
            'candidate_screen': {'authoritative': False, 'inputs': fragment_inputs, 'rows': [
                {'fragment': fragment, 'doc_id': ident, 'metadata_matches': metadata_hits[(fragment, ident)]}
                for fragment, ident in sorted(candidates)]}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, default=PUBLISHED_METADATA_ROOT / 'v2/manifest.json')
    parser.add_argument('--training-root', type=Path, default=ENSEMBLE)
    parser.add_argument('--checkpoints', type=Path, default=ROOT / 'checkpoints')
    parser.add_argument('--repo-root', type=Path, help='optional directory of historical repo checkouts; hints only')
    parser.add_argument('--index-source', action='append', default=[], help='also scan this provenance index; repeatable')
    parser.add_argument('--screen-candidates', action='store_true', help='non-binding metadata scan of acquisition fragments')
    parser.add_argument('--candidate-dir', type=Path, default=ROOT / 'benchmarks/datasets/natural_long_context')
    parser.add_argument('--output', type=Path, help='write overlay atomically; omit for stdout')
    args = parser.parse_args()
    try:
        if args.output:
            if resolve_manifest_path(args.manifest) == args.output.resolve():
                raise ValueError('audit output must not replace the prepared manifest')
            ensure_build_directory(args.output.resolve().parent)
        report = audit(args)
    except (OSError, ValueError) as exc:
        parser.exit(1, f'audit: {exc}\n')
    text = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + '\n'
    if args.output:
        partial = None
        try:
            with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=args.output.parent, delete=False) as stream:
                partial = Path(stream.name)
                stream.write(text)
            partial.replace(args.output)
        finally:
            if partial is not None:
                partial.unlink(missing_ok=True)
        print(f'{args.output}: {report["status_counts"]}; known overlap: {report["known_overlap"]}')
    else:
        print(text, end='')


if __name__ == '__main__':
    main()
