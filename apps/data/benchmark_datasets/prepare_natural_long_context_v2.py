"""Build the versioned expanded natural corpus from pinned candidate fragments.

Run offline from the repo root; pass --download to retrieve missing assets.
Run --pre-audit first, audit its manifest, then run without --pre-audit to
publish the final manifest. The v1 manifest, arrays and suite are read-only.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import json
import os
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import tokenizers

import numpy as np

from benchmarks.natural_long_context import (
    PUBLISHED_METADATA_ROOT, _array, corpus_payload_root, digest, get_manifest, resolve_manifest_path,
)
from apps.data.benchmark_datasets.prepare_natural_long_context import (
    BLOCK_SIZE, DEFAULT_TOKENIZER, MAX_CONTEXT, MIN_TOKENS, ROOT, FastBPETokenizer,
    byte_level_pieces, ensure_build_directory, exact_byte_lengths, file_hash, load_candidate, load_overlap_report,
    sha256, target_positions, write_array, write_manifest,
)

V1_HASH = '248d301bf18e05640ddaa9a1974bff012b556ad641f4ce5d6158fb3d579860f7'
OUTPUT = ROOT / 'benchmarks/data/builds/natural_long_context_v2'
DOMAINS = ('LongCode', 'LongScience', 'LongFantasy', 'LongNovel', 'LongJournal',
           'LongTechnical', 'LongEducation', 'LongHistory', 'LongGovernment')
STANDARD_LIMIT = 54
FIELDS = ('work_id', 'independence_group', 'author_or_organization', 'repository_url',
          'source_catalog_url', 'publication_date', 'doi', 'publication_id',
          'project_gutenberg_ids', 'internet_archive_id', 'internet_archive_scan_ids',
          'edition_note', 'edition_publication_year', 'translator', 'language')


def inherit_array(source, output, row, path_key, hash_key):
    if path_key not in row:
        return
    name = row[path_key]
    _array(source.resolve(), name, row[hash_key], row['token_count'])
    origin, target = source / name, output / name
    if target.exists():
        _array(output.resolve(), name, row[hash_key], row['token_count'])
    else:
        try:
            os.link(origin, target)
        except OSError:
            shutil.copyfile(origin, target)


def memberships(documents):
    buckets = defaultdict(list)
    for row in documents:
        buckets[row['domain']].append(row)
    chosen, groups = [], set()
    # Prefer new independent clusters within each round, without using model output.
    for repeat in (False, True):
        while len(chosen) < STANDARD_LIMIT:
            size = len(chosen)
            for domain in DOMAINS:
                for index, row in enumerate(buckets[domain]):
                    group = row['independence_group']
                    if repeat or group not in groups:
                        buckets[domain].pop(index)
                        chosen.append(row['document_id'])
                        groups.add(group)
                        break
                if len(chosen) == STANDARD_LIMIT:
                    break
            if len(chosen) == size:
                break
    standard = set(chosen)
    for row in documents:
        row['benchmark_tiers'] = ['standard_v2', 'full_v2'] if row['document_id'] in standard else ['full_v2']
    return chosen


def write_inventory(output, documents, rejected):
    with (output / 'inventory.csv').open('w', encoding='utf-8', newline='') as stream:
        fields = ('document_id', 'domain', 'subcategory', 'title', 'author_or_organization', 'work_id',
                  'independence_group', 'repository_url', 'source_url', 'license', 'token_count',
                  'contamination_status', 'benchmark_tiers')
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction='ignore', lineterminator='\n')
        writer.writeheader()
        writer.writerows(dict(row, benchmark_tiers=';'.join(row['benchmark_tiers'])) for row in documents)
    with (output / 'domain_statistics.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerow(('domain', 'documents', 'independent_groups', 'independent_works', 'repositories',
                         'tokens', 'min_tokens', 'median_tokens', 'max_tokens', 'verified_holdout',
                         'probable_holdout', 'unknown', 'known_overlap_excluded', 'standard_v2_documents'))
        for domain in DOMAINS:
            rows = [row for row in documents if row['domain'] == domain]
            sizes = [row['token_count'] for row in rows]
            states = Counter(row['contamination_status'] for row in rows)
            writer.writerow((domain, len(rows), len({row['independence_group'] for row in rows}),
                             len({row['work_id'] for row in rows}),
                             len({row.get('repository_url') for row in rows if row.get('repository_url')}),
                             sum(sizes), min(sizes, default=None), statistics.median(sizes) if sizes else None,
                             max(sizes, default=None), *(states[key] for key in
                             ('verified_holdout', 'probable_holdout', 'unknown')),
                             sum(row['domain'] == domain and row['reason'] == 'known_overlap' for row in rejected),
                             sum('standard_v2' in row['benchmark_tiers'] for row in rows)))


def prepare(args):
    output, legacy_path = args.output.resolve(), resolve_manifest_path(args.legacy)
    legacy_root = corpus_payload_root(legacy_path)
    if output in (legacy_path.parent, legacy_root):
        raise ValueError('V2 output must not replace the immutable v1 corpus')
    ensure_build_directory(output)
    legacy = get_manifest(legacy_path)
    if legacy['corpus_hash'] != V1_HASH:
        raise ValueError('Expected the pinned v1 corpus and target positions')
    tokenizer = FastBPETokenizer.load(str(args.tokenizer))
    config = json.loads(tokenizer._tokenizer.to_str())
    if digest(config) != legacy['tokenizer_hash'] or len(tokenizer) != 32768:
        raise ValueError('Expected the pinned 32,768-token Model B tokenizer')
    pieces = byte_level_pieces(tokenizer, config)
    candidates, fragments, seen_names = {}, {}, {}
    for path in sorted(args.candidate_dir.glob('natural_v2_*_candidates.json')):
        fragments[path.name] = file_hash(path)
        for spec in json.loads(path.read_text(encoding='utf-8'))['documents']:
            ident, fname = spec['doc_id'], spec['filename']
            if (not re.fullmatch(r'[a-z0-9][a-z0-9-]*', ident) or ident in candidates
                    or Path(fname).name != fname or fname in ('', '.', '..')
                    or (fname in seen_names and spec['source_sha256'] != seen_names[fname])):
                raise ValueError(f'Invalid or duplicate candidate identity/cache path: {ident}')
            if spec['domain'] not in DOMAINS or not all(spec.get(f) for f in
                    ('license', 'license_url', 'source_url', 'work_id', 'independence_group')):
                raise ValueError(f'Incomplete provenance: {ident}')
            candidates[ident] = spec
            seen_names[fname] = spec['source_sha256']
    if not fragments:
        raise ValueError('No v2 candidate fragments found')
    audit_path = output / 'training_overlap.json'
    if output == OUTPUT and not audit_path.exists():
        audit_path = PUBLISHED_METADATA_ROOT / 'v2/training_overlap.json'
    audit = {} if args.pre_audit else load_overlap_report(audit_path)
    for name in ('sources', 'arrays'):
        (output / name).mkdir(parents=True, exist_ok=True)
    legacy_rows = {row['document_id']: row for row in legacy['documents']}
    documents, rejected, hashes, works = [], [], set(), set()
    for ident in (*legacy_rows, *sorted(candidates.keys() - legacy_rows.keys())):
        original, spec = legacy_rows.get(ident), candidates.get(ident, {})
        domain = (original or spec)['domain']
        finding = audit.get(ident, {})
        status = finding.get('status', 'unknown')
        if status == 'known_overlap':
            rejected.append(dict(document_id=ident, domain=domain, reason=status,
                                 evidence=finding['evidence']))
            continue
        if original:
            row = dict(original)
            group = 'sqlite-sqlite' if domain == 'LongCode' else ident
            if domain == 'LongCode':
                row['repository_url'] = 'https://github.com/sqlite/sqlite'
            for path_key, hash_key in [('token_path', 'token_sequence_hash'), ('byte_path', 'byte_sequence_hash')]:
                inherit_array(legacy_root, output, original, path_key, hash_key)
        else:
            metadata, text = load_candidate(spec, None, {}, output / 'sources', args.download)
            if '\ufffd' in text or '\x00' in text or not text.strip():
                rejected.append(dict(document_id=ident, domain=domain, reason='corrupt or empty text'))
                continue
            ids = tokenizer.encode(text)
            if len(ids) < MIN_TOKENS:
                rejected.append(dict(document_id=ident, domain=domain, reason='too short', token_count=len(ids)))
                print(f'Skip {ident}: {len(ids):,} tokens', flush=True)
                continue
            utf8 = text.encode('utf-8')
            if spec.get('text_utf8_sha256', sha256(utf8)) != sha256(utf8):
                raise ValueError(f'{ident}: processed text does not match the pinned extraction')
            values = np.asarray(ids, dtype='<u2')
            seq_hash = sha256(values.tobytes())
            if seq_hash in hashes or spec['work_id'] in works:
                rejected.append(dict(document_id=ident, domain=domain, reason='duplicate sequence/work'))
                continue
            token_path, _ = write_array(output, ident, 'tokens', values)
            row = dict(metadata, document_id=ident, doc_id=ident, domain=domain,
                       subcategory=spec['subcategory'], token_count=len(ids),
                       tokenizer_hash=legacy['tokenizer_hash'], text_utf8_sha256=sha256(utf8),
                       text_utf8_bytes=len(utf8), token_path=token_path, token_sequence_hash=seq_hash,
                       target_block_positions=target_positions(len(ids)))
            byte_lengths = exact_byte_lengths(ids, pieces, utf8)
            if byte_lengths is not None:
                row['byte_path'], row['byte_sequence_hash'] = write_array(output, ident, 'bytes', byte_lengths)
            group = ident
        if not args.pre_audit and (not finding or finding['evidence'].get('token_sequence_hash') != row['token_sequence_hash']):
            raise ValueError(f'{ident}: audit is missing or bound to a different token sequence; rerun pre-audit and audit')
        row.update({name: spec[name] for name in FIELDS if spec.get(name) is not None})
        row.setdefault('publication_date', str(row['publication_year']))
        row.setdefault('work_id', ident)
        row.setdefault('independence_group', group)
        row['contamination_status'] = 'unknown' if status == 'no_known_overlap' else status
        row['contamination_evidence'] = finding.get('evidence')
        row['training_overlap_status'] = row['contamination_status']
        hashes.add(row['token_sequence_hash'])
        works.add(row['work_id'])
        documents.append(row)
        print(f'{ident}: {row["token_count"]:,} tokens ({row["contamination_status"]})', flush=True)
    standard = memberships(documents)
    version = subprocess.run(['pdftotext', '-v'], capture_output=True, check=True, text=True, timeout=10)
    result = dict(schema_version=1, corpus_version='v2', tokenizer_hash=legacy['tokenizer_hash'],
                  max_context=MAX_CONTEXT, canonical_block_size=BLOCK_SIZE, documents=documents,
                  preparation=dict(legacy_corpus_hash=V1_HASH, candidate_fragments=fragments,
                                   audit_sha256=None if args.pre_audit else file_hash(audit_path),
                                   state='pre_audit' if args.pre_audit else 'audited',
                                   target_selection='v1: immutable inherited positions; v2: same deterministic distributed selector',
                                   tier_selection='round robin by domain, independent groups first',
                                   standard_document_ids=standard, rejected_candidates=rejected,
                                   tokenizers_version=tokenizers.__version__,
                                   pdftotext_version=version.stderr.splitlines()[0]))
    result['corpus_hash'] = digest(result)
    name = 'pre_audit_manifest.json' if args.pre_audit else 'manifest.json'
    write_manifest(output / name, result)
    if not args.pre_audit:
        write_inventory(output, documents, rejected)
        fields = ('document_id', 'title', 'source_url', 'provenance', 'work_id', 'text_utf8_sha256', 'token_sequence_hash')
        write_manifest(output / 'validation_exclusions.json', dict(schema_version=1, corpus_hash=result['corpus_hash'],
                       documents=[{key: row[key] for key in fields} for row in documents]))
    print(f'{name}: {len(documents)} documents, {len(standard)} standard, hash {result["corpus_hash"]}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--legacy', type=Path, default=PUBLISHED_METADATA_ROOT / 'v1/manifest.json')
    parser.add_argument('--candidate-dir', type=Path, default=ROOT / 'benchmarks/datasets/natural_long_context')
    parser.add_argument('--tokenizer', type=Path, default=DEFAULT_TOKENIZER)
    parser.add_argument('--download', action='store_true')
    parser.add_argument('--pre-audit', action='store_true')
    prepare(parser.parse_args())


if __name__ == '__main__':
    main()
