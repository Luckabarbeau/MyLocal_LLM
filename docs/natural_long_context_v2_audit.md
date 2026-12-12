# Natural long-context v2: training overlap

## Benchmark decision (local snapshot, 2026-11-30)

The final [audit overlay](../benchmarks/datasets/natural_long_context/v2/training_overlap.json) covers **92 qualifying documents before exclusions**. It confirmed overlap for **OpenStax University Physics volumes 1 and 2**: 7 and 11 target blocks, respectively, contain 24-word normalized passages found inside the corresponding `long_pressbooks` training spans. No full 128-token target matched verbatim. Both volumes were excluded from v2; the third volume did not have a confirmed hit and remains `unknown` (not an independent clean source). The other 89 retained documents are also `unknown`. The final manifest binds the audit and source-pin hashes. Neither the legacy corpus nor any training corpus was changed.

The repeatable scan found **20 `unknown`, 0 confirmed** in the legacy **replacement** manifest. As a positive control, a temporary reconstruction of the nine original PG19 rows found **all nine** by Gutenberg train identity and reproduced the [previous audit](natural_long_context_data_audit.md): **94** exact 128-token targets, with normalized passage anchors in all 16 targets apiece for the two zero-exact books. Those nine are known train-corpus overlaps if reintroduced. This does not prove that training sampled those particular documents or targets. Loader compatibility, candidate isolation, a positive packed-shard passage, and a title-only negative control were also checked.

The first acquisition preview (`natural_v2_code_candidates.json`, 18 rows) found Pandas repo-only matches in `jupyter_explained`, not the pinned `pandas/core/frame.py` file. A separate read-only spot check verified the 18 cached source hashes and searched 288 provisional targets (legacy target layout, not the v2 manifest) in the three small packed train sources below: no exact hits. At the archived CPython checkout `eaab974e8a40` (commit date 2026-10-24), 14 of 16 provisional `Objects/typeobject.c` targets matched exactly and one more matched a normalized anchor, despite the new blob/commit. That is a match to a **checkout**, not a verified packed train row. Neither finding changes benchmark inclusion. It illustrates why a recent revision by itself does not establish holdout.

## Rerun after preparation

From the repository root, with the project's `numpy` and `tokenizers` installed:

```sh
MINI_LLM_BACKEND=numpy .venv/bin/python -m apps.data.benchmark_datasets.prepare_natural_long_context_v2 --pre-audit
MINI_LLM_BACKEND=numpy .venv/bin/python -m research.natural_long_context.audit_natural_long_context_v2 \
  --manifest benchmarks/data/builds/natural_long_context_v2/pre_audit_manifest.json \
  --screen-candidates --index-source opencoder_snippets --index-source opencoder_algorithmic \
  --index-source codenet_accepted --index-source apps_train --index-source taco_train \
  --output benchmarks/data/builds/natural_long_context_v2/training_overlap.json
MINI_LLM_BACKEND=numpy .venv/bin/python -m apps.data.benchmark_datasets.prepare_natural_long_context_v2
```

1. Point `--manifest` at the **combined prepared, unfiltered** manifest. Audit before applying an existing exclusion overlay, or preserve the unfiltered manifest as the audit input so reruns can still see excluded IDs. The script never uses existing contamination labels as evidence.
2. Review `known_overlap` separately, then rerun preparation with the overlay. The loader consumes `documents[id] = {status, evidence}`; `candidate_screen` is advisory and never adds a loader entry or exclusion. Omitting `--output` prints the report without writing files. To test before v2 preparation, substitute `benchmarks/datasets/natural_long_context/v1/manifest.json` and write to `/tmp` or stdout, **not** to the v2 overlay.
3. `--training-root` and `--checkpoints` can point at another copy of the ensemble and checkpoint metadata. Optionally pass `--repo-root /media/lucka/Transcend/local_llm_stuff/pretraining_data/repos` for archived Git remote/HEAD/date hints. The default manifest contract is the legacy-shaped `documents` list (or ID-keyed mapping), `doc_id`/`document_id`, and, for passage checks, `token_path` relative to the manifest, `token_sequence_hash`, `tokenizer_hash`, and `target_block_positions`. Missing tokenizer/array compatibility disables passage comparisons, not metadata screening; corrupt array hashes or out-of-range target positions fail the audit. A missing prepared manifest fails without replacing the overlay.

## Evidence rules and coverage

- **`known_overlap`**: document-level identity in a linked **train** index (namespaced publisher/work ID, pinned repository file, document-shaped URL, or matching content/file hash), or confirmed passage overlap with packed train tokens. Source identity and passage evidence are recorded separately. Exact metadata identity does not assert token-identical editions. **`unknown`** covers no hit, validation-only or unlinked hits, titles, generic URLs, repo/path without an exact pinned file, and dates. The audit does not emit `probable_holdout` or `verified_holdout`: current indexes are not exhaustive and do not establish a common training cutoff.
- **Per-document index scans:** streamed all rows of the six `long_*` indexes and `jupyter_explained`, plus `apps_train`, `taco_train`, `codenet_accepted`, `opencoder_algorithmic`, and `opencoder_snippets`. The overlay logs revisions and compares observed split counts and source-manifest metadata with the mixture. Export completeness is separate from matching local counts.
- **Packed scans:** compared 1,470 eligible fixed target blocks with 28,469,293 train tokens across `technical_docs`, `c_edu`, and `cpp_edu`. Exact matches must lie inside one indexed document and exclude its EOS. Long-form passage checks are targeted to indexed train candidates (at most 12 spans per source/document, at most 2M tokens per span), checking packed totals, start boundaries and EOS. An exact block or 24-word normalized anchors in at least two target positions in the same train span can establish passage overlap. The checks do not test whole prefixes, all segments, or all editions.
- **Unsearched corpus:** no comparable per-document scan over GitHub archive, CodeSearchNet, FineWeb, FineWeb-Edu, FinePDFs, Wikipedia, PeS2o, math, or synthetic sources. Raw source filenames in the mixture and the archived repository inventory are not train row indexes. Mirror/quote/older-revision content can occur anywhere. No document-level sampler trace was available in the inspected checkpoints.

| Indexed source | Revision (prefix) | Train / validation rows |
| --- | --- | ---: |
| `long_project_gutenberg` | `3cdf6879c807` | 54,872 / 582 |
| `long_pre_1929_books` | `23f9d96dbb1d` | 123,298 / 1,252 |
| `long_doab` | `defb24ca72ef` | 18,760 / 187 |
| `long_pressbooks` | `1a1d3b50d77f` | 1,872 / 20 |
| `long_uk_hansard` | `c88adc44309a` | 47,419 / 475 |
| `long_usgpo` (intentional subset; not production-complete) | `b150cc22211d` | 6,018 / 60 |
| `jupyter_explained` | `bb88e1af8514` | 447,261 / 4,338 |
| `apps_train` | `21e74ddf8de1` | 112,393 / 1,300 |
| `taco_train` | `d593ed0a2bec` | 722,980 / 5,813 |

**Holdout policy.** `probable_holdout` requires independent positive provenance evidence (e.g. publication and input-freeze evidence across the relevant mixture history), no confirmed train hit, and a scope statement for the unchecked sources. `verified_holdout` requires coverage adequate to exclude work identity and substantial matching passages in all pertinent snapshots and sources. Neither label was applied here; even the newer publications and pinned repository revisions can reuse older material. This targeted passage audit is not a global near-duplicate scan.

The local mixture filenames record October 24 (pre-math), November 7 (pre-long-form), and November 8 (pre-coding expansion) packaging snapshots, not comprehensive source collection dates. Checkpoint metadata independently records Model B step **13,400** (`b578a3fccb98` → `525566605c40`, adds long-form sources), then **13,950** (`525566605c40` → `7cc51eefc765`, adds coding-algorithm sources). The script inventories these hashes and reads saved states at steps 13,400, 13,800 and 23,950. Earlier mixtures lacking named long-form sources can still contain copies elsewhere; later source counters measure source use, not document or target exposure.
