# Natural long-context data audit

Local snapshot: 2026-11-30. Scope: the **initial** 16-document candidate corpus, local long-form source indexes and packed shards, and the newest and transition Model B checkpoints. The audit itself did not download, train, run inference, or modify the inputs. See [the benchmark guide](natural_long_context.md) for the revised corpus and evaluation.

## Findings

- **All nine PG19 test ebooks are also in the local Gutenberg training split.** Their Gutenberg IDs and source URLs agree. Seven have at least one exact 128-token benchmark target in the corresponding packed training document (94 of 144 targets in total). The other two have exact 24-word matches after text normalization in all 16 targets apiece, despite having no identical 128-token target. PG19's `test` label is not a holdout guarantee against this independently split training source.
- **The exposure starts after the Model B step-13,400 mixture fork, not at the 65K transition.** The step-13,400 parent lacks the two book sources in its saved mixture; the step-13,800 child already records training batches from both. Source counters establish use of the sources, not that particular books or offsets were sampled or used as loss targets.
- **The other seven documents are unresolved.** No matching document was established in the checked long-form indexes. That is not evidence of a corpus-wide holdout, particularly for documents mirrored or quoted on the web.

## Document evidence

The nine PG19 rows were verified against the local cached Arrow snapshot of `emozilla/pg19-test` at revision `c5e39bf32e33f9111323aa68d7d9000d22722035`: the manifest row numbers, ebook IDs, and raw UTF-8 text SHA-256s agree. The sibling `../benchmarks/pg19-test/pg19_test.jsonl` also has all nine raw text hashes. All 16 prepared token-array payload hashes and all seven locally cached non-PG19 source-file hashes agree with the manifest. These checks establish the identity of the evaluation inputs, not training membership.

The book indexes below are `provenance.jsonl.gz` under `token_shards_ensemble_32k_mixed/<source>/`. Both `source_manifest.json` files mark their exports complete. The scan read the complete indexes and agreed with their split counts:

| Source | Dataset revision | Train / validation rows |
| --- | --- | ---: |
| `long_project_gutenberg` (`common-pile/project_gutenberg_filtered`) | `3cdf6879c807f4e4e063f2ceb23bc268d8c29ab7` | 54,872 / 582 |
| `long_pre_1929_books` (`common-pile/pre_1929_books_filtered`) | `23f9d96dbb1db3324bbc9fbfe1f8299cc799c4d1` | 123,298 / 1,252 |

| Manifest document | Gutenberg train shard : start token | Exact 128-token targets / 16 | Additional Pre-1929 train evidence |
| --- | ---: | ---: | --- |
| `pg19-28988` — *Jennie Gerhardt* | `10:97960569` | 0; word anchors in 16 | `jenniegerhardtno00dreirich`: same work; word anchors in 14 targets |
| `pg19-4047` — *The Leavenworth Case* | `17:106900873` | 0; word anchors in 16 | `leavenworthcase00greerich`: same work; word anchors in 14 targets |
| `pg19-33756` — *Village Life in America* | `13:48445730` | 13 | `villagelifeiname00richiala`: same work; word anchors in 13 targets |
| `pg19-10356` — *Travels in Morocco*, vol. 2 | `0:26449950` | 13 | No credible hit in title search |
| `pg19-47068` — *The Growth of the English Constitution* | `22:61380522` | 15 | No credible hit in title search |
| `pg19-26493` — *The Life of Gordon*, vol. II | `9:63498778` | 15 | No credible hit in title search |
| `pg19-3754` — *The Wonders of Instinct* | `15:106584868` | 15 | No credible hit in title search |
| `pg19-46915` — *A Treatise on Painting* | `22:48581991` | 10 | Rejected substring hit: `chemistryofpaint00harr` is a different work |
| `pg19-30754` — *The Stones of Venice*, vol. I | `11:96147537` | 13 | `stonesofvenice01rusk_1`, `stonesofvenice01ruskiala`, `stonesofvenice01rusk_0`, `stonesofvenice12rusk`: word anchors in 12, 15, 11, and 15 targets respectively. Other-volume and intro-only title hits were not counted. |

**How the packed-shard check works.** `apps/data/prepare_common_pile_longform.py` writes provenance in the same order as the encoded documents and adds one EOS per document. For the train rows only, sum `tokens_excluding_eos + 1` in index order and map the resulting offset into the ordered `train_shard_*.bin` files. The complete sums equal the byte-derived and source-manifest train token totals (5,239,421,893 for Gutenberg and 10,947,202,406 for Pre-1929). Each selected record's start matched a `.docidx.npy` boundary and its end matched EOS ID `1`. The checkpoint tokenizer has the same canonical JSON hash as the evaluation manifest (`2498c111abcd718d4d53998b16b55ff7770e74be9372ed8ffafea72c5a4e0a62`); the shard source manifests use the raw tokenizer-file hash (`20781a3078c60fd5a7634fba801b0a76943e5f993f0b1eaa61b0a4238922f2ba`), which also matches the saved tokenizer.

For each ebook, search the corresponding Gutenberg token span for the exact 128 IDs at each manifest `target_block_positions` entry, at any offset within that span. For the two Gutenberg zero-exact cases and the selected Pre-1929 candidates, also decode the spans and target blocks, apply NFKC and case folding, split into alphanumeric words, and look for a contiguous 24-word window from the interior of each target (stride 12 words). None of those Pre-1929 candidates matched a complete 128-token target. The word matches establish overlapping passages, not token-identical editions. No complete-text hash matched in the book indexes under the comparisons made (evaluation raw/normalized PG19 and prepared-text hashes); a whole-document hash cannot rule out matching passages. Neither check establishes that the corresponding benchmark prefix was in the training data verbatim.

### Non-PG19 documents

| Manifest document(s) | Local evidence and disposition |
| --- | --- |
| `us-pl117-169`, `us-pl117-58`, `us-j6-report` | No matching public-law or report package ID or obvious title hit in `long_usgpo/provenance.jsonl.gz`. The USGPO export is an intentional subset: 6,018 train and 60 validation records, with `production_complete: false`. Bill versions, excerpts, and copies outside this index are not ruled out. **Unknown.** |
| `nasa-sp-2016-6105`, `gnu-bash-5-3-reference`, `rfc9110`, `rfc9000` | No corresponding title or prepared-text hash hit in the six indexed `long_*` sources (Gutenberg, Pre-1929, DOAB, Pressbooks, UK Hansard, USGPO). No comparable corpus-wide per-document check was done over technical docs, web/PDF, code, or other mixture sources. **Unknown.** |

## Checkpoints and results are different artifacts

The following names are relative to `checkpoints/`. Steps and sequence lengths come from archived `training_state.json` and `config.json`, not filenames. Manifest SHA-256 prefixes below match the corresponding on-disk `token_shards_ensemble_32k_mixed/mixture_manifest*.json` snapshots. Book batch counts are cumulative source counters in the saved state, not document counts.

| Actual checkpoint ZIP | Saved step | Context | Mixture SHA-256 prefix | Gutenberg / Pre-1929 train batches |
| --- | ---: | ---: | --- | ---: |
| `model_b_batch1_8k_norecompute_long_15.5B.zip` | 13,400 | 8,192 | `b578a3fccb98` | absent / absent |
| `model_b_batch1_8k_norecompute_long_17B.zip` | 13,800 | 8,192 | `525566605c40` | 12,757 / 15,487 |
| `model_b_batch1_8k_norecompute_long_20.5B.zip` | 14,800 | 8,192 | `7cc51eefc765` | 42,004 / 50,442 |
| `model_b_batch1_8k_norecompute_long_32B.zip` | 18,150 | 8,192 | `7cc51eefc765` | 138,961 / 166,378 |
| `model_b_parallel_fork_migration_long_18600.zip` | 18,600 | 8,192 | `7cc51eefc765` | 151,371 / 181,382 |
| `model_b_parallel_fork_migration_long.zip` | 23,250 | 8,192 | `7cc51eefc765` | 280,230 / 336,114 |
| `model_b_parallel_fork_migration_long_23500.zip` | 23,500 | 65,536 | `7cc51eefc765` | 281,876 / 338,183 |
| `model_b_parallel_fork_migration_long_23950.zip` | 23,950 | 65,536 | `7cc51eefc765` | 284,942 / 341,971 |

- **Mixture transitions.** At the step-13,400 resume boundary (16,018,582,080 processed tokens), `data_provenance.mixture_history` records `b578a3fccb98` → `525566605c40`. The fork's recorded parent training-state SHA-256 matches the actual step-13,400 archive. The new manifest assigns Gutenberg and Pre-1929 weights of `0.03125` and `0.0375`. The step-13,950 boundary changes the manifest to `7cc51eefc765` for the coding-algorithm expansion; the book sources remain, at `0.028125` and `0.03375`. The boundary is recorded in later states; the step-13,800 and 14,800 weight snapshots bracket it. The older Model B ZIPs inspected at steps 10,200, 11,100, and 12,450 also use the pre-long-form manifest. This rules out these two *named sources* in those saved mixtures, not overlap elsewhere.
- **Later checkpoint transitions.** The parallel-fork state records a resume from the step-18,150 lineage with the same data mixture. Its step-23,250 resume contract changes sequence length from 8,192 to 65,536 and accumulation from 512 to 128; it does not change the mixture hash. Step 23,950 records 2,586,341,528 Gutenberg and 3,106,969,194 Pre-1929 supervised tokens. The selected saved states report zero `sample_trace_microbatches` and a null `sample_trace_sha256`; the source counters do not identify sampled document IDs or offsets.
- **Newest usable Model B weights in scope.** The live `checkpoints/model_b_parallel_fork_migration_long/` and `_23950.zip` agree byte-for-byte on config, tokenizer, mixture manifest, and training state; the live `.previous` state is step 23,900. The archive lists 302 model `.npy` files and 687 optimizer-state files; one model array and one optimizer array were read and matched the live copies. This was not a full weight-integrity comparison. The same-named backup of the *unsuffixed* ZIP on the mounted `Transcend` drive has the step-23,250 training-state hash, not the latest one. `checkpoints/model_b_65k_supervised_token_mix/` has config, tokenizer, and mixture metadata only: the local logs show steps 23,951–23,958, but the directory has neither weights nor training state. It is not evidence of a newer restorable checkpoint.
- **Result ZIPs.** None of the 115 ZIPs inventoried under `benchmarks/results/` contains a `model_params/` tree, `training_state.json`, `mixture_manifest.json`, or a standalone weight file in the checked formats (`.safetensors`, `.gguf`, `.pt`, `.pth`, `.bin`, `.ckpt`, `.npz`). For example, `foundation_capabilities_0097_progressive/step_00023823.zip` and `step_00023657.zip` contain evaluation JSON/CSV/HTML; their `pg19_4096/result.json` records the step and PG19 metrics but has null `checkpoint_id` and `checkpoint_path`. The manual `step_00018600_checkpoint_b6791ffdccf11bf5_suite_94f231c6e37c.zip` names the live checkpoint path and matches the actual 18,600 archive's step and supervised-token count; it still contains results, not parameters. The suite ID is a path/stat fingerprint, not a weights hash. Older `0083_intermediate_20L_1024_fullmix_100k_cuda_graph_14.7k.zip` likewise contains only result metadata and logs. Do not infer a restorable model or a training holdout from any of these results.

## Reporting recommendation

For comparisons spanning the Model B mixture fork, label all nine PG19 documents **known train-corpus overlap** in post-fork analyses. Report them separately from the seven **unknown** documents; do not call the latter clean or held out. A pre-fork score can be described as preceding the two indexed book sources, not as proven uncontaminated. To establish exposure at a specific checkpoint, the missing evidence is a per-sample record of shard/document offsets and supervised-target ranges, or a verified replay of the relevant sampler history. A source-level counter, matching passage, or PG19 result cannot supply that evidence on its own.

The corpus preparation follow-up recorded these findings in [`training_overlap.json`](../benchmarks/datasets/natural_long_context/v1/training_overlap.json), which excludes all nine PG19 documents before target and tier selection. The replacement corpus has 20 documents, each labeled `unknown`. The audit does not establish document-level independence from the web, PDF, or code portions of training.
