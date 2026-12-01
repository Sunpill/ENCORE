# ENCORE retrieval quality on six BEIR corpora, three builds

Written for the artifact release; it is not part of any measured pipeline. Every statement below points at a file of
this repository, or says that it rests on a record of the run that is not included.

## What this is

How well ENCORE ranks on the six BEIR corpora NQ, HotpotQA, MS MARCO, FEVER, Climate-FEVER and DBpedia-Entity,
400 queries per corpus, with three independent builds per corpus. Quality is measured on the plaintext pipeline:
no PIR is run, because a search returns what the plaintext pipeline returns unless a batch placement fails
(Section 5.4 of the paper). A build fixes three random choices: the k-means centroids, the order of the
capacity-constrained assignment, and the random rotation of SAQ. Per build the run scores, at the selected number of
clusters p and R = 32 candidates: FP32, SAQ1 and SAQ2 first stages followed by the 17M cross-encoder; the SAQ2
candidates in first-stage (estimator) order without the cross-encoder; the exhaustive FP32 bi-encoder top-10 over the
whole corpus; and, as a control, nearest-centroid assignment without capacity. An extended scope adds a sweep over p
(FP32, SAQ1, SAQ2 at R = 32) and over R (32 to 256). Before measuring the second and third builds, the run rebuilt
the first one from its inputs and checked it against the published build file by file (section "Checks").

## Paper items

| Item | File in this folder | Key |
|---|---|---|
| Table 2, six BEIR rows (`table_quality.tex`) | `results/cells/<corpus>/<corpus>__{pub_s1,leg_s2,leg_s3}__core.json` | `results[]` row with `policy` `strict_cap1.5`, `p` = `selected_p`, `R` 32: `selector`/`scorer` = `exhaustive`/`bi_encoder`, `saq_b2`/`estimator_only`, `exact_fp32`/`ce17m`, `saq_b1`/`ce17m`, `saq_b2`/`ce17m`; mean of `per_query[*].ndcg_at10`. N: `assignment.strict_cap1.5.N` |
| Table S1 (`table_sweeps_all.tex`) | `results/cells/<corpus>/<corpus>__{pub_s1,leg_s2,leg_s3}__extended.json.gz` | `results[]` row `strict_cap1.5`, `exact_fp32`, `p`, `R` 32, `ce17m`: mean of `per_query[*].{mrr_at10,ndcg_at10,ann_top10_agreement}`; per-build means also in `results/TABLES_extended.json`, `corpora.<corpus>.p_sweep["exact_fp32__p<p>__R32"].<metric>.per_seed` |
| Table S2, rows 1 and 2 bits (`table_bits_full.tex`) | `results/cells/...__core.json` | selectors `saq_b1`, `saq_b2`, scorer `ce17m`: `mrr_at10`, `ndcg_at10`, `ann_top10_agreement` |
| Table S3 (`table_r_full.tex`) | `results/cells/...__extended.json.gz` | row `strict_cap1.5`, `saq_b2`, `p`, `R`, `ce17m`: mean of `per_query[*].{mrr_at10,ndcg_at10}`; per-build means also in `TABLES_extended.json`, `r_sweep["saq_b2__p<p>__R<R>"]` |
| Table S4 (`table_r_budget.tex`) | `results/cells/...__extended.json.gz` | same, `p` = 128 |
| Table S6 (`table_mrr_ablation.tex`) | `results/cells/...__core.json` | `mrr_at10` of `exact_fp32`, `saq_b1`, `saq_b2` (`ce17m`); `ndcg_at10` of `saq_b2` with `ce17m` and with `estimator_only` |
| Table S7, columns 1 and 2 (`table_precision_intervals.tex`) | `results/cells/...__core.json` | `ndcg_at10` of `exact_fp32`, `saq_b1`, `saq_b2` (`ce17m`) |
| Table S8, DBpedia row (`table_fullsplit.tex`) | `results/cells/dbpedia/...__core.json` | as Table 2 (its evaluation split is the 400 queries) |
| Figure 4 (`paper/figures/quality_tradeoffs.pdf`) | `figure/build_figure.py`, `figure/evidence.json` (as run) | see "Figure 4 and its data file" |
| Section 5.3, 6.1, Supplement C.4: padding to the largest cluster, documents moved, fallback, nDCG with and without capacity | `results/cells/...__core.json` | `assignment.raw.max_over_mean`, `assignment.strict_cap1.5.{spill_fraction,fallback_count,cap}`; rows with `policy` `raw` |
| Section 6.2: selected p and the 0.5-point rule | `results/cells/<corpus>/<corpus>__pub_s1__extended.json.gz` (first build) | as Table S1, `ndcg_at10` |
| Other numbers of the abstract, Sections 1, 6.2, 8 and Supplement C.2 | as listed per number in `tools/claims/quality.py` | |

Table modules: `tools/tables/table_{quality,sweeps_all,bits_full,r_full,r_budget,mrr_ablation,precision_intervals,fullsplit}.py`;
text numbers: `tools/claims/quality.py`; figure: `tools/figures/fig4_quality_tradeoffs.py`. Check with
`python tools/check_paper_numbers.py --only table_quality table_sweeps_all table_bits_full table_r_full table_r_budget table_mrr_ablation table_precision_intervals quality`.

A number of the paper is the mean over the three builds of the mean over the 400 queries, times 100. Where the
paper prints a difference of two such numbers it is the difference of the two printed (two-decimal) values; the
modules say where this differs from the unrounded difference. 18 cells of Tables S1, S2 and S9 have an exact value
that ends in 5 at the third decimal (ANN and candidate recall move in steps of 0.025 points); the paper prints them as
the float arithmetic of the runs rounded them, and the checker accepts either rounding of an exact tie.

## Variants

Common to every row:

- Bi-encoder: `lightonai/DenseOn`, snapshot `cb9947ebccb33862d24e3c7ca2edb25e51acd887`, FP32 without autocast or
  TF32, 768 dimensions (no PCA reduction), CLS pooling, normalized, prompts `query: ` and `document: `,
  `max_seq_length` 512 (`results/inputs/encoder_full_run/<corpus>/COMPLETE.json`).
- Cross-encoder: `cross-encoder/ettin-reranker-17m-v1`, revision `9e4aa35321a6dd1a43ca313f500c4b4f7cfb5cc6`,
  16,797,440 parameters, FP32, `max_length` 7999, input = query text and the first 2,048 bytes of the document text cut
  at a character boundary, batch 64; final order by descending score, then document id (`src/three_seeds/score_seed.py`).
- L = 4,096 clusters. Capacity c = ceil(1.5 N / L): 982, 1,917, 3,238, 1,984, 1,984, 1,698 for NQ, HotpotQA,
  MS MARCO, FEVER, Climate-FEVER, DBpedia. Each document goes to the first cluster with room among its 64 nearest
  centroids (cosine), documents taken in the order `RandomState(perm_seed).permutation(N)`; if all 64 are full, to
  the most similar centroid with room (`fallback_count`). Control `raw`: nearest centroid, no capacity
  (`src/three_seeds/prepare_seed.py`).
- Rotation: PCA basis of all 768 dimensions from the population covariance of the normalized FP32 embeddings, shared
  by the three builds (`src/quality_source/prepare_fp32.py`).
- SAQ: `https://github.com/howarlii/SAQ` commit `2163ebcedd0ad9c9f4de326e6ca7a860f9eafe52` with the one-line
  correction `src/published_build/saq_onebit_fix/patch.diff`, through the adapter
  `src/published_build/protocol_aligned/saq_aligned.cpp` (seeded copy `src/three_seeds/bin/saq_aligned_seed.cpp`);
  nominal 1 and 2 bits per dimension; entry sizes and segment plans in `results/work/builds/<corpus>/<tag>/codecs/*.codec.json`.
- First-stage scan: `src/quality_source/search.cpp`, binary sha256
  `ff4316475194d4f56687840d88d8191631230a99a0c978b13157a9fba6616f9b` (`results/inputs/quality_source_build/BUILD.json`).
- p grid {1, 4, 16, 32, 64, 100, 128, 256, 512}. Selected p: 128 for NQ, HotpotQA, FEVER and DBpedia, 64 for
  MS MARCO and Climate-FEVER. R = 32 in the core scope; R in {32, 64, 128, 256} in the extended scope (SAQ1 and SAQ2
  at the selected p, SAQ2 also at the other of p = 64 and 128).
- No PIR backend, no batching, no baseline. Queries: 400 per corpus, `data/queries/beir_<corpus>_selected400.json`
  (sorted labeled query identifiers, positions floor(j Nq / 400); MS MARCO development judgments; DBpedia all 400).

Builds (`s` = system seed; `tag` = name of the build in the files):

| s | tag | k-means sample `RandomState` | `faiss.Kmeans` seed | assignment order `RandomState` | SAQ `std::srand` (`COURIER_SAQ_SEED`) | rotation check sample `RandomState` |
|---|---|---|---|---|---|---|
| 1 | `pub_s1` | 0 | 1 | 0 | 20260915 | 20260915 |
| 2 | `leg_s2` | 1 | 2 | 1 | 20260916 | 20260916 |
| 3 | `leg_s3` | 2 | 3 | 2 | 20260917 | 20260917 |

`pub_s1` uses the centroids of the published build (`src/published_build/build_routes.py`, 2026-09-15); `leg_s1`,
the same seeds with the k-means retrained by `src/three_seeds/kmeans_seed.py`, gives bit-identical centroids and is a
control only. k-means: 400,000 sampled embeddings of the legacy FP16 DenseOn encoding, normalized,
`faiss.Kmeans(768, 4096, niter=20, max_points_per_centroid=10000)`, 4 threads, faiss 1.14.3, numpy 2.4.6
(`results/work/kmeans/<corpus>__legacy__seed<s>/KMEANS.json`). Where each seed is set in the code:
`src/three_seeds/kmeans_seed.py` (`sample_seed, kmeans_seed = 0 + s - 1, 1 + s - 1`),
`src/three_seeds/make_prepare_plans.py` and `make_leg_plans.py` (`perm_seed=s - 1`, `check_seed=20260915 + s - 1`, read
by `prepare_seed.py`), `src/three_seeds/codec_search.py` (`COURIER_SAQ_SEED = 20260915 + s - 1`, read by
`bin/saq_aligned_seed.cpp`); for the published build `src/published_build/build_routes.py` (`RandomState(0)`,
`seed=1`), `src/quality_source/prepare_fp32.py` (`RandomState(0).permutation`, `RandomState(20260915)` check sample),
`src/published_build/protocol_aligned/saq_aligned.cpp` (`std::srand(20260915)`). Not varied: the encoder's
`torch.manual_seed(20260916)` (`src/encoder/encode_fp32.py`; inference only) and the fixed generator (1234) inside
faiss that splits empty clusters.

## Inputs

- Corpora, queries and relevance judgments of the six BEIR datasets, prepared by the `bench` package of the runs
  (`src/encbench/bench/data.py`, `ensure_dataset`) under `/encore/base/encbench/data/<corpus>/`: it downloads
  `https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/<name>.zip` (`BEIR_URL` in `bench/registry.py`)
  with `beir.util.download_and_unzip` and writes `docs_ordered.jsonl` (one row `{i, id, t}` per document, `t` = title,
  a space and the text, rows in the order of the document ids sorted as strings), `queries.jsonl`, `qrels_<split>.tsv`
  (the archive's files) and `_stats.json` (`docs/DATA.md` has the details). The six `_stats.json` of our runs are in
  `results/inputs/beir_prepared/<corpus>/`: `corpus_sha256` is the sha256 of the archive's `corpus.jsonl`, with
  `n_docs`, `n_queries` (3,452, 7,405, 6,980, 6,666, 1,535 and 400 judged queries) and `n_qrels`. The sha256 of
  `docs_ordered.jsonl`, the file every encoder read, is `source_corpus_sha256` in
  `results/inputs/encoder_full_run/<corpus>/COMPLETE.json`; both hashes are also in `configs/corpora.json`.
- FP32 document and query embeddings: encoder run of 2026-09-16 (`src/encoder/`), not included.
- The published build of 2026-09-15: centroids (`quantizer_raw.npz`, not included; sha256 `published_centroids_sha256`
  in `results/work/kmeans/<corpus>__legacy__seed1/KMEANS.json`), trained on the legacy FP16 DenseOn chunks. Those
  chunks were deleted on the server before this run and were regenerated by it bit for bit; their per-chunk sha256 are
  in `results/inputs/published_build/<corpus>/input_manifest.json`.
- The frozen pipeline of the 2026-09-16 campaign, `src/quality_source/` (the as-run hashes of its files are in
  `source_manifest.json`; three of the released files differ from them, see "Running the pipeline from this tree"), and
  its prepared files (PCA basis, rotated vectors, query embeddings, query and judgment files), which `prepare_seed.py`
  links instead of recomputing.
- Cross-encoder scores of earlier runs: a score is looked up by sha256 of (model identity, query text, document
  text) in the score caches of earlier runs and computed when missing (`caches`, `pair_counts` in each cell file).
- Other folders: `../bit_sweep_full_split/results/bits` (bit points of Figure 4), `../miracl/results` (MIRACL row of
  Table 2, read by `tools/tables/table_quality.py`), `../storage_accounting/results/r32_extract.json` (the selection
  as recorded on 2026-09-22).

## How it ran

Machine of Section 6.1 (two Xeon Gold 6448H, 512 GiB, Ubuntu 24.04). Jobs were pinned with `taskset` to four cores;
GPU jobs (preparation, scoring, legacy encoding) ran on one NVIDIA L40S each, chosen by UUID (`gpu_uuid` in the cell
files). Python environments: preparation with torch 2.11.0+cu126 (`prepared.done.json`), scoring with torch
2.13.0+cu130 and sentence-transformers 5.7.0 (`scorer` in the cell files). C++: g++ 13.3.0,
`-std=c++20 -O3 -march=native -ffp-contract=off -fopenmp`, with Eigen3, fmt, glog, gflags, libunwind
(`results/work/saq_seed_build/BUILD.json`).

1. 2026-09-15, published build: `src/published_build/build_routes.py` (k-means on the legacy FP16 chunks written by
   `sketch_ce_any.py`); `build_saq_onebit_fix.py` (header overlay with the correction, gate `saq_onebit_gate.cpp`,
   outcome `results/inputs/published_build/saq_onebit_fix/validation.json`); `protocol_aligned/build_aligned.py`
   (compiles the adapter; record `results/inputs/published_build/protocol_aligned/build.json`).
2. 2026-09-16: `src/encoder/run_encoders.py` ran `encode_fp32.py` per corpus; the campaign driver
   (`../storage_accounting/src/run_quality_campaign.py`) ran `src/quality_source/run_study.py` per corpus.
3. 2026-09-30, run directory `/encore/runs/quality_seeds_0930`. The commands, in the order that a record of the run
   lists them (the record is not included); paths are relative to the run directory, whose `src/` held the files that
   are in `src/three_seeds/` here:
   ```
   python src/probe_fp16.py nq hotpotqa; python src/probe_legacy_encode.py nq 256 107 0
   python -u src/legacy_encode.py nq work/legacy_fp16/nq                      # NQ legacy input, chunk sha256 checked
   python src/make_kmeans_queue.py legacy_nq work/queues/kmeans_legacy_nq.json
   python src/run_queue.py work/queues/kmeans_legacy_nq.json logs/kmeans       # also a "sub" queue (control input)
   python3 src/build_saq_seed.py bin                                           # seeded copy of the SAQ adapter
   python src/make_prepare_plans.py work/plans
   bash src/chain.sh <corpus> pub core pub_s1        # prepare_seed.py -> codec_search.py -> score_seed.py -> gate_s1.py
   bash src/chain_v2.sh nq leg core leg_s1 leg_s2 leg_s3
   bash src/extended_one.sh <corpus> <markers> pub_s1 ...                      # extended scope
   python src/aggregate.py work/mappings/primary.json results; python src/aggregate_extended.py ...
   ```
   The `finished` times in the records of this folder for that day run from 09:40 KST (the first preparation,
   `results/work/builds/nq/pub_s1/prepared/prepared.done.json`) to 11:39 KST (the NQ extended cell files).
4. 2026-10-01 (second part, same directory): batch-size probes (`src/three_seeds/probe_batch.py`,
   `results/work/a2_probe/`), the legacy chunks of the other five corpora regenerated on five GPUs
   (`src/three_seeds/legacy_encode_shard.py`, configuration `results/work/a2/encode_config.json`), then (paths
   relative to the run directory, as above)
   ```
   bash src/a2_pipeline.sh   # per corpus: legacy_finalize.py -> kmeans_seed.py <corpus> s legacy (s = 1, 2, 3)
                             #   -> centroid gate -> make_leg_plans.py -> chain_v2.sh <corpus> leg core leg_s1 leg_s2 leg_s3
                             #   -> score_seed.py <corpus> extended results/cells leg_s1 leg_s2 leg_s3 -> delete chunks
   bash src/a2_finish.sh     # aggregate.py / aggregate_extended.py with work/mappings/primary*.json, pub_vs_leg.py,
                             #   diff_mappings.py, record_tables.py, finalize.py
   ```
   `logs/a2/pipeline.log`: 15:35 to 18:31 KST. The primary mapping (`results/work/mappings/primary.json`) takes seed 1
   from `pub_s1` and seeds 2 and 3 from `leg_s2`, `leg_s3` for every corpus.

## Outputs

- `results/cells/<corpus>/<corpus>__<tag>__core.json` (written by `score_seed.py`, one file per build): header
  `selected_p`, `qids`, `system_seed`, `perm_seed`, `saq_srand_seed`, `centroids_sha256`; `assignment` with, per
  policy, `N`, `L`, `cap`, `max`, `min`, `mean`, `cells_at_cap`, `spill_fraction` (share of documents not in their
  nearest cluster), `fallback_count`, `max_over_mean`; `results[]` with `config`, `policy`, `selector`, `p`, `R`,
  `scorer` (`ce17m`, `estimator_only`, `fp32_order_only`, `bi_encoder`), `candidate_file_sha256`, `means` and
  `per_query` (query id -> metrics); `scorer` (model identity, versions, GPU), `caches`, `pair_counts`,
  `script_sha256`. Per-query metrics: `ndcg_at10` (gain = graded judgment), `mrr_at10`, `recall_at10`,
  `oracle_ndcg_at10`, `ann_recall_at10` (exhaustive top-10 found among the R candidates), `ann_top10_agreement`
  (exhaustive top-10 found among the first 10 candidates; the paper's "ANN recall at 10"),
  `qrels_candidate_recall` (the paper's Crecall@R), `probed_pool_qrels_recall`, `actual_candidates`,
  `probed_pool_size`.
- `results/cells/<corpus>/<corpus>__<tag>__extended.json.gz` (`score_seed.py`, scope `extended`): the same layout,
  77 rows: the 11 rows of the core file (per-query records equal to it) plus the p sweep (FP32, SAQ1, SAQ2 at R = 32,
  every tested p) and the R sweep (R = 32 to 256), each with scorers `ce17m` and `estimator_only` (FP32:
  `fp32_order_only`).
  Each file is the as-run JSON with server paths replaced by `/encore` placeholders, then gzip-compressed;
  `PROVENANCE.tsv` gives the checksum of the file as it ran.
- `results/per_query/<corpus>__<arm>__seed{1,2,3}.json`, `__mean3.json` (written by `aggregate.py`): `query_ids`,
  `ndcg10`, `mrr10` per query; arms `exhaustive`, `estionly` (SAQ2 estimator order), `fp32ce`, `saq1ce`, `saq2ce`,
  `fp32ce_unbounded`, `saq2ce_unbounded`. `MANIFEST.json` names the build of each file.
- `results/TABLES.json`, `TABLES.md` (`aggregate.py`): per corpus and arm, per-build values, mean, min, max and
  standard deviation of nDCG, MRR, candidate recall and the two ANN fields; contrasts with paired bootstrap intervals
  (10,000 draws, `default_rng(20260923)`); assignment statistics; `nq_baseline_contrasts` (NQ baselines; not used by
  the tables of this folder).
- `results/TABLES_extended.json`, `TABLES_extended.md` (`aggregate_extended.py`): `p_sweep` and `r_sweep` with
  scorer `ce17m`, per-build means (`per_seed`), and contrasts. Every per-build value equals the mean of the per-query
  records of the extended files (3,510 values; largest difference 1.4e-14); the table modules assert this for each
  value they read.
- `results/gate/`: outcomes of the gates below. `results/A2_COMPLETE.json`: status and the primary mapping.
- `results/HASHES.txt`: sha256 of the run's sources and results, written at the end of the run. 365 files of this
  folder are listed in it (the sources of `src/three_seeds`, the result files, most build records; the 18 extended
  cell files under their names without `.gz`), and all 365 had these hashes before the release copy replaced server
  paths inside them.
- `results/DELETED_INTERMEDIATES.json`: files the run deleted after use (assignment arrays, candidate lists, codes).
- `results/work/`: build records: `kmeans/*/KMEANS.json`; `builds/<corpus>/<tag>/prepared/prepared.done.json` (also
  `exhaustive_control`) and `assignment_stats.json`; `codec_search.done.json` and `codecs/*.codec.json`;
  `builds/<corpus>/pub_s1/prepared/exact_top10.json` (exhaustive top-10 per query, the same for every build);
  `legacy_fp16/<corpus>/COMPLETE.json`; `plans/`; `mappings/`; `a2/`; `a2_probe/`; `saq_seed_build/BUILD.json`.
- `results/inputs/`: records of the inputs (encoder run, published build, SAQ correction gate, search binary build).
- `logs/a2/`: `pipeline.log`, `pipeline_attempt1.log` (see "Known limits"), `pub_vs_leg.log`, `finalize_<corpus>.log`;
  `logs/gate_nq__pub_s1.log`.
- `figure/build_figure.py`, `figure/evidence.json`: the plotting script of Figure 4 and its data file, as they ran on
  2026-10-29.
- `derived/quality_tradeoffs_rebuilt.pdf`: written by `tools/figures/fig4_quality_tradeoffs.py` from the raw files
  (not by the run); equal byte for byte to `paper/figures/quality_tradeoffs.pdf`.

## Figure 4 and its data file

`figure/build_figure.py` reads, per corpus, `probe[].{p,ndcg}`, `quantization[].{bits,ndcg_at10,ann_top10_agreement}`
and `quality.fp32.ndcg_at10` of `figure/evidence.json`, and plots (a) FP32 nDCG@10 at p = 512 minus that at each p,
(b) FP32 minus SAQ nDCG@10 at the selected p for 0.5 to 4 bits, (c) `ann_top10_agreement`. `evidence.json` is a
hybrid. The data file of September (single build) was updated on 2026-10-29 at 08:14 by a step whose script was not
saved: exactly 46 fields per corpus were replaced by three-build means stored as fractions with four decimals
(`probe[].{ndcg,mrr,ann_top10}`, `quantization[].{ndcg_at10,mrr_at10,ann_top10_agreement}`,
`quality.fp32.ndcg_at10`), and a note `provenance.three_seed_figure_values` was added. Every other field is still the
September value of the first build: for example `quality.fp32.mrr_at10` (0.5803, the first build's 58.03, where the
three-build mean is 57.64), `quality.saq1`, `quality.saq2`, `per_query`, `contrasts`, `R_p128`, `exhaustive`,
`estimator_only`, and in `quantization[]` the fields `ann_recall_at10`, `qrels_candidate_recall`,
`ndcg_pct_of_fp32`, `mrr_pct_of_fp32`. The note says that the "fp32 ndcg/mrr/ann" values are three-build means; that
holds for `ndcg_at10` only. The `provenance` paths of the file point to the September runs. The file also carries
data of other experiments (PIR, baselines, client times) that the figure does not read.

`tools/figures/fig4_quality_tradeoffs.py` recomputes the 276 replaced fields from the per-query files of the release
(`results/cells`, core and extended; `../bit_sweep_full_split/results/bits`), checks that each equals
the stored value at the stored precision (17 of them are exact rounding ties, for which the stored neighbour is
kept), rebuilds the 126 plotted points and draws the figure with the statements of `build_figure.py`. With
matplotlib 3.11.1 and the creation time of the printed file, the output is equal byte for byte to
`paper/figures/quality_tradeoffs.pdf`. The check needs only the standard library.

## Checks made during the run

- `gate_s1.py`, for `pub_s1` and for `leg_s1` of each corpus (`results/gate/<corpus>__pub_s1.json`,
  `__leg_s1.json`): centroids bit-identical to the published ones; rotated centroids, both assignments, 512 probes per
  query, exhaustive top-10, pool metrics and exact FP32 candidate lists equal to the published files; spill fraction
  equal; SAQ1 and SAQ2 code and parameter files equal (sha256); SAQ candidate lists equal to the published ones; every
  per-query metric of every published cell equal (largest difference 0.0); the single-build Table 2 cells of that time
  equal to two decimals. All 12 files: `status` PASS, no failure.
- `pub_vs_leg.py` (`results/gate/<corpus>__leg_s1_vs_pub_s1.json`): `leg_s1` and `pub_s1` have the same centroid
  hash, and all 11 cells x 400 queries x all fields are equal (largest difference 0.0). PASS for six corpora.
- Cross-encoder environment (`results/gate/nq__pub_s1__fresh_ce.json`): 16,616 NQ pairs rescored without any cache;
  largest score difference 9.5e-6, no query's metrics changed.
- Legacy FP16 input (`results/work/legacy_fp16/<corpus>/COMPLETE.json`): every chunk equal by sha256 to the published
  manifest (NQ 108, HotpotQA 210, MS MARCO 354, FEVER 217, Climate-FEVER 217, DBpedia 186 chunks); checked when
  written, and for the five corpora of 2026-10-01 hashed again at the end (`reverified_all_chunks`), with the batch
  size of every chunk.
- k-means of seed 1 bit-identical to the published centroids for all six corpora (`identical_to_published` in
  `KMEANS.json`).
- Exhaustive top-10 lists identical for all builds and to the published ones (`exhaustive_control.identical_lists`
  = 400 in `prepared.done.json`).
- Assertions in the scripts: SAQ serialization, packed round trip and estimator error <= 1e-5, search failures 0,
  every candidate in a probed cluster (`codec_search.py`); rotation error < 1e-5, occupancy <= c (`prepare_seed.py`);
  nDCG <= oracle nDCG for every query (`score_seed.py`).

## Known limits

- Three builds; the paper reports their mean. Per-build values and bootstrap intervals are in `results/TABLES.json`;
  the paper does not print the intervals.
- The operating point p was chosen on the first build (the published one), as the paper says. The as-run selection
  (`../storage_accounting/src/r32_extract.py` on 2026-09-22, outcome in
  `../storage_accounting/results/r32_extract.json`) compared only p = 64 and 128; over all tested p <= 128 the rule
  gives the same p on the first build. On the three-build means of Table S1 the same rule gives p = 100 for MS MARCO
  and FEVER, and without the cap Climate-FEVER keeps p = 64 on the first build. `tools/claims/quality.py` prints all
  variants.
- The legacy chunks were written with batch 256 (NQ, HotpotQA, FEVER, DBpedia) and 128 (MS MARCO); Climate-FEVER
  mixes 128 (178 chunks) and 256 (chunks 176, 178 and 180 to 216). The data equal the published chunks by sha256.
- Part of the cross-encoder scores were taken from caches of earlier runs (`pair_counts`); the environment gate above
  shows equal results without cache on NQ.
- Seconds in the logs were measured on a shared machine and are not cost measurements.
- The first attempt of `a2_pipeline.sh` (`logs/a2/pipeline_attempt1.log`) failed after all gates had passed: it
  tried to rescore extended cells of builds whose candidate files had been deleted. The rerun scored the extended
  scope of `leg_s1` to `leg_s3` only; the extended cells of `pub_s1` are those of 2026-09-30.
- `a2_finish.sh` ends by calling `record_tables.py`, a script that wrote an internal summary of the tables and is not
  included; a rerun of `a2_finish.sh` stops at that step (exit 28) unless it is adapted (section "Running the pipeline
  from this tree").
- Figure 4's data file is a hybrid (above).

## Not included

- The score files next to the cells (`*.scores.json.gz`, `scores.sqlite`).
- Control builds (`sub_s1` to `sub_s3`, `leg_s1` cells; `results/control_*`; `results/archive_20260930`), the
  comparison of the two mappings (`results/A2_DELTA.*`), and the internal summaries of the run (written by
  `record_tables.py`).
- Centroids, assignments, probes, candidate lists, SAQ codes and parameters, rotated vectors, embeddings (FP32 of six
  corpora, and the regenerated legacy FP16 chunks), corpus text, compiled binaries. Several were deleted on the
  server after use (`results/DELETED_INTERMEDIATES.json`). They are regenerated by the commands above from the
  corpora, the model checkpoints and the SAQ commit with its correction.

## NQ build inputs for rerunning the pipeline

To let a reader rerun the NQ part of the pipeline from the cluster assignment onward without retraining k-means, the
release includes, for the three NQ builds, the files that fix every random choice before quantization
(`results/work/builds/nq/<build>/prepared/`, gzip-compressed, contents unchanged):

| File | Content | Checked against |
|---|---|---|
| `centroids.npy.gz` (pub_s1, leg_s2, leg_s3) | the L = 4,096 k-means centroids of the build, float32, shape (4096, 768) | `artifacts.centroids.npy.sha256` of the build's `prepared.done.json` |
| `assignment_strict_cap1.5.u32.gz` (pub_s1, leg_s2, leg_s3) | the capacity-constrained assignment: one little-endian uint32 cluster id per document | `artifacts.assignment_strict_cap1.5.u32.sha256` of the same file |
| `pca.npz.gz` (pub_s1 only; shared by all builds) | the PCA basis applied to vectors and queries before the SAQ rotation | the `prepared.done.json` of the September quality campaign that produced it (sha256 starting `12d32b61fc21`) |

Document order: entry i of the assignment belongs to the i-th NQ document id in string order (the BEIR identifiers
sorted as strings, 2,681,468 unique ids; the run's `doc_ids.json`, sha256
`5e50360c26ce7a1c8c314dc70f537f33823128dc8800dd00d4331821271a19c8`, is that sorted list; the sha256 of the ids joined
by newlines is `a003b38e8d26bc4d44f8c3ff861a85212f9d17b60e455c3091a5439213d4174d`). The FP32 document embeddings
are not included (about 7.7 GiB); they are regenerated with the encoder script and model revision of this folder.
Centroids and assignments of the other corpora are recorded by checksum in their builds' `prepared.done.json` and
are not included because of their size.

## Running the pipeline from this tree

The scripts of `src/` are the files that ran. They read absolute paths under `/encore/` and the outputs of earlier
run directories, and they check their own inputs. This section says what a fresh run of them needs, and what
`tools/relocate.py` provides:

```bash
python tools/relocate.py --root R --out R/src_copy --only quality_three_seeds --update-manifests --stage
```

writes adapted copies of the scripts to `R/src_copy/` (the repository itself is not modified) and prints every change
it makes. None of the steps below has been run on a fresh machine.

1. **Layout.** In the copies every `/encore/` becomes `R/`. Several scripts also join the base directory with
   `runs/<run>`, that is `/encore/base/runs/<run>` (`quality_source/common.py`, `three_seeds/score_seed.py`): on our
   server `/encore/base/runs` and `/encore/runs` were one directory, so `R/base/runs` must lead to `R/runs`.
   `--stage` makes that symbolic link.
2. **The `bench` package.** `published_build/build_routes.py`, `published_build/sketch_ce_any.py` and
   `quality_source/score.py` put `/encore/base/encbench` on `sys.path` and import `bench` from it;
   `three_seeds/score_seed.py` reads the corpora from `/encore/base/encbench/data/<corpus>/`. The package is
   `src/encbench/bench/`. `--stage` copies it to `R/base/encbench/bench/`; `bench/data.py` then prepares the corpora in
   `R/base/encbench/data/` (its base folder is the parent of `bench/`). `python tools/fetch_inputs.py --run --dest
   R --only beir` puts the six BEIR archives where `ensure_dataset` looks for them and compares the sha256 of each
   `corpus.jsonl` with our `_stats.json`.
3. **Release markers.** `require_release()` of `quality_source/common.py` (called by `prepare_fp32.py` and `score.py`)
   and of `published_build/protocol_aligned/common.py` (called by `build_aligned.py`) stops a script unless
   `/encore/base/runs/campaign_0915/client/TIMING_RELEASE.json` and `MAXSIM_TIMING_RELEASE.json` next to it say
   `released: true` and `status: complete`: on our server the quality jobs waited until the timing measurements of
   that campaign had finished. The two markers of our run, and the cost marker that was next to them, are in
   `results/inputs/release_markers/campaign_0915/{client,cost}/`; `--stage` copies them to
   `R/runs/campaign_0915/{client,cost}/`, which the link of step 1 makes `R/base/runs/campaign_0915/`.
4. **Source manifest.** `source_identity()` of `quality_source/common.py` asserts that each file listed in
   `quality_source/source_manifest.json` has the sha256 listed there. The manifest holds the hashes of the files as
   they ran. Three released files differ from them, `common.py`, `score.py` and `ORIGINS.json` (renamed paths and
   recorded text fixes, `PROVENANCE.tsv`), and a relocated copy can differ again. `--update-manifests` rewrites the
   hashes in the copies only and prints each change; the manifest in the repository keeps the as-run values, which
   identify the files of our run.
5. **The last step of `a2_finish.sh`.** Its step 9 calls `record_tables.py`, a script that wrote an internal
   summary of the tables and is not included, and exits on its failure (exit 28) before `finalize.py`, which writes
   `HASHES.txt`. `relocate.py` replaces that call in the copy by a message and prints the adaptation;
   `finalize.py` does not read its output.
6. **What `relocate.py` leaves as it ran.** The GPUs are chosen by UUID (`GPU=` in `chain.sh`, `chain_v2.sh`,
   `a2_pipeline.sh`, `extended_one.sh`; `prepare_seed.py` asserts its UUID); `--gpu-map OLD=NEW` replaces a UUID in the
   copies, and the tool lists the UUIDs that remain. The `taskset` core lists (for example cores 62, 63, 126 and 127
   in `a2_finish.sh`) assume 128 logical CPUs. `codec_search.py` asserts the sha256 of the compiled first-stage scan
   of our run (`SEARCH_SHA`, a binary built with `-march=native`, `results/inputs/quality_source_build/BUILD.json`); a
   binary built on another machine has another hash, and that check has to be changed by hand in the copy. The
   interpreters are those of the two environments of `env/README.md` (`/encore/base/micromamba/envs/encbench`, also
   reached as `plir_encbench`, and `/encore/base/micromamba/envs/ce_eval`).
7. **Inputs from earlier run directories.** The three-build scripts read, from run directories that are not
   included: the published build (`/encore/runs/campaign_0915/quality/<corpus>/`: `query_ids.json`,
   `query_texts.json`, `qrels.json`, `doc_ids.json`, `input_manifest.json`, `quantizer_raw.npz`; written by
   `published_build/build_routes.py`), the FP32 embeddings (`/encore/runs/eval_0916/encoder_full_run_1789486361/`;
   `encoder/encode_fp32.py`), the prepared files of the frozen pipeline
   (`/encore/runs/eval_0916/quality_campaign_1789487160/fresh_<corpus>/{fp32_prepared,sweep_prepared}/`;
   `quality_source/run_study.py`), the frozen pipeline with its compiled scan
   (`/encore/runs/eval_0916/quality_source_1789487068/`), and the SAQ checkout, its corrected header and the codec
   libraries (`/encore/runs/campaign_0915/vendor/`, `/encore/runs/campaign_0915/codec/`,
   `/encore/runs/campaign_0915/codec_deps/`). `build_routes.py` also takes the
   candidate query identifiers from the routed results of an earlier benchmark
   (`/encore/base/route_results/P1-denseon__<corpus>__exact.routed.json`, not included; its sha256 is
   `original_routed_sha256` in `results/inputs/published_build/<corpus>/input_manifest.json`); the 400 identifiers it
   selects are `data/queries/beir_<corpus>_selected400.json`. Cross-encoder scores are looked up in the score caches of
   earlier runs and computed where no cache is present (`score_seed.py`), so a fresh run computes all of them.
