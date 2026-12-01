# MIRACL English: ENCORE and the three baselines on 32.9 million passages

Written for the artifact release; it is not part of any measured pipeline. The files under `src/`, `results/` and
`logs/` are copies of what ran (server paths replaced by `/encore/...`; the run's root was `/encore/archive/miracl`).
`COURIER` in script comments and outputs is the earlier name of ENCORE.

## What this is

MIRACL English (miracl-corpus v1.0-en: 32,893,221 passages; 799 development queries) as the seventh text workload:
ENCORE's first stage built with L = 16,384 clusters under three system seeds and scored with the cross-encoder; Tiptoe,
PACMANN and PILLAR in their released and adapted forms with the scripts and binaries of the BEIR corpora; and a
corpus-size scaling run over nested subsamples (`mscale`). MIRACL judges only pooled passages, so the scorers also report
Judged@10.

## Paper items

- Table 3, MIRACL column (`tools/tables/table_baselines_new.py`):
  - Ours SAQ1 / SAQ2 -> `results/L16384.json`, `per_seed.dev.saq_b{1,2}_p128` (`ce_ndcg10`, `crecall32`; p = 128 is
    `selected_p`).
  - Released Tiptoe, PACMANN -> `results/base/rel/quality_tt/ARMS.json` arms `tiptoe_s1..3`,
    `results/base/rel/quality_pac/ARMS.json` arms `pacmann_s1..3`.
  - Released PILLAR (our re-implementation) -> `results/base/pillar/results/miracl_PILLAR_QUALITY_minilm_tree.json`,
    `tree_C3_qstar_s{1,2,3}`.
  - Tiptoe adaptation and + CE -> `results/base/ad/quality_tt/ARMS.json` arms `tiptoe_s1..3`.
  - PACMANN adaptation and + CE -> `experiments/baselines_pacmann/results/pacmann_exact_1119/quality/miracl/ARMS.json`
    arms `exact_s1..3` (every record delivered). The Piano-client runs of this folder (`results/base/ad/pacmann_s*`,
    `results/base/ad/quality_pac/ARMS.json` arms `pac192_s1..3`) are their controls.
  - PILLAR adaptation and + CE -> `results/base/pillar/results/miracl_PILLAR_QUALITY_denseon192_tree.json`,
    `tree_C3_qstar_{pub_s1,leg_s2,leg_s3}`.
  - Column header N -> `results/data/CONVERT.json` (`N`).
- Table 2, MIRACL row -> `results/L16384.json` and `results/builds/L16384/s*/BUILD.json` (`tools/tables/table_quality.py`).
- Section 6.1, "32,893,221 passages" -> `results/data/CONVERT.json` (`tools/claims/baselines_text.py`).
- Supplement C.7, Piano losses -> `results/base/ad/pacmann_s{1,2,3}/diag.json` (3 of the 48 runs of
  `experiments/baselines_pacmann`).
- Corpus-size scaling -> `results/mscale/results/MSCALE_QUALITY.json` (`tools/claims/cost.py`); cost rows that use the
  MIRACL builds and PILLAR counts -> `results/builds/L16384/s1/BUILD.json` (`tools/tables/table_comm_select.py`),
  `results/base/pillar/work/miracl/COST_COUNTS[_minilm].json` (`tools/tables/_cost_raw.py`).

## Variants

| Row | Encoder | Dimension / representation | PIR backend | Batching / delivery | Cross-encoder | Parameters | Seeds |
|---|---|---|---|---|---|---|---|
| ENCORE SAQ1, SAQ2 | DenseOn | 768, rotated; SAQ 1 or 2 bits per dimension | none in these quality runs (plaintext first stage) | n/a | 17M on the first 32 (150M in `L16384_150m.json`) | L 16,384, cap 3,012, p 128 (chosen on the training queries), R 32 | system seeds 1, 2, 3 |
| Exhaustive FP32, exact FP32 within p | DenseOn | 768 FP32 | none | n/a | as ENCORE | p 64, 128, 256 | reference rows |
| Released Tiptoe | TAS-B | PCA-192, five-bit slots (Tiptoe's transform) | Tiptoe's own (underhood) | n/a | own ranking (ARMS also holds + CE) | 15,744 clusters, one probe, 20% duplication | k-means 1234, 1235, 1236 |
| Released PACMANN | TAS-B | PCA-192 (from the seed-1234 preparation) | Piano | released batching | own ranking | degree 32, 20 steps, 3 paths, top 100 | walk seeds 1, 2, 3 |
| Released PILLAR (re-implementation) | MiniLM-L-6-v3 | PCA-192 | none (plaintext) | every lookup served | own ranking | Tree C3, q* | k-means orders 1, 2, 3 |
| Tiptoe adaptation | DenseOn | PCA-192, five-bit slots, s0 354, t from r.m.s. 1.33 | Tiptoe's own | n/a | own and + CE | as released | k-means 1234, 1235, 1236 |
| PACMANN adaptation (this folder) | DenseOn | PCA-192 | Piano | corrected client (every record issued) | own and + CE | as released | walk seeds 1, 2, 3 |
| PACMANN adaptation (Table 3) | DenseOn | PCA-192 | none | every requested record delivered (`experiments/baselines_pacmann`, variant E) | own and + CE | as released | walk seeds 1, 2, 3 |
| PILLAR adaptation (re-implementation) | DenseOn | PCA-192 | none (plaintext) | every lookup served | own and + CE | Tree C3, q*, orders of the three ENCORE MIRACL builds | the three builds |
| Corpus-size scaling | DenseOn | 768, SAQ2 | none | n/a | 17M and 150M on the first 32 | six sizes, two cluster sizes, p from L/256 to L/8 | system seeds 1, 2, 3 |

Queries: the 799 development queries for every reported number; the 400 training queries only choose p.

## Inputs

- Corpus: Hugging Face dataset `miracl/miracl-corpus`, folder `miracl-corpus-v1.0-en`, 66 files `docs-*.jsonl.gz`,
  fetched from branch `main` on 2026-11-05 by `src/download.py`, which records no commit. That branch has had no
  commit since 2023-01-05; its head is `d921ec7e349ce0d28daf30b2da9da5ee698bef0d` (read after the runs).
  `results/MANIFEST.json` lists every fetched file with its size and, for the 66 corpus files, the LFS sha256 that the
  download verified (5,060,468,705 bytes in all).
- Development topics and judgments: dataset `miracl/miracl`, `miracl-v1.0-en/topics/topics.miracl-v1.0-en-dev.tsv`
  (36,782 bytes) and `miracl-v1.0-en/qrels/qrels.miracl-v1.0-en-dev.tsv` (167,817 bytes), from the same download; they
  are not LFS files, so only their sizes are recorded.
- Training topics and judgments (`topics.miracl-v1.0-en-train.tsv`, `qrels.miracl-v1.0-en-train.tsv`, part of the
  MIRACL v1.0 distribution; not redistributed): read by `src/train_queries.py` from the same raw folder, but not in
  `MANIFEST.json`; how they were fetched is not recorded. Their sha256, computed after the runs from the copies in the
  run's raw folder: topics `bf468c592e1e72ac447705b1bebac4bab2a4923ac997f69f5b125992a72a8ce9`, judgments
  `d4fbfb2d0a49541b93c3ff7cfd3d9fcf5973d887b8f7b5bf385f0d2921ca205e`.
- Query lists: `data/queries/miracl_en_dev_all799.json` (the 799 development queries) and
  `data/queries/miracl_en_train_selected400.json` (the 400 training queries that choose p, disjoint from them).
- Encoder: `lightonai/DenseOn` snapshot `cb9947ebccb33862d24e3c7ca2edb25e51acd887` (checkpoint sha256
  `09485a8757d3e031d7ab9c9c0e77d2f958339b58ce510feafbe5b6d22164d7f2`), FP32, no autocast, no TF32, CLS pooling,
  normalized, max_seq_length 512, prompts `query: ` and `document: `, batch 64; torch 2.11.0+cu126, transformers 5.3.0,
  sentence-transformers 5.3.0 (`results/emb/IDENTITY_worker*.json`, one per encode worker).
- Released baselines: TAS-B `sentence-transformers/msmarco-distilbert-base-tas-b` revision
  `b12d9352e776979147078a8975a4885042984fd1` (`src/base/run_base.sh`; shard records `results/base/tasb/encodings/miracl/shard*/COMPLETE.json`),
  MiniLM `sentence-transformers/msmarco-MiniLM-L-6-v3` snapshot `fea93b3df3924e5649a4e322c345f951239d2c13`
  (`results/base/pillar/work/miracl/minilm/MINILM.json`).
- Cross-encoders: `cross-encoder/ettin-reranker-17m-v1` snapshot `9e4aa35321a6dd1a43ca313f500c4b4f7cfb5cc6` and
  `cross-encoder/ettin-reranker-150m-v1` snapshot `025501c4e0f9bbeb4c5b198318e0089ff061cc14` (`src/score.py`).
- Binaries from other folders: ENCORE's SAQ coder `saq_aligned_seed` (sha256 `8ad2c502...` in `BUILD.json`; SAQ commit
  `2163ebcedd0ad9c9f4de326e6ca7a860f9eafe52`; see `experiments/quality_three_seeds`); `tiptoe_ports.test`
  (`experiments/baselines_tiptoe`); `bin/pacmann`, `bin/pacmann_graph`, `pacmann_fixed` and the PCA-192 graph builder
  (`experiments/baselines_pacmann`).

## How it ran

1. Stage 1 (`src/start.sh` -> `src/run_stage1.sh`; download by `src/start_download.sh`): `download.py`, `convert.py`
   (`docs_ordered.jsonl` rows `{i, id, t = title + " " + text}` in file order; `CONVERT.json`: N 32,893,221, 799 queries,
   8,350 judged pairs, 2,326 relevant, grades 0 and 1, corpus sha256 `674ccaeb...`), `encode.py` (one worker per GPU,
   claims of 25,000-row chunks, `add_worker.sh` adds workers; 12 identity records), `prepare.py` (population mean and
   covariance of the normalized FP32 vectors, the full 768-dimensional eigenbasis as a rotation, `vectors_pca.f32`,
   and the exhaustive FP32 top 256 per query; `PREPARED.json`). `gate_setup.py` made a 50,000-row copy to test
   prepare, build and score end to end before the full encode.
2. ENCORE (`src/run_ours.sh`): `train_queries.py` (`RandomState(20260915)` chooses 400 of the 2,863 training topics;
   `prepared/train/TRAIN.json`), `build.py <root> 16384 <s>` for s = 1, 2, 3 (GPU k-means with FAISS semantics on
   1,600,000 sampled rows, 20 iterations; strict cap ceil(1.5 N / L) = 3,012 over each row's 64 nearest centroids in
   `RandomState(s-1)` permutation order; SAQ1 and SAQ2 codes with seed 20260915 + s - 1; search in probe chunks of 128;
   `BUILD.json`, `KMEANS.json`), then `score.py <root> 16384` (`L16384.json`); `run_ours150.sh` repeats the scoring with
   the 150M cross-encoder (`L16384_150m.json`). p is chosen on the training queries by the 0.5-point rule (the smallest p
   in {64, 128} whose MRR@10 and nDCG@10 of the first seed's FP32 + CE lists are within 0.5 points of the best):
   `selection.values` in `L16384.json` gives nDCG@10 / MRR@10 of 52.11 / 59.80 at p = 64 and 54.15 / 61.28 at p = 128,
   so p = 128.
3. Tiptoe and PACMANN (`src/base/run_base.sh`, with the RAM ledger, locks and disk gate of `lib.sh`; `prio_ad.sh` moved
   two queued adaptation runs ahead): `patch_miracl.py` writes the MIRACL copies of the BEIR scripts
   (`encode_tasb_miracl.py`, `prepare_seeded_miracl.py`, `adapt_prep_tiptoe.py`, `adapt_prep_pacmann192.py`,
   `verify_enc_miracl.py`, `tiptoe_rankings_miracl.py`, `score_x3_miracl.py`; each edit asserted to apply once, `logs/base/logs/patch.log`).
   TAS-B in 12 shards, checked by `verify_enc_miracl.py`; released Tiptoe preparation per k-means seed 1234, 1235, 1236
   with 15,744 clusters (seed 1 also writes PACMANN's TAS-B PCA-192 inputs); the adaptation's preparation with the same
   seeds and cluster count; six private Tiptoe runs (`GOMAXPROCS=16`, port offsets), each converted by
   `tiptoe_rankings_miracl.py`, which asserts equality with the plaintext oracle; PACMANN graphs, then walk seeds 1, 2, 3
   with `bin/pacmann` (released) and `pacmann_fixed` (adaptation, corrected Piano client, `diag.json`); scoring by
   `score_x3_miracl.py` (17M cross-encoder on the first 32).
4. PILLAR (`src/base/run_pillar.sh`): `patch_pillar.py` copies the re-implementation of `experiments/baselines_pillar`
   with `pl_common.py` pointed at MIRACL views (`src/base_pillar/pl_common.py`); index, `pl_pca192.py`, `pl_minilm.py`,
   Tree candidates with one process per clustered order (the three ENCORE MIRACL builds, and the three MiniLM k-means
   orders), merged by `pl_merge.py`, scored by `pl_score.py`. Bin was not run. `run_pl_counts.sh` ran a copy of
   `pl_cost_counts.py` that reads the 768-dimensional vectors through the memory map (`src/base_pillar/pl_cost_counts.py`;
   the orders are the same).
5. Corpus-size scaling (`src/run_mscale.sh` -> `src/mscale.py`): six nested subsamples per seed (`n01` ... `n32`; each
   keeps every passage judged relevant and draws the rest by `RandomState(100 + s)`), two cluster sizes (N/L = 539.66 and
   2,158.65, folders `c540`, `c2159`), the build procedure of step 2 with SAQ2, probe counts from L/256 to L/8, exhaustive FP32
   + cross-encoder reference per subsample, both cross-encoders; `src/mscale/peek_mscale.py` wrote the interim looks
   `peek_n*.json`.
`summ6.py` is a server-side summary of the PACMANN adaptation (means and MiB); no table module reads its output.
Hardware: the server described in `experiments/baselines_tiptoe/results/followup_0917/baselines/RESOURCES.json`
(503 GB of RAM, which `lib.sh` budgets); GPUs are named by UUID. Times in the logs are not used by the paper items above.

## Outputs

- `results/L16384.json` (`score.py`): `selected_p`, `selection` (training queries), `summary` and `per_seed` for `dev`
  (and `train`) per list: `exhaustive_fp32`, `exact_fp32_p{64,128,256}`, `saq_b{1,2}_p{64,128,256}`, each with
  `ce_ndcg10`, `ce_mrr10`, `own_ndcg10`, `crecall32`, `judged10`, `ce_ndcg10_condensed`. `L16384_150m.json`: the same
  with the 150M cross-encoder.
- `results/builds/L16384/s*/BUILD.json`: k-means record, assignment (cap 3,012; `spill_fraction` 0.0682-0.0699;
  `fallback_count` 8,230 / 4,456 / 5,561), SAQ codec records, timings, mean pool sizes; `KMEANS.json`.
- `results/data/CONVERT.json`, `results/prepared/PREPARED.json` (`orthogonal_error`, `distance_error` of the rotation),
  `results/prepared/train/TRAIN.json`, `results/emb/IDENTITY_*.json`, `results/MANIFEST.json`.
- `results/base/{rel,ad}/`: Tiptoe `tiptoe_s*` (`rankings.txt`, `inputs/COMPLETE.json`, `tiptoe_plaintext_oracle.json`,
  `tiptoe_results/COMPLETE.json`), PACMANN `pacmann_s*` (`rankings.txt`, `cost_report.txt`, and `diag.json` for the
  adaptation), `quality_tt/ARMS.json`, `quality_pac/ARMS.json` (format of `experiments/baselines_tiptoe/README.md`).
- `results/base/pillar/`: `results/base/pillar/results/*_PILLAR_QUALITY_*_tree.json`, `work/miracl/COST_COUNTS*.json`, `PCA192.json`,
  `MINILM.json`, `index/miracl/INDEX.json` (format of `experiments/baselines_pillar/README.md`).
- `results/mscale/`: `n<size>/s<seed>/SUBSET.json` and `c540|c2159/BUILD.json`; `results/mscale/results/MSCALE_QUALITY.json` (234 rows:
  size, N, seed, family, p, L, and both cross-encoders' nDCG@10, MRR@10, Crecall@32, Judged@10).
- Logs: `logs/logs/` (stage 1, ENCORE, scaling smoke test), `logs/base/logs/` (baselines, PILLAR, scaling).

## Checks made during the run

- `download.py` checks the size of every file and the LFS sha256 of every corpus file.
- The encoder identity records carry the checkpoint sha256 and `checkpoint_all_tensors_equal: true`.
- `prepare.py`: rotation orthogonality error 7.2e-7 and distance error 1.2e-7 (`PREPARED.json`).
- `verify_enc_miracl.py`: the TAS-B rows are the scorer's documents in the scorer's order (`logs/base/logs/tasb_verify.log`).
- Tiptoe: all six runs equal their plaintext oracles (asserted by `tiptoe_rankings_miracl.py`, re-checked for this release).
- PACMANN adaptation: every `diag.json` has requested = issued = served records (1,534,080) and `out_missing` 0; the
  Piano client lost 0.19, 0.24 and 0.22% of the issued records (2,920, 3,754 and 3,419 sub-query errors).
- `score_x3_miracl.py` asserts 16,797,440 cross-encoder parameters; `build.py` asserts the SAQ seed in the coder's output
  and duplicate-free candidate lists.

## Known limits

- The download recorded the branch (`main`), not a commit; the training topics' download is not recorded.
- Unlike the BEIR builds, the capacity-bounded assignment needed its fallback (no free cluster among the 64 nearest
  centroids, then the most similar free centroid) for 8,230, 4,456 and 5,561 passages in the three builds.
- With the released batching, PACMANN obtained 70.25, 70.61 and 70.49% of its requested records on MIRACL
  (`logs/base/logs/rel_pac_s{1,2,3}.log`; not stated in the paper).
- No 768-dimensional baseline rows and no PILLAR Bin on MIRACL.
- Only pooled passages are judged (Judged@10 of the exhaustive FP32 + CE list on the development queries: 0.374).

## Not included

The raw download, `docs_ordered.jsonl`, the DenseOn and TAS-B embeddings, the rotated vectors, SAQ codes, cluster
assignments, candidate lists, cross-encoder score caches, Tiptoe and PACMANN inputs other than the manifests listed, the
PACMANN graphs, the PILLAR indexes and pools, and the scaling subsamples' vectors and exhaustive lists. All are
regenerable with the scripts in `src/` from the download.
