# SAQ bit sweep and full evaluation splits, three builds

Written for the artifact release; it is not part of any measured pipeline. Every statement below points at a file of
this repository, or says that it rests on a record of the run that is not included.

## What this is

Two extensions of `../quality_three_seeds`, run on the same three builds per corpus on 2026-10-29:

1. Bit sweep: SAQ at 0.5, 1.5, 3 and 4 bits per dimension (1 and 2 bits are in `../quality_three_seeds`), at the
   selected p and R = 32, followed by the 17M cross-encoder, on the 400 queries of each of the six BEIR corpora. It
   answers how much final quality and ANN recall change with the bit budget.
2. Full evaluation splits: SAQ2 and FP32 first stages with the cross-encoder, the SAQ2 candidates in estimator
   order, and exhaustive FP32 search, on every evaluation query of NQ, HotpotQA, MS MARCO, FEVER and Climate-FEVER
   (26,038 queries; with DBpedia's 400, which are its whole split, 26,438). It answers whether the operating point
   chosen on the 400-query subsets holds on all queries, and on the queries not used for the choice.

The folder also keeps the scripts and the summary of the first full-split run (2026-09-23, first build only), whose
scripts the three-build run reuses.

## Paper items

| Item | File in this folder | Key |
|---|---|---|
| Table S2, rows 0.5, 1.5, 3, 4 bits (`table_bits_full.tex`) | `results/bits/<corpus>/<corpus>__{pub_s1,leg_s2,leg_s3}__bits.json` | `results[]` row `selector` `saq_b<bits>`, `scorer` `ce17m`: mean of `per_query[*].{mrr_at10,ndcg_at10,ann_top10_agreement}` |
| Table S7, column SAQ4-SAQ1 (`table_precision_intervals.tex`) | same, `saq_b4`, `ndcg_at10` | with SAQ1 from `../quality_three_seeds` |
| Figure 4 (b), (c), bit points 0.5, 1.5, 3, 4 | same | `ndcg_at10`, `ann_top10_agreement` |
| Section 6.2: "at 0.5 bits, nDCG@10 drops by 1.5--10.6 points"; abstract and Section 1: NQ, one to four bits | same | via `tools/claims/quality.py` |
| Table S8 (`table_fullsplit.tex`), five corpora | `results/work/full/<corpus>/<tag>/scores/results.json.gz` | `results[]` rows `exact_fp32`, `saq_b2`, `saq_b2_estimator_only`: mean of `per_query[*].ndcg_at10`, last column without the queries of `data/queries/beir_<corpus>_selected400.json`; query count `NQ` in `prepared/prepared.done.json` |
| Section 6.2 and Supplement C.3: SAQ2 loss on all queries, the cross-encoder on all queries, removing the selection queries; Section 8: 99.5% | as Table S8 | via `tools/claims/quality.py` |
| Supplement C.3: "query counts, MRR, exhaustive FP32 and estimator-only scores, and results excluding the 400-query subsets ... are preserved in the accompanying summary" | `derived/FULLSPLIT_SUMMARY.json`, `.md` | written by `tools/derive_fullsplit_summary.py` |

Modules: `tools/tables/table_bits_full.py`, `table_precision_intervals.py`, `table_fullsplit.py`;
`tools/claims/quality.py`; `tools/figures/fig4_quality_tradeoffs.py`.

## Variants

- Builds: `pub_s1`, `leg_s2`, `leg_s3` of `../quality_three_seeds` (seeds and inputs described there): centroids,
  capacity-constrained assignment, rotation and selected p are those of the build. SAQ is encoded again here with the
  seeded encoder of that folder, `COURIER_SAQ_SEED` = 20260915 + s - 1 (s = 1, 2, 3).
- Bit sweep: nominal 0.5, 1.5, 3, 4 bits; segment plans and entry sizes per build in
  `results/work/bits/<corpus>/<tag>/bits_search.done.json` (NQ: 84, 188, 332, 436 bytes per entry with the identifier);
  selected p (128 or 64), R = 32; 400 queries (`data/queries/beir_<corpus>_selected400.json`).
- Full split: SAQ2 at the selected p, R = 32; FP32 first stage at the same p; exhaustive FP32 top-10 over all N.
  Queries: every query with at least one positive judgment (`data/queries/beir_<corpus>_full.json`: NQ 3,452,
  HotpotQA 7,405, MS MARCO 6,980 from the development judgments, FEVER 6,666, Climate-FEVER 1,535). The 400 selection
  queries are among them.
- Cross-encoder `cross-encoder/ettin-reranker-17m-v1` (revision and settings as in `../quality_three_seeds`); no PIR,
  no batching, no baseline.

## Inputs

- The prepared files of the three builds of `../quality_three_seeds` on the server
  (`/encore/runs/quality_seeds_0930/work/builds/<corpus>/<tag>/prepared/`: centroids, assignment, rotated vectors,
  probes) and its seeded SAQ encoder.
- Query embeddings of the full splits from the first full-split run (`/encore/runs/misc_0923/fullsplit/<corpus>/prepared/queries.npy`,
  DenseOn as in `../quality_three_seeds`); for the 400 selection queries `prepare_full_seed.py` puts back the
  embeddings of the build.
- The frozen search binary and corpus text of the campaign; cross-encoder score caches of earlier runs (lookup as in
  `../quality_three_seeds`).

## How it ran

Run directory `/encore/runs/bits_full_1029`, 2026-10-29, on the machine of Section 6.1.

1. Smoke tests of `bits_search.py` and `chain_full.sh` on Climate-FEVER, build `pub_s1`, before the main run
   (`logs/smoke_bits_cf.log`: 3 min 30 s; `logs/smoke_full_cf.log`: 07:54:46 to 07:56:35 KST; the command lines are
   not recorded). Their outputs are the results of that build: the main run found them done
   (`logs/bits_search__climate-fever__pub_s1.log`, `logs/full__climate-fever__pub_s1.log`).
2. `python src/bits_full_three_seeds/run_all.py`, 07:57:10 to 08:07:40 KST (`logs/run_all.jsonl`,
   `results/ALL_DONE.json`). Seven GPU workers (one GPU each, chosen by UUID, eight cores each) ran
   `chain_full.sh <corpus> <tag> <s>` for five corpora x three builds, then `score_bits.py <corpus> bits ...` per
   corpus; nine CPU workers (four cores each) ran `bits_search.py <corpus> <tag> <s>` for six corpora x three builds.
   - `bits_search.py`: encode the build at each bit budget with the seeded encoder, search the selected p with the
     frozen binary, keep the ranked candidate lists.
   - `score_bits.py` (a copy of `../quality_three_seeds/src/three_seeds/score_seed.py` with a `bits` scope): score the
     R = 32 cells of the three builds with the cross-encoder; per-query metrics as there.
   - `chain_full.sh`: `prepare_full_seed.py` (full-split queries, probes, exact FP32 candidates of the probed clusters
     and exhaustive top-10 by a scan over the clusters, pool metrics); SAQ2 encode; `src/fullsplit_source/chunk_search.py`
     (frozen search binary on chunks of 400 queries); `build_candidates.py` (R = 32 SAQ2 candidates and the same lists
     in estimator order); `score_full.py` (cross-encoder, metrics, estimator-only and exhaustive rows).
3. 08:11 and 08:12: `results/SUMMARY_raw.json` and `results/MEANS3.json` were written by a step whose script was not
   saved (see "Known limits").

The first full-split run (2026-09-23, build `pub_s1` only) used `src/fullsplit_source/run_dataset.sh`,
`finish_dataset.sh`, `prepare_full.py` and `analyse_full.py`; its summary is `results/fullsplit_0923/FULLSPLIT_SUMMARY.json`.

## Outputs

- `results/bits/<corpus>/<corpus>__<tag>__bits.json` (`score_bits.py`): same layout as the core cell files of
  `../quality_three_seeds` (`results[]` rows `saq_b{0.5,1.5,3,4}` with scorers `ce17m` and `estimator_only`, an
  `exhaustive` row, `per_query` metrics, `assignment`, seeds, scorer identity, `pair_counts`).
- `results/work/bits/<corpus>/<tag>/bits_search.done.json`: per bit budget the codec record (plan, entry bytes,
  sha256 of codes and parameters), the encoder and search binary hashes, the seeds.
- `results/work/full/<corpus>/<tag>/`: `prepared/prepared.done.json` (number of queries `NQ`, `p`,
  `subsample_reproduced`, `max_abs_query_difference_on_shared_400`, hashes of the prepared files),
  `codec_b2.codec.json`, `saq_b2_p<p>.search.json` (per chunk of queries: pool size, retained rows, hash),
  `scores/scores.done.json` (sha256 of the per-query `results.json` and of the raw scores, as written by the run),
  `scores/model_metadata.json` (scorer identity, caches used).
- `results/work/full/<corpus>/<tag>/scores/results.json.gz` (`score_full.py`): `qids` (the queries of
  `data/queries/beir_<corpus>_full.json`, in that order), `NQ`, `p`; `results[]` rows `exact_fp32`, `saq_b2`,
  `saq_b2_estimator_only` and `exhaustive` with `means` and `per_query` (query id -> the metrics of
  `../quality_three_seeds`). Each file is the as-run JSON with server paths replaced by `/encore` placeholders, then
  gzip-compressed, so its bytes no longer have the `result_sha256` of `scores.done.json`; `PROVENANCE.tsv` gives the
  checksum of the file as it ran, which equals that `result_sha256`.
- `results/SUMMARY_raw.json`: per build, nDCG@10, MRR@10 and ANN recall at 10 of each bit budget, and nDCG@10 of the
  full-split arms `saq_b2`, `exact_fp32`, `saq_b2_esti`, rounded to two decimals.
- `results/MEANS3.json`: `bits["<corpus>|<bits>"]` = three-build [MRR, nDCG, ANN]; `full.<corpus>` = query count and
  three-build nDCG@10 of FP32 (`fp32`), SAQ2 (`saq2`), estimator order (`esti`) and SAQ2 without the 400 selection
  queries (`dagger`), all rounded to two decimals. Its values are the printed cells of Tables S2 (0.5, 1.5, 3, 4 bits),
  S7 (last column) and S8. The 45 full-split values of `SUMMARY_raw.json` and the 20 of `MEANS3.json` equal the
  means recomputed from the per-query files, rounded to two decimals.
- `results/fullsplit_0923/FULLSPLIT_SUMMARY.json`: first build only (2026-09-23): per corpus nDCG and MRR of each arm
  on the split and without the selection queries, retention, bootstrap intervals. Superseded by the three-build
  numbers of the paper.
- `derived/FULLSPLIT_SUMMARY.json`, `.md`: written by `tools/derive_fullsplit_summary.py`, not by the run. Per corpus
  and build: query counts, nDCG@10 and MRR@10 of FP32 + CE, SAQ2 + CE, estimator order and exhaustive FP32, on the
  split and without the 400 selection queries, and the three-build means, for the five full splits and DBpedia (from
  the 400-query files of `../quality_three_seeds`); 26,438 queries. It is the summary the supplement refers to,
  derived from the per-query files.
- `logs/`: `run_all.jsonl` (start and end of every task, cores, GPU, exit code), per-task logs, smoke-test logs.

## Checks made during the run

- `bits_search.py` and `chain_full.sh`: the encoder reports the expected `saq_srand_seed`; serialized bytes equal,
  packed round trip without mismatch, estimator error <= 1e-5, N as expected; search failures 0 and every document id
  checked; candidates in descending estimate and inside the probed clusters.
- `prepare_full_seed.py`: the floor-stride subsample of the full split equals the saved 400 query ids, with equal
  judgments; the full-split embeddings of those 400 queries differ from the build's by at most 1.6e-6 (limit 1e-4,
  values in `prepared.done.json`) and are replaced by them; their 512 probes equal the build's probes.
- `score_full.py` and `score_bits.py`: at most 32 candidates per query; nDCG <= oracle nDCG for every query.
- Exit code 0 for every task in `logs/run_all.jsonl`.

## Known limits

- `SUMMARY_raw.json` and `MEANS3.json` were written by a step whose script was not saved; the tools do not read them
  for the full splits.
- Column Delta_CE of Table S8 is the difference of the two printed means. On HotpotQA and Climate-FEVER the
  unrounded difference rounds to a different second decimal: 75.0728 - 68.8963 = 6.1765 (printed 75.07 - 68.90 =
  +6.17) and 42.4627 - 37.2957 = 5.1670 (printed 42.46 - 37.30 = +5.16).
- The exhaustive FP32 top-10 of the full splits is found by a scan over the clusters of the build, and its list
  (`exact_top10.json`, sha256 in `prepared.done.json`) differs between builds on NQ, HotpotQA, MS MARCO and FEVER.
  The per-query metrics differ only on NQ, for 2 of 3,452 queries (`test303`, `test1829`; same recall, other ranks):
  exhaustive nDCG@10 59.23, 59.23, 59.22. The paper does not print exhaustive FP32 on the full splits.
- The bit-sweep part of `MEANS3.json` is the mean of the rounded per-build values of `SUMMARY_raw.json`, rounded again;
  the full-split part is not (MS MARCO FP32: the mean of the rounded per-build values is 42.22, the file and the paper
  have 42.23, the per-query files give 42.2251), so it was computed from unrounded values. Two printed bit-sweep cells are exact ties of the unrounded
  three-build mean: NQ 0.5 bits ANN recall at 10 (54.175, printed 54.17) and HotpotQA 4 bits (87.775, printed 87.78).
- `SUMMARY_raw.json` rounds ties of the per-build ANN values one way (for example NQ 0.5 bits, first build: 54.075
  stored as 54.07; 3 bits: 88.125 stored as 88.13).
- DBpedia has no full-split run: its evaluation split is the 400 queries of `../quality_three_seeds`.
- The full-split scores reuse the cross-encoder caches of earlier runs, including the three-seed run.
- Seconds in the logs were measured with seven GPU jobs and nine CPU jobs at the same time and are not cost
  measurements.

## Not included

- Candidate lists (`candidates.json`, `candidates_esti.json`, `saq_candidates_bits.json`), score files
  (`scores.json.gz`, `scores.sqlite`), prepared arrays (query embeddings, probes, exact candidates), SAQ codes (deleted
  in the run after the search). They are regenerated by the commands above from the builds of `../quality_three_seeds`.
