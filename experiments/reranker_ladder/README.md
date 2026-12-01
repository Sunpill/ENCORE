# Cross-encoder size: 17M, 150M and 400M rerankers on the same candidates

Written for the artifact release; it is not part of any measured pipeline. Every statement below points at a file of
this repository, or says that it rests on a record of the run that is not included.

## What this is

What a larger cross-encoder buys and costs when the first stage is unchanged: three sizes of the Ettin reranker
rerank the same SAQ2, R = 32 candidates of the first build on the six BEIR corpora. Quality is nDCG@10 on 400 queries;
cost is the time of one search's 32 query-document pairs on four CPU cores and on one GPU.

## Paper items

| Item | File in this folder | Key |
|---|---|---|
| Table S5 (`table_ce_ladder.tex`), nDCG@10 | `results/<corpus>/ladder.json` | `models.<size>.per_query[*].ndcg_at10`, mean x 100 |
| Table S5, CPU seconds | `results/<corpus>/ladder.json` | mean of `models.<size>.cpu_seconds_per_query_R32.values` |
| Table S5, GPU milliseconds | `results/<corpus>/gpu_timing.json` | mean of `models.<size>.values` x 1000 |
| Section 6.5: "the 17M model reaches 61.65 and a 400M one 67.98" (NQ) | `results/nq/ladder.json` | as above |

Module: `tools/tables/table_ce_ladder.py`; text: `tools/claims/quality.py` (`sec6.5-ladder-nq`).

## Variants

- Candidates: SAQ2 at the selected p (128; 64 for MS MARCO and Climate-FEVER), first R = 32 per query, from the
  R = 32 sweep of 2026-09-22 (`R32_candidates.json` of `/encore/runs/r32_sweep_0922/bitsweep/<corpus>/`). These are the
  candidates of the first build of `../quality_three_seeds` (`pub_s1`): `candidate_file_sha256` in `ladder.json`
  equals that build's SAQ2 cell, and the 17M per-query metrics equal that cell's per-query metrics on all six corpora.
  One build only; the 17M column is therefore the first build's value (NQ 61.65), not the three-build mean of
  Table 2 (NQ 61.24).
- Rerankers (FP32, `max_length` 7999 from the campaign `PLAN.json`, the first 2,048 bytes of the document text):
  `cross-encoder/ettin-reranker-17m-v1` revision `9e4aa35321a6dd1a43ca313f500c4b4f7cfb5cc6` (16,797,440 parameters),
  `cross-encoder/ettin-reranker-150m-v1` revision `025501c4e0f9bbeb4c5b198318e0089ff061cc14` (149,014,272),
  `cross-encoder/ettin-reranker-400m-v1` revision `5dca36282a5d85f368d2544002513a29159b4c9e` (394,781,696)
  (`models.<size>.{revision,parameters}` in `ladder.json`).
- Quality: 400 queries per corpus (`data/queries/beir_<corpus>_selected400.json`), all pairs scored on the GPU in
  batches of 64; order by descending score, ties by candidate position.
- CPU time: `ce_ladder_r32.py`, `torch.set_num_threads(4)` inside a job pinned to four cores, the first six queries of
  the sorted query list, one call of `predict` on the 32 pairs of a query (batch 32, tokenization included); the first
  query is a warmup and is excluded; mean of the other five.
- GPU time: `ce_ladder_gpu_timing.py`, one NVIDIA L40S (`gpu` in `gpu_timing.json`), the same six queries, one warmup,
  `torch.cuda.synchronize()` before and after each call; mean of five.
- No PIR, no batching, no baseline.

## Inputs

- Candidate lists and the campaign's prepared query files (2026-09-16 campaign, first build), corpus text, model
  checkpoints from the Hugging Face hub (downloaded by name at the start of the run, `logs/predownload.log`).
- The R = 32 sweep that wrote the candidates: `src/r32_sweep/r32_bitsweep.py`, `src/r32_sweep/launch.sh`; its records
  `results/r32_sweep/<corpus>/{IDENTITY,COMPLETE}.json`, `R32/VERIFIED.json`, `results/r32_sweep/SEARCH_ENV.json`,
  `LAUNCH.jsonl`.

## How it ran

Run directory `/encore/runs/ce_ladder_0922`, 2026-09-22, machine of Section 6.1.

1. `bash src/launch_ladder.sh`: downloads the 150M and 400M checkpoints (20:59 KST, `logs/driver.log`), then starts
   `ce_ladder_r32.py <corpus> <out>` for the six corpora at once (21:01), each on one GPU (0, 1, 2, 3, 5, 6) and four
   pinned cores (0-3, ..., 20-23) (`results/LAUNCH.jsonl`). Each job scores the three models on the GPU and times
   them on its four cores. Finished 21:04 to 21:09 (`results/<corpus>/COMPLETE.json`).
2. `ce_ladder_gpu_timing.py <corpus> <out>` per corpus (logs `logs/gpu_<corpus>.log`), finished 21:18 to 21:19
   (`GPU_COMPLETE.json`). The command that launched these six jobs is not recorded.

Environment: the `ce_eval` Python environment of `../quality_three_seeds` (torch and sentence-transformers versions
are not recorded in the files of this run).

## Outputs

- `results/<corpus>/ladder.json`: `p`, `R`, candidate file and its hashes, text hashes, `max_length`, `dtype`, and per
  model: hub id, revision, parameters, `means` (nDCG@10, MRR@10), `gpu_scoring_seconds` (all 12,800 pairs),
  `cpu_seconds_per_query_R32` (`threads`, `queries`, `mean`, `values`), `per_query` (query id, nDCG@10, MRR@10).
- `results/<corpus>/gpu_timing.json`: GPU name, and per model `gpu_seconds_per_query_R32` and the five `values`.
- `results/<corpus>/COMPLETE.json`, `GPU_COMPLETE.json`: status and finish time. `results/LAUNCH.jsonl`: process,
  GPU and cores of each job.
- `logs/`: per-corpus output of both scripts (the per-model nDCG, MRR and CPU seconds as printed), the driver log,
  the download log.

## Checks made during the run

- Every query has exactly 32 candidates; every candidate text was found; all scores are finite; the model runs in
  FP32 (assertions in `ce_ladder_r32.py`).
- After the run: the 17M per-query metrics equal the first build's SAQ2 cell of `../quality_three_seeds` (largest
  difference 0.0 on all six corpora), and the candidate files have the same sha256.

## Known limits

- One build and one run. Times are the mean of five queries (the first five after the warmup query of the sorted
  list), measured while the six jobs ran at the same time on the same machine.
- The models were loaded by hub name, not by a pinned revision; the revision in `ladder.json` is the one that was
  loaded. `gpu_timing.json` does not record revisions; the GPU script loaded the same names on the same day.
- CPU time includes tokenization and excludes model loading. This harness differs from the client measurement of
  Section 6.5, as the caption of Table S5 says.

## Not included

- The candidate file `R32_candidates.json` (larger than 2 MiB per corpus), the corpus text, model weights. The
  candidates are the SAQ2 lists of the first build, which `../quality_three_seeds` regenerates.
