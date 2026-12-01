# Separate development/test selection of the operating point (NQ, HotpotQA, Climate-FEVER)

Written for the artifact release; it is not part of any measured pipeline. Every statement below points at a file of
this repository, or says that it rests on a record of the run that is not included.

## What this is

A control for the choice of the operating point on the same 400 queries that the main evaluation reports. On NQ,
HotpotQA and Climate-FEVER, 400 further queries, disjoint from the 400 main queries, were split into 200 development
and 200 test queries. The number of clusters p, the candidate budget R and the bit budget were chosen on the
development queries only and frozen; the frozen configuration was then scored once on the test queries. The rule here
has no cap on p and chooses p and R jointly; it is not the rule of the main evaluation.

## Paper items

| Item | File in this folder | Key |
|---|---|---|
| Table S9 (`table_development_inline.tex`): p, R, b | `results/<corpus>/FROZEN_DECISION.json` | `p`, `R`, `bit` (32 = FP32) |
| Table S9: MRR, nDCG, Crecall@R on the 200 test queries | `results/<corpus>/TEST/results.json` | row with the frozen `selector`, `p`, `R`: mean of `per_query[*].{mrr_at10,ndcg_at10,qrels_candidate_recall}` |
| Supplement C.3: NQ "7.00 points lower candidate recall and 1.85 points higher nDCG than FP32 at p=512, R=256" | `results/nq/TEST/results.json` | mean per-query difference to the `exact_fp32`, p 512, R 256 row |
| Supplement C.3: HotpotQA "loses 0.93 points nDCG to its matched FP32 setting" | `results/hotpotqa/TEST/results.json` | difference to `exact_fp32` at the same p and R |
| Supplement C.3: "Climate-FEVER retains FP32" | `results/climate-fever/FROZEN_DECISION.json` | `bit` 32, `compressed_choice_feasible` false |
| Supplement C.3: 400 further queries, disjoint, 200 + 200 | `data/queries/devtest_<corpus>_{all400,development200,test200}.json` | |
| Supplement C.3: "decisions are frozen before test scoring" | `results/<corpus>/FROZEN_DECISION.json`, `TEST/results.json` | `frozen_time` earlier than `started` |

Module: `tools/tables/table_development_inline.py`; text: `tools/claims/quality.py` (`suppC.3-*`).

## Variants

- One build: the build of the 2026-09-16 campaign, which is the first build of `../quality_three_seeds` (published
  centroids, capacity-constrained assignment `strict_cap1.5`, its SAQ1 and SAQ2 codes; hashes of the code files in
  `results/<corpus>/CODEC_b{1,2}.json`). One run.
- New queries encoded with DenseOn in FP32 as in `../quality_three_seeds` (`prepare_new_queries.py`,
  `torch.manual_seed(20260917)`, inference only); cross-encoder `ettin-reranker-17m-v1` as there.
- Development grid: FP32 first stage, p in {1, 4, 16, 32, 64, 100, 128, 256, 512}, R in {32, 64, 128, 256}.
- Rule (`run_new_queries.py`): among the FP32 development cells, the smallest p, then the smallest R, whose MRR@10 and
  nDCG@10 are both within 0.005 (0.5 points) of the best values; if none, the smallest largest regret
  (`FP32_DEV_SELECTION.json`). Then SAQ1 and SAQ2 are searched at that p and scored on the development queries, and
  the smallest bit budget whose two metrics are within 0.005 of the chosen FP32 cell at the same R is taken, else FP32
  (`FROZEN_DECISION.json`).
- Test: the 200 test queries, FP32 at the chosen p and at p = 512, SAQ1 and SAQ2 at the chosen p, each at
  R = 32, 64, 128, 256.
- Queries: the evaluation queries of the corpus not among the 400 main queries, ordered by
  sha256("fresh-followup-20260917-v1:<corpus>:<query id>"); the first 200 are the development queries, the next 200
  the test queries (`data/queries/devtest_*`). The script that wrote these lists was not saved; the run recorded the
  rule next to the lists (that record is not included), and `tools/claims/quality.py` checks that the rule reproduces
  the lists exactly.
- Outcome: NQ p = 512, R = 32, SAQ2; HotpotQA p = 512, R = 128, SAQ2; Climate-FEVER p = 256, R = 64, FP32.
- No PIR, no batching, no baseline.

## Inputs

- The prepared files and SAQ codes of the 2026-09-16 campaign (`/encore/runs/eval_0916/quality_campaign_1789487160/fresh_<corpus>`),
  its search binary, corpus text, query and judgment files of the corpora, model checkpoints.

## How it ran

Run directory `/encore/runs/followup_0917`, 2026-09-17, machine of Section 6.1. Each corpus pipeline ran on one CPU core
(`taskset`), one thread, and one GPU chosen by UUID, under a 7 GiB memory limit per child process.

1. Serial queue, second version (`src/serial_v2/heldout_queue.py` -> `run_new_queries.py nq ...`; launch record
   `src/serial_v2/LAUNCH.json`). Its first version had stopped at a combined encoder-and-retrieval gate; the second
   version checks the two separately (`src/serial_v2/NEW_SELECTION_PLAN.json`). The failed attempt is not included.
2. While NQ was running, the parallel version (`src/parallel/parallel_queries.py`, plan `PARALLEL_PLAN.json`) took
   over the running NQ pipeline and started HotpotQA and Climate-FEVER beside it. `run_new_queries.py` of the two
   versions differs only in the CPU and GPU arguments.
3. Per corpus, `run_new_queries.py`: `prepare_new_queries.py` (encode the 400 queries, probes, exact FP32 candidates,
   pool metrics, exhaustive top-10; gates), then `score.py` and `verify_results.py` for `FP32_DEVELOPMENT`, the SAQ
   searches, `BIT_DEVELOPMENT`, the frozen decision, and `TEST`.
   Decisions frozen at 07:52:50 (NQ), 08:00:54 (Climate-FEVER), 08:04:00 (HotpotQA) KST; test scoring started 11 s
   later in each case; all complete at 08:06:30 (`results/COMPLETE.json`).
4. On the workstation, `src/analysis/collect_new_queries.py` fetched the result files, checked their hashes and the
   frozen order, and computed the contrasts quoted in Supplement C.3 (it imports a bootstrap function from another
   workstation script, not included; the paper prints no interval of this study).

## Outputs

Per corpus, `results/<corpus>/`:
- `FROZEN_DECISION.json`: `p`, `R`, `bit`, `compressed_choice_feasible`, `tolerance`, hashes of the development
  selection and of the bit development results, sha256 of the test query ids, `frozen_before_test_scoring`,
  `frozen_time`.
- `FP32_DEV_SELECTION.json`: chosen p and R, their development metrics, the best values, `jointly_feasible`.
- `FP32_DEVELOPMENT/results.json` (all FP32 cells on the 200 development queries), `BIT_DEVELOPMENT/results.json`
  (SAQ1, SAQ2 at the chosen p), `TEST/results.json` (the test cells): `qids`, `results[]` with `selector`, `p`, `R`,
  `means`, `per_query` (metrics as in `../quality_three_seeds`); each with `VERIFIED.json` (independent recomputation
  and the sha256 of `results.json`) and `model_metadata.json`.
- `prepared/ENCODER_GATE.json`, `prepared/CANDIDATE_GATE.json`, `prepared/prepared.done.json`,
  `development/prepared.done.json`, `TEST/prepared.done.json`, `CODEC_b{1,2}.json`, `IDENTITY.json`, `COMPLETE.json`.
`results/COMPLETE.json`: status of the three pipelines.

## Checks made during the run

- Encoder gate (`prepared/ENCODER_GATE.json`): 20 queries of the main evaluation encoded again, largest difference to
  their stored embeddings at most 1.4e-6 on each corpus (limit 2e-5).
- Retrieval gate (`prepared/CANDIDATE_GATE.json`): with the stored embeddings of those 20 queries, the exact candidate
  lists of 18 configurations are reproduced in order (no mismatch).
- `verify_results.py` after each scoring stage (`VERIFIED.json`: PASS, number of comparisons, hashes).
- The frozen decision names the sha256 of the test query ids and was written before the test scoring started;
  `collect_new_queries.py` asserts both, that development and test are disjoint and of 200 queries each, and that they
  are disjoint from the 400 main queries.

## Known limits

- One build, one run, 200 test queries per corpus. The paper's statement that measurements with randomness are
  repeated three times does not apply to this study.
- The 400 further queries had been used in earlier baseline experiments of the project (`test_scope` of
  `src/serial_v2/NEW_SELECTION_PLAN.json`: "historical canonical routing exposure disclosed"); the supplement says so.
- The NQ contrast of Supplement C.3 (1.85 points) is the mean per-query difference; the difference of the two printed
  means would be 1.86.
- The rule chooses p without a cap and p and R jointly; Table S9 is not comparable to the main operating points.

## Not included

- The query texts and judgments of the 400 further queries (with the lists of the run), candidate lists, score files,
  query embeddings and probes, the failed first attempt, the workstation summary of the contrasts (it holds workstation
  paths; `tools/claims/quality.py` recomputes the contrasts from `TEST/results.json`).

## Frozen query sets (added after the review)

`src/{analysis,parallel,serial_v2}/FROZEN_QUERY_SETS.json` is the frozen query-set file that these scripts read from
their own folder (for each corpus: the eligible queries, the 400 drawn, and the 200 development / 200 test split). Its
as-run sha256 `3d43ab9b04885128067cfd175c4a80178ab7f71a0300b41fc16960889a52c040` is the value in the scripts'
`source_manifest.json`; the released copy differs only by renamed paths (`PROVENANCE.tsv`), so a rerun uses
`tools/relocate.py --update-manifests`. Its development and test lists equal `data/queries/devtest_<corpus>_*.json`.

