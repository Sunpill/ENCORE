# PACMANN: released configuration, batching correction, and our adaptations on the text corpora

Written for the artifact release; it is not part of any measured pipeline. The files under `src/`, `results/` and
`logs/` are copies of what ran (server paths replaced by `/encore/...`); the diffs under `patch/` were written for the
release from the as-run source trees and checked against the as-run file hashes.

## What this is

How well PACMANN (zhou2025pacmann) retrieves on our text corpora when its graph walk receives the records it asks for,
and how many records its released client actually returns. PACMANN walks a proximity graph; every step fetches the
records (vector and neighbour list) of three vertices' 32 neighbours through a batch PIR built on Piano. The folder holds
four variants, which differ in encoder, dimension and, above all, in how the requested records are delivered. They are
kept apart below; never mix their numbers.

## Paper items

- Table 3, block "Released", PACMANN, NQ -> `results/released_saq1img_1103/released/quality/ARMS.json` arms `pacmann_s1..3`;
  five corpora -> `results/released_beir5_1103/<corpus>/quality/ARMS.json` arms `pacmann_s1..3`; MIRACL -> `experiments/miracl`.
- Table 3, block "Our adaptations", PACMANN and "+ CE", seven text workloads -> `results/pacmann_exact_1119/quality/<corpus>/ARMS.json`
  arms `exact_s1..3` (`own_per_query`, `cand_recall_per_query`, `ce17m_per_query`).
- Table S12, "PACMANN 768" and "+ CE" -> NQ `results/baseline_x3_0927/quality/ARMS.json` arms `p768_s1..3`; MS MARCO
  `results/msmarco_baselines_1103/quality/ARMS.json`, other four `results/beir4_baselines_1103/<corpus>/quality/ARMS.json`,
  arms `pac768_s1..3`. NQ MiB and GiB -> `results/baseline_x3_0927/pacmann/runs/pac768_s<k>_a1/{cost_report.txt,diag.json}`
  plus the document rounds of `experiments/communication_as_designed`.
- Section 6.3 / C.4, 71.92% and 552,377 of 768,000 -> `logs/pacmann_pca192_0923/search.log` ("Total query number",
  "Successful query number").
- C.4, released recovery rates -> `logs/followup_0917/baselines/jobs/pacmann_nq/00.log` (NQ seed 1),
  `logs/released_saq1img_1103/released/pacmann_s{2,3}/run.log`, `logs/released_beir5_1103/<corpus>/pacmann_s<k>/run.log`.
- C.4, all 768,000 requested records issued with walk seeds 1, 2, 3 -> `results/baseline_x3_0927/pacmann/runs/pac192_s<k>_a1/{diag.json,COMMAND.json}`.
- C.4, MRR@10 24.70 -> released ARMS above; 0.080 s -> `results/followup_0917/baselines/results/pacmann_nq/cost_report.txt`;
  0.0846 s -> `results/pacmann_pca192_0923/pacmann_results/cost_report.txt`; walk parameters -> `COMMAND.json` of the
  corrected runs and `results/followup_0917/baselines/jobs/pacmann_nq/COMMANDS.json`.
- C.7, 0.07-0.72% -> the 48 `diag.json` files of variant C: NQ (`baseline_x3_0927`), MS MARCO, the four BEIR corpora
  and Wiki6M (`seeds_pacimg_1103/imgquery`) at 192 and 768, AToMiC at 192 (`atomic_run`), MIRACL at 192
  (`experiments/miracl/results/base/ad`). At most 0.26 / 0.28 -> arms `exact_s*` against `priv_s*` in
  `results/pacmann_exact_1119/quality/<corpus>/ARMS.json`, and the two cross-modal files named in variant E.
`tools/tables/table_baselines_new.py`, `table_baselines_768.py` and `tools/claims/baselines_text.py` recompute all of
them. The InsPIRe cost rows of PACMANN (Table 4, Tables S18, S20, S21) are in `experiments/pir_cost_same_backend`.

## Variants

| Variant | Encoder | Dimension | Delivery | Binary | Runs (walk seeds) | Cross-encoder | Paper items |
|---|---|---|---|---|---|---|---|
| R. Released | TAS-B `sentence-transformers/msmarco-distilbert-base-tas-b` rev `b12d9352e776979147078a8975a4885042984fd1` | PCA-192 (centered PCA over all document vectors, `prepare_ann_inputs.py`) | **released batching**: at most len(idx)/16 = 6 records per partition and batch; the rest are never issued and come back as zero records | `bin/pacmann` | NQ 1, 2, 3; MS MARCO, HotpotQA, FEVER, Climate-FEVER, DBpedia 1, 2, 3; MIRACL in `experiments/miracl` | own ranking (the ARMS files also hold + CE) | Table 3, block "Released", row "PACMANN"; C.4 recovery rates and MRR@10 24.70; C.4 0.080 s |
| D. DenseOn, released batching | `lightonai/DenseOn` snapshot `cb9947ebccb33862d24e3c7ca2edb25e51acd887` (ENCORE's vectors) | PCA-192 (centered PCA over all document vectors, `prepare_pacmann_pca192.py`) | **released batching** | `bin/pacmann` | NQ 1 (2026-09-23) | own and + CE (`quality/SUMMARY.json`) | Section 6.3 and C.4: 71.92%, 552,377 of 768,000; C.4 0.0846 s |
| C. Corrected Piano client | DenseOn | PCA-192 and 768 (no reduction) | **corrected client**: every requested record is issued; the Piano client then loses 0.07-0.72% of them (sub-query errors) | `pacmann_fixed` | NQ 1, 2, 3 (attempt 1); MS MARCO, HotpotQA, FEVER, Climate-FEVER, DBpedia 1, 2, 3; delivery counters of Wiki6M (192, 768) and AToMiC (192); MIRACL (192) in `experiments/miracl` | own and + CE | Table S12 rows "PACMANN 768" and its "+ CE" row (quality, NQ MiB and GiB); C.4 "768,000 issued"; C.7 0.07-0.72%; the 192 runs are the controls of variant E |
| E. Every record delivered | DenseOn | PCA-192 | **every requested record delivered**: the same binary with `-nonprivate`, which reads each record directly (no PIR); same graphs, queries and walk seeds as C | `pacmann_fixed -nonprivate` | seven text workloads 1, 2, 3 (Wiki6M and AToMiC ran too, `out/{wiki6m,atomic}.json`; their scores are in `experiments/wiki6m_infoseek` and `experiments/atomic`) | own and + CE | Table 3, block "Our adaptations", the PACMANN row and its "+ CE" row; C.7 "at most 0.26 / 0.28" |

Released NQ seed 1 is the run of 2026-09-17: in the run folder of `results/released_saq1img_1103/released/`,
`pacmann_s1/rankings.txt` was a link to `results/followup_0917/baselines/results/pacmann_nq/rankings.txt`
(`src/released_saq1img_1103/src/run.sh`). The first
corrected runs of 2026-09-24 (`results/pacmann_recovery_0924/results/{fixed192,fixed768,nonpriv192,nonpriv768}`, seed
1) and the diagnosis run (`diag/out192`, 40 queries) are kept as the record of the correction; the paper's numbers use
the later three-seed runs.

Common walk parameters (every run): degree-32 graph, `-m 32 -k 100 -step 20 -parallel 3 -rtt 0`, `-seed` = walk seed
(the released NQ run of 2026-09-17 passes none; its report shows the default, 1). Queries: the 400 selected queries of
each BEIR corpus and MS MARCO (`data/queries/beir_<corpus>_selected400.json`), the 799 MIRACL dev queries. Graph: one
per corpus, dimension and encoder, built once by PACMANN's NGT-based builder (`graph_build.go`, NGT commit
`17d2828dc8b9b161a0fa647ffd6ca516b74281b1` from `BUILD_DEPENDENCIES.json`, `PACMANN_GRAPH_THREADS=16`) and shared by
all walk seeds; variants C and E use the same graphs. The cross-encoder is `cross-encoder/ettin-reranker-17m-v1`
(snapshot `9e4aa35321a6dd1a43ca313f500c4b4f7cfb5cc6`) on the first 32 results, first 2,048 bytes of each text.

The three kinds of loss, which the paper keeps apart:
1. Released batching (variants R, D): records beyond six per partition and batch are not issued at all. Share of
   requested records obtained: NQ 68.38% (TAS-B), DenseOn NQ 71.92%; MS MARCO 80.99, HotpotQA 78.23, FEVER 57.58,
   Climate-FEVER 57.50, DBpedia 60.02% (TAS-B), so 19.0 to 42.5% of the requested records do not arrive.
2. Corrected client (variant C): all requested records are issued (`requested_slots` = `real_issued`, `out_missing` 0).
3. Piano sub-query errors (variant C only): of the issued sub-queries, 0.07 to 0.72% fail inside Piano ("no hit hint in
   the primary hint table", "too many queries in chunk"), and those records do not come back: PACMANN's own success
   counter equals the issued records minus these errors (NQ seed 1: 768,000 - 1,194 = 766,806, `run.log` and `diag.json`).
Variant E has none of the three.

## Inputs

- PACMANN: https://github.com/wuwuz/Pacmann.git, commit `ac59599146e24dce6b75ddcff26ea3389bd36798`
  (`results/followup_0917/baselines/SOURCES.json`), checked out as the work tree `work/pacmann`. `cpu_job.py` (stage
  build) copies two of our files into it: `graph_build.go` (graph-building entry point, 192 dimensions; the
  768-dimensional copy replaces 192 by 768, `src/efficient_followup_0917/baseline_campaign.py`) and
  `matched_pacmann_test.go` (a gate that checks 32 private records byte for byte). Before building, `cpu_job.py`
  asserts that the tree's `graphann/build_graph.go` reads the graph-build thread count from `PACMANN_GRAPH_THREADS`;
  where that line comes from (upstream or an earlier local edit) is not recorded. sha256 of the three files the
  correction touches, as compiled into `bin/pacmann`: `pianopir/batch-pir.go`
  `a13f17597ec23c72466a3290b5b112a2ee8d034d2597a12a22058a046dd7f07a`, `pianopir/pir.go`
  `189833f646fe7ace6dfd90b7112856e178797b0d912e4868db4d03822326d8e2`, `private-search.go`
  `c67f22466f5e2f957b155f16be6e61c19cd4a1b12a29b89fccd4308232f87e9d`
  (`src/baseline_x3_0927/pacmann/SOURCE_SHA256.txt`). The `-seed` flag is in this `private-search.go`; none of the
  patches adds it.
- Embeddings: TAS-B encodings by `src/followup_0917/baselines/source_v3/encode_tasb.py` (NQ) and
  `src/released_beir5_1103/src/encode_tasb_beir.py` (five corpora), the same ones Tiptoe uses
  (`experiments/baselines_tiptoe`; one preparation script writes both systems' inputs); ENCORE's DenseOn vectors.

### Which source is compiled into which binary

| Binary (sha256) | Source | Build command as recorded |
|---|---|---|
| `bin/pacmann` `58dc515afcf0867c00963b9b940190a8a17eea77b7fa3ba106baf316c979ac3b` (`results/followup_0917/baselines/BUILD_VERIFIED.json`) | the work tree above; no patch of this folder | `go build -o bin/pacmann private-search.go` in `work/pacmann` (`jobs/build/COMMANDS.json`), with `CGO_CXXFLAGS`, `CGO_CFLAGS`, `CGO_LDFLAGS` pointing at the SEAL and NGT builds installed in the run's prefix (`cpu_job.py`) |
| `bin/pacmann_graph` `c6a0791df95bdd6cc09ec6f28fc6c4e2b1754a4723c37f39adfe75747828f924` | same tree | `go build -o bin/pacmann_graph graph_build.go`; builds the graphs of variant R (NQ, five corpora, MIRACL) |
| `pacmann_pca192_0923/pacmann_graph` (sha256 not recorded) | a copy of the same tree (`run_pacmann_pca192.sh`) | `go build -o pacmann_graph graph_build.go`; builds the DenseOn PCA-192 graphs (NQ, MS MARCO, four BEIR corpora, Wiki6M, MIRACL) |
| `efficient_followup_0917/baselines_v3/pacmann_graph` (sha256 not recorded) | a copy of the same tree with 192 replaced by 768 in `graph_build.go` (`baseline_campaign.py`) | `go build -o pacmann_graph graph_build.go`; builds the 768-dimensional graphs |
| `bin/pacmann_gate.test` `1945562b22a29acd55f060c49b8b12c5d6f03da41e53d7a88539e99471797162` | same tree | `go test -c -o bin/pacmann_gate.test private-search.go matched_pacmann_test.go` |
| `pacmann_fixed` `17f9635961e9cb2d98b28ecb44f4e8fcfab7998416badeed5c1599633c7de0ea` (`results/pacmann_recovery_0924/HASHES.txt`; the copy `bin/pacmann_fixed` in `results/baseline_x3_0927/HASHES.txt` has the same sha256) | the work tree with `patch/series/1_cpu_accounting.diff`, `2_delivery_counters.diff` and `3_batching_allowance.diff` applied in order | `src/pacmann_recovery_0924/build.sh <tree> <out>`: `go build -o <out> private-search.go` with the Go caches and cgo flags of the 2026-09-17 build |

Every run of variants C and E uses `pacmann_fixed`; every run of variants R and D uses `bin/pacmann`. The series
reproduces the as-run files exactly (sha256 checked against `SOURCE_SHA256.txt`: `batch-pir.go` `5bdc778a...`,
`pir.go` `45a89a69...`, `private-search.go` `5427317b...`, `diag.go` `fa0da990...`, `cpuacct.go` `23b52cd4...`). Only
step 3 changes what the client fetches; steps 1 and 2 add CPU-time and delivery counters that are written to the files
named by `PACMANN_CPU_REPORT` and `PACMANN_DIAG_REPORT`. `patch/batching_allowance_only.diff` is the functional change
alone against the unmodified `batch-pir.go` (the output of the as-run `patch_fix.py` on that file); it is provided to
read the change, and no binary behind a number of the paper was built from it alone. The as-run patch scripts are
`src/baseline_cpu_0924/src/patch_pacmann.py` with `cpuacct.go`, `src/pacmann_recovery_0924/diag/patch_diag.py` with
`diag.go`, and `src/pacmann_recovery_0924/patch_fix.py`; the run's own diff of the unmodified against the corrected
tree is `src/baseline_x3_0927/pacmann/DIFF_pristine_vs_fixed.txt`.

The correction (step 3): `SimpleBatchPianoPIR.Query` splits a batch of `len(idx)` = 96 indices over 16 partitions that
are contiguous id ranges; released, each partition issues `len(idx)/16` = 6 sub-queries and the indices beyond are
zero-filled without an error. Graph neighbours cluster in id space, so real batches overflow
(`results/pacmann_recovery_0924/diag/clustercheck.txt`, `capsize.txt`). The correction sets the allowance to
`len(idx)`: every partition issues 96 sub-queries, real or dummy, so every index is issued and the number of
sub-queries per partition stays independent of the indices. The epoch budget is still charged `len(idx)/16` per
partition and batch, so the hint refresh cadence equals the released one. A dummy sub-query sends a random offset set
to the server and returns a zero record (`PianoPIRClient.Query` with `realQuery` false).

## How it ran

1. Released NQ, seed 1 (2026-09-17): `src/followup_0917/baselines/source_v13/cpu_job.py` stages build, prepare_nq
   (`prepare_ann_inputs.py`), pacmann_graph_nq, crypto_smoke (`bin/pacmann_gate.test -test.run ^TestMatchedPrivateRecordGate$`),
   pacmann_nq (`bin/pacmann -n 2681468 -d 192 -m 32 -k 100 -q 400 -input ... -query ... -output ... -report ... -step 20 -parallel 3 -rtt 0`,
   `jobs/pacmann_nq/COMMANDS.json`), then `collect_quality.py`. The timed run: one Go thread (`GOMAXPROCS=1`, `cpu_job.py`).
2. DenseOn PCA-192 with the released batching (2026-09-23): `src/pacmann_pca192_0923/run_pacmann_pca192.sh`
   (prepare, graph with 16 threads, `bin/pacmann` on cores 24-31 with `GOMAXPROCS=8`), `score_pacmann_pca192.py`.
3. Diagnosis and correction (2026-09-24): `patch_diag.py` + `build.sh` (counting build), `rundiag.sh` (40 queries),
   `clustercheck.py`, `capsize.py`; `patch_fix.py` + `build.sh` (`pacmann_fixed`), `smoke.sh`, `run_full.sh` (seed 1:
   192, 768, and both with `-nonprivate`), `score_all.sh` (`score_arms.py`).
4. Corrected client, three walk seeds on NQ (2026-09-27): `src/baseline_x3_0927/runner_v3.py` runs one unit at a time,
   each pinned with `taskset` to 8 cores (`GOMAXPROCS=8`) and started once the watcher showed less than 0.5 cores of
   foreign load on that socket for 30 s (or, after the unit's maximum wait, anyway, logged `forced`); a unit whose
   socket saw more than one core of foreign load during the run is kept and queued again as the next attempt. The
   quality runs are attempt 1 (`quality/ARMS_INPUTS.txt`); commands in `COMMAND.json`; scored by
   `quality/score_all_x3.sh` (`score_x3.py`).
5. Corrected client on MS MARCO and four BEIR corpora (2026-11-03): `src/msmarco_baselines_1103/run.sh`,
   `src/beir4_baselines_1103/run_beir4.sh` (`prep_pacmann192.py`, `prep_pacmann768.py`, graph, the three seeds at once
   on 8 cores each, `PACMANN_DIAG_REPORT` and `PACMANN_CPU_REPORT` set), scored by each corpus's `score_x3.py`.
6. Released five corpora (2026-11-03): `src/released_beir5_1103/src/run_beir5.sh` (`bin/pacmann_graph`, `bin/pacmann`,
   seeds 1-3 at once on 8 cores each); released NQ seeds 2 and 3: `src/released_saq1img_1103/src/run.sh`.
7. Every record delivered (2026-11-19): `src/pacmann_exact_1119/src/run_exact.sh` (started by `start.sh`; it waits for
   another measurement to finish first): per workload the same graph and query file as variant C,
   `pacmann_fixed ... -seed s -nonprivate` for s = 1, 2, 3 at once on 8 cores each, then `diff_rankings.py` against the
   variant C rankings of the same seed (`out/<workload>.json`). Document vectors that earlier drivers had deleted
   (HotpotQA, FEVER, Climate-FEVER, DBpedia, MS MARCO, Wiki6M) were regenerated by the original preparation script;
   its query and PCA files compared byte-identical (`cmp`) to the stored ones (`"regenerated_inputs": "identical"` in
   `out/<workload>.json`, `logs/pacmann_exact_1119/logs/driver.log`). `score_exact.sh` scored variant E (`exact_s*`) and
   the variant C rankings again (`priv_s*`) in one process per corpus.

Hardware: the 2026-09-17 runs ran on the server described by
`experiments/baselines_tiptoe/results/followup_0917/baselines/RESOURCES.json` (64 physical cores, 128 hardware threads,
503 GB of RAM); the later runs use the binaries and inputs under the same root. No time measured in steps 3 to 7 is
used by the paper items above.

## Outputs

- `quality/ARMS.json` (score_x3.py; the format is described in `experiments/baselines_tiptoe/README.md`). In
  `pacmann_exact_1119` each corpus file has arms `exact_s1..3` (variant E) and `priv_s1..3` (variant C, rescored).
- `rankings.txt`: one line per query, the top 100 row indices of the walk.
- `cost_report.txt`: PACMANN's report: storage (MB, = MiB of client hints), offline communication per query (KB,
  amortized hint streaming), online communication per query (KB), average computation time per query (s), seed. For
  variant C the online field still counts two sub-queries per partition (1,920 per search) and is not the corrected
  client's traffic (30,720 sub-queries per search, `diag.json`); the cost tables recount it from `diag.json`.
- `diag.json` (variant C and the diagnosis): `calls` (batches), `requested_slots`, `real_issued`, `dummy_issued`,
  `out_served`, `out_missing`, `overflow_slots`, `cap_per_partition`, `max_partition_load`, `distinct_idx`, `err_*`
  (outcome of every sub-query, real or dummy: none, no_hint, chunk, exceed_max, range, other), load histograms.
- `run.log` (in `logs/`): PACMANN's log; its last lines give "Total query number" (records requested) and "Successful
  query number" (records whose returned neighbour list equals the graph's). With `-nonprivate` the second counter is 0
  by construction: that path returns the records directly and does not count.
- `COMMAND.json`, `time_v.txt` (variant C on NQ): command line and `/usr/bin/time -v` of each run.
- `pacmann_exact_1119/out/<workload>.json`: per seed, how many queries differ between variants E and C in the first 10,
  32 and 100 results, and short lists of either.
- `pacmann_pca192_0923/quality/SUMMARY.json`, `per_query_ce17m.json`: variant D scored; `inputs/COMPLETE.json`: PCA
  inputs (variance kept 0.66).
- `pacmann_recovery_0924/diag/{capsize,clustercheck}.txt`: placement arithmetic over the NQ graph;
  `diag/out192/diag.json`: the released allowance on 40 queries (76,800 records requested, 26,044 never issued,
  22,036 = 28.69% missing from the output).

## Checks made during the run

- `matched_pacmann_test.go` (2026-09-17): "Verified 32 exact private records including vector bytes and graph
  neighbors" (`logs/followup_0917/baselines/jobs/crypto_smoke/00.log`).
- Variant C: the `diag.json` of every run has `requested_slots` = `real_issued` = `out_served`, `out_missing` 0, and real
  + dummy sub-queries = calls x 16 x 96 (re-checked for the release over the 48 runs above and the corrected runs of
  2026-09-24, `results/pacmann_recovery_0924/fixed/smoke192`, `results/pacmann_recovery_0924/results/fixed192`,
  `results/pacmann_recovery_0924/results/fixed768`).
- Variant E against C (`out/<workload>.json`): no short lists in either; the ranked top 32 differ for 12 to 40 of the
  400 queries per seed (MIRACL: 47 to 62 of 799). The rescoring of the variant C rankings (`priv_s*`) equals their
  earlier scores (own nDCG@10, Crecall@32, + CE nDCG@10, to six decimals) on all seven text workloads.
- The three-seed scorers (`score_x3.py` and its copies per corpus) assert that the cross-encoder has 16,797,440
  parameters, the count with its trained head (their comment: 16,863,489 with a randomly initialized head). The first
  scorers of steps 2 and 3 (`score_pacmann_pca192.py`, `score_arms.py`) do not assert it; no number of the paper
  comes from their scores.

## Known limits

- The 768-dimensional rows of Table S12 are variant C (Piano client) and were not rerun with every record delivered.
- The NQ cost columns of Table S12 are arithmetic over measured parts (sub-queries counted in `diag.json` times bytes per
  sub-query, amortized offline traffic from the report, document rounds measured separately), not a measured search.
- Released NQ seed 1 ran with one Go thread and the DenseOn run with eight; their per-search times are not comparable
  with each other or with the InsPIRe cost rows.
- Variant E is an idealization of PACMANN with a PIR that never fails; it does not run any PIR.
- The work tree's difference from a fresh checkout of the upstream commit is recorded only through the three file
  hashes above and the `cpu_job.py` assertion.

## Not included

Embeddings, fvecs inputs, graphs (`*_graph.npy`), NGT indexes, `cpu_report.json` files (CPU accounting, used by the cost
experiments from their own copies), attempt-2 timing reruns of step 4, the queue and watcher records of step 4, all
binaries and the PACMANN, NGT and Go module trees. Inputs and graphs are regenerable with the scripts in `src/`.

## Working tree against upstream (checked after the runs)

- `diff -rq` of the built PACMANN working tree against the upstream checkout at `ac59599146e24dce6b75ddcff26ea3389bd36798`
  reports only two added files, `graph_build.go` and `matched_pacmann_test.go` (both in `src/`); no upstream file was
  changed in that tree. The batching correction was applied later in a separate tree (`patch/`).
- sha256 of binaries not recorded by their runs: `pacmann_graph` of the PCA-192 run `629714c9749fc1c1e501d5951419498d3f92b66d0eea9adc835cd8b4f1ce19af`,
  `pacmann_graph` of the 768-dimensional runs `853f80c859667634b831f8a6c749ed5e368eee4332e0a26978e5f318db461c14`,
  the counting build `pacmann_diag` `5a237ca0dbcdb57d802482998a7c5bab396e27f6727acba62e49ed883842d014`.
- Go toolchain: `go1.22.5` (see `experiments/baselines_tiptoe/README.md`).
