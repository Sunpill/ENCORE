# On-CPU server time, client time and client storage on NQ (series D)

## What this is
The measurements of 2026-09-24 to 2026-09-28 that state ENCORE's NQ search cost as on-CPU seconds rather than
wall-clock timers, the client's own PIR time, PACMANN on its own Piano server, and what the NQ client stores. They
are separate from Table 7 (series B, `experiments/pir_buckets_nq`) and from the per-bucket table of Table 4 (series
A, `experiments/pir_cost_same_backend`); each sentence below names the series it comes from.

| part | date | what |
|---|---|---|
| `parallel_setup` | 2026-09-25 | step 1: rebuild of the NQ records and directories, timed and hash-checked; step 2: setup of k = 1, 8, 16 buckets at once (aggregates only) and a control of the September harness; step 3: online answers of k = 1, 8, 16 buckets at once; step 4: retained server state of one bucket; step 5: the client of one search |
| `baseline_cpu` | 2026-09-24 | per-search on-CPU seconds of Tiptoe, PACMANN and ENCORE on one allocation of eight cores |
| `baseline_x3` | 2026-09-27/28 | ENCORE's client per search, keys generated with or ahead of the query; PACMANN on Piano with the corrected batching, three seeds |
| `client_storage` | 2026-09-17 | the files an NQ client keeps |

## Paper items
- Supplement C.7, "1.062 core-seconds per cluster bucket and 0.432 per text bucket, so a search requires about 225
  server core-seconds" -> `results/parallel_setup/step3/ANALYSIS.json` (`step3/{cluster,text}_online_k1`,
  `per_trial.server_cpu_s.mean`); `tools/claims/cost.py` id `c7-cpu-225`. The same supplement's "against 225 in the
  earlier run above" refers to this run; its 232 is series A.
- Section 6.5, "the server column is about one core-second per cluster bucket" -> same file (1.062 core-s of CPU
  per answer against 1.056 s of answer time); id `sec6.5-cluster-one-core-second`.
- Section 6.5, "its latency is at least 1.53 s" -> `results/parallel_setup/step3/<wave>/job00_b000/SERVER.json`
  (`slowest_single_answer_s` in `ANALYSIS.json`); id `sec6.5-latency-bound`.
- Section 6.5, "The client spends 5.17 s on four cores, or 1.24 s when its keys are generated ahead of the query" ->
  `results/baseline_x3/courier/runs/{cluster_a2,text_a1}/BATCH.json`; id `sec6.5-client-wall`.
- Section 6.5, "As designed on Piano, PACMANN spends 0.59" -> `results/baseline_x3/pacmann/runs/pac192_s1_a1`,
  `pac192_s2_a2`, `pac192_s3_a2` (`cpu_report.json`); id `sec6.5-pacmann-piano`.
- Section 6.5, "568 and 64 MiB of model weights", "about 45 MiB of public metadata ... 12 MiB of centroids, a 30.05
  MiB directory and 2.25 MiB of rotation" (also Supplement C.4), "678 MiB in all" ->
  `results/client_storage/PERSISTENT_INVENTORY.json`, `results/parallel_setup/step1/records/RECORDS.json`; ids
  `sec6.5-model-weights`, `sec6.5-public-metadata`, `sec6.5-client-total`. Section 1's "0.04 to 0.41 GiB of public
  metadata" scales `RECORDS.json` (id `sec1-public-metadata`, `tools/tables/table_comm_select.py`).
- Not a paper item, but quoted in the README of `experiments/pir_buckets_nq`: the 0.2 s memory polling of the
  September harness lengthens the cluster bucket's offline time by 9.7% -> `results/parallel_setup/step2_control/CONTROL.json`.

## Variants
- Buckets: the NQ SAQ2 cluster bucket at p = 128 (cap 88 records x 239,612 B, dim0 2,048) and the text bucket at
  R = 32 (cap 164,995 x 2,048 B, dim0 16,384), always padded to the public capacity, so every bucket of a stage has
  the shape of its fullest one. `parallel_setup` uses bucket 0 of each stage for k = 1 (59 and 163,194 real records)
  and buckets 0, 12, ..., 180 (cluster) or 0, 3, ..., 45 (text) for k = 8, 16; `baseline_cpu` uses the fullest
  cluster bucket (157, 88 records) and the fullest text bucket.
- Step 3: k = 1, 8 and 16 buckets answered at the same time, 30 distinct targets x 3 passes after one warmup
  request per bucket (91 requests). The paper uses k = 1 only.
- Step 5 and `baseline_x3/courier`: one client process generates all 192 (cluster) or 48 (text) bucket requests of a
  stage, sends them to four servers holding real padded buckets, and decodes all answers; rounds alternate one and
  four client threads and two modes: `rel` (the released order: keys generated with the query) and `pre` (keys
  generated before the query is known).
- `baseline_x3/pacmann`: PACMANN PCA-192 and 768 with the corrected batching (`src/baseline_x3/pacmann/DIFF_pristine_vs_fixed.txt`:
  every partition may issue `len(idx)` sub-queries, so no requested record is dropped), seeds 1, 2, 3, attempts
  `a1`, `a2`; the paper uses the PCA-192 attempts whose 400 searches all passed the quiet gate.

## Inputs
- The actor binary (sha256 6e6010ab...) of `experiments/inspire_driver`; its probe and `pre` copies for step 4,
  step 5 and `baseline_x3/courier` (sha256 17e87a72... for the `pre` client), described there.
- `src/helpers/`: identical copies of `warm_minimal.py`, `memory_monitor.py`, `run_inspire_nq_batch.py` (with
  `build_directory`) and `pbc_layout_audit.py`.
- The published NQ stores (cluster store sha256 2bf13bfa..., text store 062a44cb...) and their export inputs;
  PACMANN's patched Go source and inputs (`experiments/baselines_pacmann`); not included.
- `src/selected_cost_0916/`: the sources of the run of 2026-09-16 that exported those stores
  (`export_courier_stores.py`), built the client's scorer of returned SAQ clusters (`build_scorer.py`,
  `score_returned_saq.cpp`) and replayed three queries per configuration through the PIR client
  (`run_selected_cost.py` and the files it imports). Later scripts name this folder
  `/encore/runs/eval_0916/selected_cost_source_1789488494` and the run's outputs (stores, scorer binary)
  `/encore/runs/eval_0916/selected_cost_run_1789488494`; `src/parallel_setup/records.py` imports `export_clusters`
  from it unchanged, and step 1 rebuilt every store bit-identically. The three records that `run_selected_cost.py`
  reads next to its sources (`BASELINE_LAUNCH.json`, `DEPENDENCIES.json`, `SOURCE_MANIFEST.json`) and the outputs of
  that run are not included.

## How it ran
Machine: 2 x Intel Xeon Gold 6448H (64 physical / 128 logical cores, SMT sibling of core c is c + 64), 503.48 GiB
(`experiments/pir_buckets_nq/results/machine/RESOURCES.json`); no GPU in any timed part.
1. `parallel_setup` (`src/parallel_setup/`): `records.py` (step 1) rebuilt the NQ cluster and text records and the
   two PBC directories with the published code and compared every store by sha256 with the published one.
   `run_waves.py PLAN.json OUT` with `step2_plan.json` and `step3_plan.json` ran `wave.py` per configuration: k jobs,
   job j's server on its own four physical cores (k = 1: cores 24-27) with memory bound to that socket, its client on
   the SMT siblings of those cores (k = 1: 88-91), four RAYON/OMP threads each, one server and one client process per
   bucket over a Unix socket, a barrier so that no client starts before every server of the wave is READY; a wave
   whose foreign CPU load exceeded 0.25 cores on average or 1 core in any 5 s scan was marked contaminated and re-run
   (`cluster_online_k1_rep0` was, and `cluster_online_k1_rep0_retry1` is used). `control_published_harness.py` ran
   the unchanged September harness on cluster bucket 0 with its 0.2 s polling (`published`) and without (`nopoll`),
   three runs each, the first discarded. `memprobe.py` (step 4) measured the structural bytes of one preprocessed
   cluster and text bucket. `client_batch.py` (step 5) ran the client of one search. `analyze_waves.py`,
   `analyze_client.py` and `derive_v2.py` wrote the `ANALYSIS.json` files and `DERIVED.json`.
2. `baseline_cpu` (`src/baseline_cpu/measure.sh`): every system on the eight physical cores 24-31, one after the
   other: Tiptoe and PACMANN as single processes with `GOMAXPROCS=8`; ENCORE (`ours_cpu.py`) with server 24-27 and
   client 28-31, four threads each, one warmup and 30 measured requests per bucket. `analyze.py` and `derive.py`
   wrote `SUMMARY.json` and `FINAL.json`.
3. `baseline_x3` (`src/baseline_x3/runner_v3.py`): one timed unit at a time behind a quiet gate (`watch.py` sampled
   the foreign load per socket; a unit started only when every sample of the last 30 s showed less than 0.5 foreign
   cores on its socket, or after an hour of waiting, and was judged clean afterwards if the foreign load on its
   socket stayed at or below 1 core in every sample of its timed window; `contamination_report.py`). ENCORE client: `courier/client_batch.py`
   with the client on cores 28-31 and the four servers on cores 32-47; 14 rounds per stage (`rel`/`pre` x 1/4 threads),
   the first round of each combination discarded. PACMANN: the fixed binary on cores 24-31, `GOMAXPROCS=8`,
   `-q 400`, with `PACMANN_CPU_REPORT` and `PACMANN_DIAG_REPORT`; `pacmann/query_level_gate.py` and
   `aggregate_timing_clean.py` wrote `QUERY_GATE_all.json` and `TIMING_CLEAN.json`.

## Outputs
- `results/parallel_setup/step3/ANALYSIS.json`: per stage and k: `per_trial` statistics (n = 90 x k) of
  `answer_s` (= `server_request_deserialize_s` + `server_evaluate_and_response_encode_s` + `server_response_write_s`,
  driver timers), `server_cpu_s`, `warm_single_bucket_wall_s`, the client timers; `slowest_single_answer_s`,
  `slowest_bucket_mean_answer_s`, `whole_process_cpu_per_trial_s`, parity counts, peak memory of the wave.
  `step3/<wave>/FAST_TRACE.json`: the 50 ms trace of the server's cumulative on-CPU nanoseconds;
  `job00_b000/{PLAN,READY,SERVER,VERIFIED}.json`: the k = 1 jobs (commands with cores, per-request timers, parity).
- `results/parallel_setup/step2_control/CONTROL.json` and `<variant>_rep<k>/`: setup times (`matrix_s`, `context_s`,
  `offline_s`, `total_setup_s`) and ready memory of the control runs.
- `results/parallel_setup/step4/MEMPROBE_ALL.json`, `step5/{cluster,text}/` (`BATCH.json`: per round the wall and
  process CPU of key generation, request generation, decoding; `PLAN.json`, `RESULT.json`, `client.log`),
  `step5/ANALYSIS.json`, `DERIVED.json` (setup aggregates of step 2, online, retained state, client),
  `step1/records/RECORDS.json` (store and directory sizes and hashes, public client state bytes),
  `results/parallel_setup/logs/`.
- `results/baseline_cpu/FINAL.json`, `SUMMARY.json`, `ours/` (per-bucket plans and the per-request CPU records).
- `results/baseline_x3/courier/runs/{cluster_a2,text_a1}/` (`BATCH.json`, `PLAN.json`, `RESULT.json`, `client.log`),
  `COURIER_PRE_*.json` (per-search sums), `DELETED_TRIAL_FILES_MANIFEST.json` (hashes of the per-request dumps deleted
  after verification).
- `results/baseline_x3/pacmann/runs/<run>/` (`cpu_report.json`: per search `cpu_server_s`, `cpu_client_s`, wall;
  `cost_report.txt`, `diag.json`, `COMMAND.json`, `time_v.txt`), `QUERY_GATE_all.json`, `TIMING_CLEAN.json`.
- `results/client_storage/PERSISTENT_INVENTORY.json`: model files (bytes per file), public files, directory sizes.

### What the paper's numbers are
- Server core-seconds (step 3): per request, the server process's on-CPU time summed over its threads
  (`/proc/<pid>/task/*/schedstat`), sampled every 50 ms and interpolated at the request boundaries (the mtimes of
  the client's per-request output files). 1.062 and 0.432 are the means over 90 requests of bucket 0 at k = 1;
  225 = 192 x 1.062 + 48 x 0.432. The 2026-09-24 run (`baseline_cpu`, 10 ms sampling, 30 requests of the fullest
  buckets) gave 1.0626 and 0.4409, 225.18 per search.
- 1.53 s: the slowest of the 90 measured cluster answers (1.0913 s) plus the slowest of the 90 text answers
  (0.4408 s) at k = 1, answer = deserialization + evaluation and encoding + response write. It is arithmetic under
  the assumption of 240 uncontended workers, not a measured search; at k = 16 the same sum is 1.99 s.
- 5.17 s and 1.24 s: per stage, the wall time to generate all its requests plus the wall time to decode all its
  answers on four threads, mean over the measured rounds (`rel`: rounds 7 and 13; `pre`: rounds 5, 9 and 11),
  cluster + text. Not included: server time, transport, the SAQ ranking between the stages and the one-time public
  context (4.91 and 4.94 s in the two stage processes). In `pre`, the key generation (3.82 s per search on four
  threads, cluster + text) happens before the query is known. Step 5 of 2026-09-25 measured the same quantity in the
  released order as 5.07 s (`step5/ANALYSIS.json`); it is not used.
- 0.59: PACMANN PCA-192 on Piano, server CPU per search = `CLOCK_PROCESS_CPUTIME_ID` around `PianoPIRServer.PrivateQuery`,
  summed over the search, mean of 400 searches, mean of the three clean runs (0.5900, 0.5833, 0.5895). The K = 10
  document round is not included.
- Client storage: `model.safetensors` of DenseOn (596,070,136 B = 568.46 MiB, printed as 569) and of the
  cross-encoder (67,193,928 B = 64.08 MiB); public metadata = FP32 centroids (12,582,912 B) + the R = 32 directory
  (31,511,424 B) + the cluster directory + the rotation (2,359,296 B) + SAQ2 parameters (691,404 B) = 45.01 MiB;
  total 677.55 MiB.

## Checks made during the run
- Every request of every wave, control and client round passed full response field parity and recovered byte
  parity (`parity_pass`, `RESULT.json` status PASS).
- `records.py`: every rebuilt store and directory is identical (sha256) to the published one.
- Waves and units with foreign load above the thresholds were marked and re-run; only clean ones are used.

## Known limits
- Step 3 and the control are single waves; the per-request CPU values exist only in `ANALYSIS.json`, since the
  per-request output files (whose mtimes delimit the requests) were deleted after verification on the server.
- In step 3 the client ran on the SMT siblings of the server's cores; client and server alternate, but the
  client-side timers of step 3 are not used.
- `baseline_cpu/FINAL.json` measured PACMANN before the batching correction (0.033 server core-s per search, with
  72% of the requested records recovered); the paper uses `baseline_x3/pacmann`. Its Tiptoe row ran with `GOMAXPROCS=8` (15.33 core-s);
  the paper's Tiptoe numbers are the one-core phase of `experiments/tiptoe_first_stage_cost`.
- The four-core client figures exclude everything outside the PIR client; the non-PIR client components (0.906 s)
  are series B (`experiments/pir_buckets_nq`).

## Not included
The step 2 wave directories, `WAVE.json` and environment snapshots of every wave (they list processes and accounts
of other users of the machine), the contaminated wave `cluster_online_k1_rep0`, the k = 8 and 16 job directories, the
watcher traces, unit queue and contamination reports of `baseline_x3`, `PACMANN_RUNS_all.json`, the aborted PACMANN
attempt, the environment log of `baseline_cpu`, the Tiptoe and quality parts of `baseline_x3`, the per-request
dumps (deleted on the server; hashes in `DELETED_TRIAL_FILES_MANIFEST.json`), the record stores.
