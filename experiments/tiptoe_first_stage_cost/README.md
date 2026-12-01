# Tiptoe's own first stage: per-search server time and messages

## What this is
Tiptoe keeps its own scheme in the cost comparison (Table 4): its first stage (hint-token exchange and ranking over
SimplePIR) is measured per search, and its rows add the K = 10 document round on InsPIRe measured in
`experiments/pir_cost_same_backend`. This folder holds the per-query measurements of that first stage on NQ (run of
2026-09-27) and on MS MARCO and MIRACL (run of 2026-11-19), all with the same test binary and the same one-core
phase, and the script that combined them with the document rounds.

## Paper items
- Table 4, Tiptoe row: MiB = mean(`token_up_mib + token_down_mib + online_up_mib + online_down_mib`) + the K = 10 round;
  core-s = mean(`cpu_server_hint_token_s`) + mean(`cpu_server_ranking_s`) + the K = 10 round's server core-s ->
  `results/nq_0927/run1/phase_002.jsonl`, `results/msmarco/phase_000.jsonl`, `results/miracl/phase_000.jsonl`;
  `tools/tables/table_swap_cost.py`.
- Table 8, Tiptoe first stage (40.79, 40.98) -> the same files; `tools/tables/table_download.py`.
- Table S17, MIRACL Tiptoe cells (61.31, 79.80) -> `results/miracl/phase_000.jsonl`; `tools/tables/table_comm_select.py`.
- Section 6.5, "Tiptoe, on its own scheme, 0.12 online plus 10.72 of query-independent hint work" ->
  `results/nq_0927/run1/phase_002.jsonl`; `tools/claims/cost.py` id `sec6.5-tiptoe-nq`.
- Section 6.5, "its 1,098 MiB SimplePIR hint is server-side" -> `results/nq_0927/run1/READY.json`
  (`server_hint_serialized_mib`); id `sec6.5-tiptoe-hint`.
- Section 1, Tiptoe + CE share on MIRACL -> `results/miracl/phase_000.jsonl`; id `sec1-tiptoe-ce-share`.

## Variants
Tiptoe adaptation (our DenseOn embeddings, its PCA-192 transform, five-bit slots, one cluster probe, 20%
duplication): NQ 3,217,762 embeddings (DB 62,499 x 9,984), MS MARCO 10,610,182 embeddings and 4,224 clusters (DB
62,499 x 32,640), MIRACL 39,471,833 embeddings (DB 62,499 x 121,344) (`results/logs/<corpus>.log`,
`results/nq_0927/run1.log`). Phase `k1`: every thread of the process on core 56, `GOMAXPROCS=1`, one warmup query
(index 399 on NQ and MS MARCO, 798 on MIRACL) and 20 measured queries (indices 0 to 19). One run per corpus.

## Inputs
- Tiptoe (github.com/ahenzinger/tiptoe, commit ba7cae43ab8686328897aabd3b7f861622d8ac8a; underhood
  f053a81c63855e452fe0129302a6644b2d46d3ed; SEAL 206648d0e4634e5c61dcf9370676630268290b59; pinned in `third_party/`)
  with two added test files:
  `src/tiptoe_patch/search/protocol/matched_baseline_test.go` (sha256 80cb0d39...) and `scaling_baseline_test.go`
  (sha256 064bcd9a...), compiled as `tiptoe_scaling.test` (sha256 fdd89865..., built 2026-09-27 with `go test -c`).
- Inputs of the test (`MATCHED_INPUT`): NQ from the Tiptoe PCA-192 preparation of 2026-09-22
  (`experiments/baselines_tiptoe`); MS MARCO regenerated on 2026-11-19 by
  `experiments/baselines_tiptoe/src/msmarco_baselines_1103/src/prep_tiptoe.py --clusters 4224`
  (record: `results/inputs_msmarco/COMPLETE.json`); MIRACL from the MIRACL adaptation run (`experiments/miracl`).
- K = 10 and R = 32 document rounds: `experiments/pir_cost_same_backend`.

## How it ran
1. NQ (2026-09-27): `env GOMAXPROCS=8 MATCHED_INPUT=... MATCHED_OUTPUT=run1 SCALING_CTRL=ctrl1 MATCHED_DIMS=192
   MATCHED_BITS=5 numactl --membind=1 taskset -c 56-63 tiptoe_scaling.test -test.run '^TestScalingBaseline$'`, one
   database preprocessing (783.3 s), then 13 phase commands `ctrl1/cmd_000.json` ... `cmd_012.json` (cores and
   GOMAXPROCS per phase) and an exit command. Phase index 2 (`k1_a1`, core 56) is the one used here.
2. MS MARCO and MIRACL (2026-11-19): `src/tiptoe_cpu.sh` ran the same command for each corpus in turn (after the
   PACMANN walks of another job had finished, since both use socket 1) and sent the single phase command
   `{"name": "k1", "cpus": [56], "gomaxprocs": 1, ...}` (`results/ctrl_<corpus>/cmd_000.json`), then exit. A first
   launch at 03:46 stopped before the database was ready; the second launch (03:49) completed MS MARCO at 04:41 and
   MIRACL at 07:51 (`results/logs/driver.log`).
3. `src/tiptoe_rows.py` (workstation) wrote `results/TIPTOE_ROWS.json`. `src/tiptoe_server_time.py` prints the phase
   means. `src/analyze_tiptoe.py` aggregated the September phases.

## Outputs
- `results/<corpus>/phase_000.jsonl`, `results/nq_0927/run1/phase_<k>.jsonl`: one JSON line per query of a phase:
  `warmup`, `query_index`, `cpu_server_hint_token_s` and `cpu_server_ranking_s` (CLOCK_PROCESS_CPUTIME_ID of the
  whole process around the server's hint-token call and ranking call), `wall_server_*`, `cpu_client_token_prepare_s`,
  `cpu_client_token_apply_s`, `cpu_client_query_s`, `cpu_client_recover_rank_s` (and `wall_`), `token_up_mib`,
  `token_down_mib`, `online_up_mib`, `online_down_mib` (serialized message sizes), `scores` (top 100),
  `decrypted_scores_verified`, `all_threads_on_cpus`.
- `ack_<k>.json`, `done_<k>.json`: the phase command as received, thread-mask histograms at the start and end.
- `READY.json`: database setup seconds and CPU, `server_hint_serialized_mib`.
- `<corpus>_time_v.txt`, `run1_time_v.txt`: `/usr/bin/time -v` of the test process.
- `results/TIPTOE_ROWS.json`: first stage, K = 10 and R = 32 rounds and row totals per corpus as `tiptoe_rows.py`
  computed them. Its NQ first stage is hard-coded in `tiptoe_rows.py` as (40.79, 10.724, 0.1186): the two times
  are the `k1_a1` phase means of `results/nq_0927/run1/phase_002.jsonl`, and 40.79 is 48.93 - 8.14, the difference of
  two rounded table cells. The table modules read the phase files, not this file.

## Checks made during the run
- Every query: the decrypted scores matched the integer oracle (`decrypted_scores_verified`) and every thread of
  the process was on the phase's cores (`all_threads_on_cpus`, `done_*.json`: `all_threads_on_cpus_throughout`);
  asserted again by `tools/tables/_cost_raw.tiptoe_phase`.
- Message sizes are the same in every query up to the variable length of the online answer (NQ: 40.784446 to
  40.784458 MiB over the phases).

## Known limits
- One run of 20 queries per corpus, on one core. The paper's Tiptoe core-s are server CPU time of the hint-token
  and ranking calls; the client's token preparation and application (1.45, 2.04 and 4.63 core-s per query on NQ,
  MS MARCO and MIRACL) are not counted.
- The first stage of NQ on Table 8 is printed as 40.79 MiB; the measured value is 40.7845 MiB (40.78).
- The September run's aggregate `SCALING.json` is not included: it lists processes and accounts of other users of
  the machine. The phase files it was computed from are here.

## Not included
The test binary (rebuild with `go test -c ./search/protocol` in the patched Tiptoe tree), the input embeddings and
records, the SEAL/underhood build trees.
