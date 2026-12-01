# NQ buckets with real records, and the client's own components (series B)

## What this is
The September measurements behind Table 7 and Table S19: one real bucket of each public NQ shape (the fullest bucket
of the public directory, holding the actual SAQ2 cluster records or 2 KiB document records) is preprocessed once
and queried with fresh keys, and the driver's wall-clock timers are recorded. It also holds the measurement of the
client's non-PIR components (query embedding, selection and rotation, SAQ scoring, cross-encoding) on four cores.
This is series B of the cost group: wall-clock seconds, not on-CPU seconds. The "about 232 server core-seconds"
of Section 6.5 is series A (`experiments/pir_cost_same_backend`), not this table.

## Paper items
- Table 7 (`table_cost.tex`) -> `results/lowbudget_costs/{cluster_128,text_32}/VERIFIED.json`,
  `results/docround/text_10/VERIFIED.json` and the `*_PLAN.json` beside them; `tools/tables/table_cost.py`.
- Table S19 (`table_warm_pir.tex`), first group -> the same plus `results/lowbudget_costs/cluster_64/`; other groups
  -> `results/client_cost_warm_v3/<case>/VERIFIED.json`, `PLAN.json`; `tools/tables/table_warm_pir.py`.
- Supplement C.7, 229.08 s, 31.46 s, 54,821.30 s = 15.2 h, the NQ shapes (88 x 239,612 B, 164,995 x 2,048 B), the
  four-core and 60-core groups -> the same files; `tools/claims/cost.py` ids `c7-sequential-server`,
  `c7-sequential-client`, `c7-preprocessing-sum`, `c7-nq-shapes`, `c7-warm-groups`.
- Section 6.5, 192 cluster and 48 text buckets, 198.75 and 20.06 MiB, 90.8%, 22.50 MiB of keys -> id
  `sec6.5-stage-split`; three targets after one warmup -> id `sec6.5-table7-protocol`.
- Section 6.5, 0.039, 0.010, 0.056, 0.802 and 0.906 s -> `results/lowbudget_costs/nq_b2_p128_r32/RESULTS.json`
  (`observations`); id `sec6.5-client-components`.
- Supplement C.4, 119.44 MiB at p = 64 -> `results/lowbudget_costs/cluster_64/VERIFIED.json`; id `c4-p64-traffic`.

## Variants
| group | shape | buckets per search | records x bytes of the bucket | cores | requests |
|---|---|---|---|---|---|
| four-core | `cluster_64`: SAQ2 clusters, p = 64 | 96 | 147 x 239,612 | server 24-27, client 28-31, 4 threads each | 1 warmup + 3 targets |
| four-core | `cluster_128`: SAQ2 clusters, p = 128 | 192 | 88 x 239,612 | same | same |
| four-core | `text_32`: documents, R = 32 | 48 | 164,995 x 2,048 | same | same |
| four-core | `text_10`: documents, K = 10 (the baselines' round) | 15 | 502,243 x 2,048 | same | same |
| 60-core | `saq_b1_p256_R256_cluster`, `saq_b1_p256_R256_text` (also the SAQ2 text label), `saq_b2_p256_R256_cluster` | 384 | see Table S19 | server 0-59 with 60 threads, client 60-63 with 4 | 1 warmup + 30 targets x 3 |
| 60-core | ColBERTv2 `native_b{1,2}_p2_R8192_{cluster,document}`, `native_b1_p2_R8192_text` (also the 2-bit text label) | 669 / 1,083, 12,288, 15 | see Table S19 | same | same |

All buckets hold real records of the September NQ stores (cluster store sha256 2bf13bfa..., text store 062a44cb...,
recorded in the plans); the 60-core cases use the stores of the 2026-09-16 runs named in their `PLAN.json`. The
client-component case is NQ, SAQ2, p = 128, R = 32 (`nq_b2_p128_r32`; also `nq_b2_p64_r32`).

## Inputs
- The actor binary of `experiments/inspire_driver` (sha256 6e6010ab..., checked before every measurement).
- `src/warm_minimal.py`, `src/memory_monitor.py`, `src/run_inspire_nq_batch.py`, `src/pbc_layout_audit.py`:
  identical copies of the shared harness and directory builder.
- Models of the client components: DenseOn (`lightonai/DenseOn`, revision cb9947ebccb33862d24e3c7ca2edb25e51acd887)
  and `cross-encoder/ettin-reranker-17m-v1` (revision 9e4aa35321a6dd1a43ca313f500c4b4f7cfb5cc6), recorded with file
  hashes in `RESULTS.json`.

## How it ran
Machine: 2 x Intel Xeon Gold 6448H, 64 physical / 128 logical cores, 503.48 GiB memory, Linux 6.8.0
(`results/machine/RESOURCES.json`, written at the start of the 2026-09-17 run; the CPU model also in
`RESULTS.json` `environment.cpu_model`).
1. `src/lowbudget_costs.py` (2026-09-17) ran `client_lowbudget.py --stage prepare` for both cases on cores 48-51.
   Its wait for the next stage needed `inspire_graph_gate_v2/COMPLETE.json`, which was never written;
   `src/resume_lowbudget_costs.py`, the same script with that wait pointed at `inspire_graph_gate_v3` and a check of
   the prepared inputs, ran `client_lowbudget.py --stage measure --cores 28,29,30,31 --repetitions 1 --query-indices
   0,200,399` and then the three PIR shapes through `warm_minimal.run_case(binary, ..., distinct_count=3)`, and wrote
   `results/lowbudget_costs/COMPLETE.json`. (Which script did which stage is inferred from the gate files and the log
   times; the PIR part is identical in both.)
2. `src/docround_k10.py` (2026-09-22, launched by `src/launch_r32_sweep.sh`) measured the K = 10 bucket the same way.
3. `src/run_actor_bench_warm_v3.py --execute --plan PLAN.json` (2026-09-17) measured the eight 60-core cases after a
   synthetic smoke case.
4. Per bucket: the bucket is the fullest bucket of `build_directory(records, buckets)`; dim0 = the next power of two
   of max(2048, min(n, isqrt(n x limbs - 1) + 1)) with limbs = (8 x width + 14) // 15; one preprocessing; the client
   sends one warmup request and then one request per target (targets evenly spaced over the bucket).
5. Client components: one warmup query (query 0, repetition -1), then queries 0, 200 and 399 once, on cores 28-31 with
   `torch.set_num_threads(4)`; timers `time.perf_counter`; the SAQ scorer is a child process (its wall time includes
   launching it and loading its inputs).

## Outputs
- `results/lowbudget_costs/<shape>/VERIFIED.json` (and `results/docround/text_10/`, `results/client_cost_warm_v3/<case>/`):
  `trials` (per request: the client timers, the server report, `request_bytes`, `key_bytes`, `response_bytes`,
  `warmup`, `target`, parity flags), `mean_and_median_seconds` (means over the measured requests), `payload_bytes`,
  `server_setup` (the server's `READY.json`: `matrix_s`, `server_context_s`, `database_dependent_offline_s`, memory).
  `PLAN.json`: server and client command lines (cores, record count and width, dim0, targets). `READY.json`,
  `SERVER.json`: the driver's own files.
- `results/lowbudget_costs/<shape>_PLAN.json`, `results/docround/text_10_PLAN.json`: stage, batch, public bucket
  count, chosen bucket, record count, width, dim0, store and directory hashes.
- `results/lowbudget_costs/COMPLETE.json`, `results/docround/COMPLETE.json`: the run summaries (same values).
- `results/lowbudget_costs/nq_b2_p{128,64}_r32/RESULTS.json`: `observations` (per query: `query_encode_s`,
  `route_s`, `query_rotation_s`, `saq_process_wall_s`, `ce_total_s`, `component_sum_s`, ...), `summaries_seconds`,
  model and environment records; `*_measure.log`: the per-query lines including the warmup.
- `results/client_cost_warm_v3/PLAN.json`: the 60-core plan (cases, labels, stores, cores, binary hash).

Table 7 columns: Client = sum of the six client timers `client_init_s`, `client_query_generate_with_fresh_keys_s`,
`client_request_serialize_s`, `client_response_recover_ciphertext_s`, `client_decrypt_s`, `client_bytes_decode_s`
(the wait for the server is excluded); Server evaluation = `server_evaluate_and_response_encode_s`; Wall =
`warm_single_bucket_wall_s`; Server preprocessing = `database_dependent_offline_s` (without `matrix_s` and
`server_context_s`); Upload / Download = request / response bytes / 1024, the request including the 96 KiB key.

## Checks made during the run
- Every request passed full response field parity and recovered byte parity, with distinct key fingerprints
  (`VERIFIED.json`, `status` PASS; asserted again by `tools/tables/_cost_raw.warm_bucket`).
- The client harness compared its CPU query embedding and routing with the frozen GPU values
  (`RESULTS.json` `cpu_vs_frozen_gpu`: 128 of 128 probes and 32 of 32 candidates identical, same order).

## Known limits
- Each shape is one run: three requests (60-core group: 90) and one preprocessing.
- All times are wall-clock timers of the driver. Equal times with different core allocations say nothing about
  CPU time; on-CPU seconds of the same shapes are in series A and series D.
- `warm_minimal.run_case` polled `smaps_rollup` of both processes every 0.2 s; the control of 2026-09-25
  (`experiments/server_cpu_and_client_time/results/parallel_setup/step2_control/CONTROL.json`) found that this
  lengthens the offline time of the cluster bucket by 9.7% (266.74 s against 243.19 s without polling).
- 229.08 s and 31.46 s are sequential sums of per-bucket means (192 + 48 buckets), not measured searches; the
  client figure of 5.17 s (Section 6.5) is a different measurement (series D, all buckets of a stage on four threads).
- The update cost of Section 6.5 (1,155.62 s) uses the total setup of a separate run
  (`experiments/corpus_update`), not the Server preprocessing row of Table 7.

## Not included
The NQ stores (5.5 GB of text records and the cluster store), the per-request field dumps, `ISOLATED_MEMORY.json`
(the 0.2 s memory traces), `CLIENT.json` and the logs of the PIR cases, the intermediate files of the client case
(per-query observation, ranking and SAQ files; their values are in `RESULTS.json`).
