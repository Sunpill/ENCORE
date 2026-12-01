# Every PIR database of every system on the same PIR (series A)

## What this is
The 2026-11-19 measurement behind Table 4 and Tables S18, S20 and S21: what one bucket query costs on each PIR
database that PACMANN, PILLAR and ENCORE use, when every system runs on InsPIRe with the PBC batching of ENCORE. For
each database the fullest bucket of its public directory is preprocessed once and queried ten times. The cost of a
search is then computed, not measured: bucket queries per search x per-bucket cost, summed over the databases of
the system (formulas in `tools/tables/table_swap_cost.py`). No search was run end to end. This is series A of the
cost group; Table 7 (series B, `experiments/pir_buckets_nq`) and the "about 225 core-seconds" of Supplement C.7
(series D, `experiments/server_cpu_and_client_time`) are separate measurements of overlapping quantities.

## Paper items
- Table 4 (`table_swap_cost.tex`), PACMANN, PILLAR and ENCORE rows -> `results/out/<corpus>_<shape>/VERIFIED.json`,
  `results/out_rep/rep{1,2}_<corpus>_pacmann192_step/VERIFIED.json`, `src/SHAPES_PLAN.json` (`queries_per_search`);
  `tools/tables/table_swap_cost.py`. The Tiptoe row: `experiments/tiptoe_first_stage_cost` plus the K = 10 round here.
- Table S18 (`table_swap_buckets.tex`), Table S20 (`table_swap_buckets_more.tex`) -> the same files, one row per
  shape; `tools/tables/table_swap_buckets.py`, `table_swap_buckets_more.py`.
- Table S21 (`table_swap_all.tex`) -> the same files; `tools/tables/table_swap_all.py`.
- Table 8, PACMANN, PILLAR and ENCORE first stages -> the same files; `tools/tables/table_download.py`.
- Text (`tools/claims/cost.py`): `abstract-multiples`, `same-pir-multiples`, `ours-per-search`, `sec6.5-server-core-s`
  (232 core-s), `sec6.5-baseline-core-s` (572, 3,292), `sec6.3-bucket-queries`, `sec6.3-bucket-query-floor`,
  `sec6.3-rounds`, `sec6.1-document-rounds`, `sec6.3-dbpedia-pillar-ce`, `sec6.1-pillar-bin-buckets`,
  `c7-pacmann-rounds`, `c7-pacmann-spread`, `c7-large-database-rule`, `c7-setup-memory-sums`, `c7-pillar-bin-rows`,
  `pbc-bucket-rule`.

## Variants
Seven text corpora (NQ, HotpotQA, MS MARCO, FEVER, Climate-FEVER, DBpedia, MIRACL), nine databases each (63
shapes), plus two scaled-down PILLAR Bin buckets and two controls; 67 shapes in `src/SHAPES_PLAN.json`. Every
database stores each record in three of (3 b + 1) // 2 buckets for b lookups per round and every bucket is queried
once per round.

| shape | system | records of the database | record bytes | lookups per round | buckets | bucket queries per search |
|---|---|---|---|---|---|---|
| `pacmann192_step` | PACMANN PCA-192, one of its 20 graph steps | N vectors | 896 (192 x 4 + 32 neighbour ids x 4) | 96 | 144 | 2,880 (20 rounds) |
| `pillar_c3_level0..2` | PILLAR Tree C3, PCA-192, one cuckoo table per level | ceil(pairs / 0.5) | 136 (8 + r = 128 child bounds) | 2 x 8 x min(400, nodes) | as computed | = buckets |
| `pillar_c3_level3` | PILLAR leaves | ceil(pairs / 0.5) | 10 (8 + ceil(16 / 8)) | 2 x 8 x min(400, nodes) | | = buckets |
| `pillar_c3_emb` | PILLAR embedding blocks | ceil(N / 8) | 6,144 (8 x 192 x 4) | 256 | 384 | 384 |
| `ours_cluster` | ENCORE SAQ2 clusters | L = 4,096 (MIRACL 16,384) | capacity x 244 + 4 (DBpedia 236) | p = 128 (MS MARCO, Climate-FEVER 64) | 192 / 96 | 192 / 96 |
| `ours_text32` | ENCORE documents, R = 32 | N | 2,048 | 32 | 48 | 48 |
| `text10` | document round of the baselines, K = 10 | N | 2,048 | 10 | 15 | 15 |
| `bin192_t250_rows2048`, `bin192_t250_rows4096` | PILLAR Bin t = 250, 192-d, 2,048 / 4,096 of the 600,000 rows of one bucket | fixed | 193,000 (250 x (4 + 4 x 192)) | 3 | 5 | 5 |
| `ctrl2_nq_pacmann192_step`, `ctrl2_nq_ours_cluster` | controls: repeats of two NQ shapes | | | | | |

PILLAR's tree sizes (pairs and nodes per level) are means of three builds of our re-implementation, read from the
count files of `experiments/baselines_pillar` (see Inputs). The baselines are the adaptations (our DenseOn embeddings,
their PCA-192 transform); no row here includes a cross-encoder.

## Inputs
- The actor binary of `experiments/inspire_driver` (sha256 6e6010ab..., checked by `shape_cpu.py`).
- `src/run_inspire_nq_batch.py` (`build_directory`, the public directory of the PBC layout) and
  `src/pbc_layout_audit.py` (its hash family): identical copies of the September source folder.
- Plan inputs: `experiments/baselines_pillar/src/analysis/pl_costmodel.py` and the PILLAR count files
  `experiments/baselines_pillar/results/pillar_cmp_1104/work/<corpus>/COST_COUNTS.json`
  (MIRACL: `experiments/miracl/results/base/pillar/work/miracl/COST_COUNTS.json`).
- No corpus data: every bucket holds random bytes of the exact record width,
  `numpy.random.default_rng(20261119).integers(0, 256, (records, width), dtype=uint8)` (the same seed for every
  shape). Message sizes and server work depend only on the public shape.

## How it ran
Server machine: 2 x Intel Xeon Gold 6448H, 64 physical / 128 logical cores (machine record:
`experiments/pir_buckets_nq/results/machine/RESOURCES.json`).
1. `python plan_shapes.py` (workstation) -> `SHAPES_PLAN.json`; the two `ctrl2_*` entries were added by hand. With
   the inputs above the copy in `src/` regenerates the other 65 entries field for field. `make_rep_plan.py` ->
   `SHAPES_PLAN_rep.json`; `make_rep2_plan.py` -> `SHAPES_PLAN_rep2.json`; `SHAPES_PLAN_rep3.json` has no generator.
2. `python make_harness.py src` made `src/ours_cpu.py` from the CPU harness of 2026-09-24
   (`experiments/server_cpu_and_client_time/src/baseline_cpu/ours_cpu.py`) with four edits: the address-space limit
   and the server start timeout read from the environment, and the server's VmHWM recorded when it is ready.
3. `bash start.sh` -> `driver.sh`: every shape in its own process, in plan order,
   `python shape_cpu.py SHAPES_PLAN.json out <name>`, with `RLIMIT_AS_GB=200 START_TIMEOUT_S=14400`. Four launches
   (`results/logs/driver.log`, load average at launch): 01:42 (0.74) the first 26 shapes; 03:13 (63.31) the K = 10
   shapes of NQ, MS MARCO, MIRACL; 05:08 (1.09) DBpedia; 05:47 (16.19) HotpotQA, FEVER, Climate-FEVER and the two
   controls, until 06:54.
4. `shape_cpu.py` per shape: the bucket is the fullest bucket of `build_directory(rows, buckets)` when the database
   has at most 40 million rows, otherwise ceil(m + 4 sqrt(m)) records with m = 3 rows / buckets (12 PILLAR tree
   shapes; computing the directory of 10^8 to 10^9 rows was too slow); the Bin shapes have fixed counts. dim0:
   limbs = (8 x width + 14) // 15, target = max(2048, min(n, isqrt(n x limbs - 1) + 1)), dim0 = the next power of two.
   Then `ours_cpu.run_case(..., distinct=10)`: server `taskset -c 24-27`, client `taskset -c 28-31`, four
   Rayon/OpenMP threads each, one warmup request and ten requests to ten distinct, evenly spaced records, one
   preprocessing. A sampler reads `/proc/<pid>/task/*/schedstat` (on-CPU nanoseconds, summed over threads) of both
   processes every 10 ms.
5. `bash start_rep.sh` -> `driver_rep.sh` (06:59-07:15): three more passes (`rep1`, `rep2`, `rep3`) of the PACMANN
   graph-record shape on all seven corpora into `out_rep`.
6. `bash start_rep2.sh` (10:10): two more passes of the other NQ, MS MARCO and MIRACL shapes, stopped by hand at 11:26
   (`results/not_used_by_the_paper/partial_repeat/driver.log`); `start_rep3.sh` never started measuring.
7. Workstation: `python seven_corpora.py` -> `results/SEVEN.json`; `python make_tex_tables.py mean3 base` printed the
   rows of Tables S18, S20 and S21 (variant `mean3`: the PACMANN graph-record bucket is the mean of the first run and
   repeat passes 1 and 2). `size_rule.py` compares the size rule with the measured sizes.

## Outputs
- `results/RESULTS.jsonl`: one row per shape of the first pass (67), written by `shape_cpu.py`: the plan fields,
  `records_in_bucket`, `mean_bucket`, `bucket_rule`, `dim0`, `trials` (10), `request_bytes`, `key_bytes`,
  `response_bytes` (bytes, equal over the ten requests: `sizes_constant`), `server_cpu_s` and `client_cpu_s`
  (mean/median/min/max/n over the ten requests of the on-CPU seconds of the server / client process during one
  request), `trial_interval_s`, `server_evaluate_s` (the driver's wall-clock timer), `server_setup_cpu_s` (on-CPU
  seconds of the server from launch until `READY.json`: reading the records, building the matrix and the context,
  offline precomputation), `server_setup_wall_s`, `server_peak_rss_kb` (VmHWM of the server at READY),
  `case_seconds`.
- `results/RESULTS_rep.jsonl`: the same for the 21 repeat rows (`rep<k>_<corpus>_pacmann192_step`).
- `results/out/<shape>/`, `results/out_rep/<shape>/`: the per-shape files of the harness and the driver: `PLAN.json`
  (commands, cores, threads, targets, input sha256, CPU source), `READY.json`, `SERVER.json`, `CLIENT.json`,
  `CLIENT_COMMAND.json`, `VERIFIED.json` (per-request timers, bytes and parity, `cpu.per_trial`, `cpu.server_setup_cpu_s`,
  `cpu.server_peak_rss_kb`, `payload_bytes`), `server.log`, `client.log`. The table modules read `VERIFIED.json`
  and `PLAN.json` and check that `RESULTS.jsonl` agrees. The client writes nothing to standard output; the empty
  `client.log` files (all 97 of them, also in `results/not_used_by_the_paper/`) are kept as produced, and the client's
  records are `CLIENT.json` and `VERIFIED.json`.
- `results/logs/`, `results/logs_rep/`: driver logs and per-shape logs.
- `results/SEVEN.json`: per-search totals and multiples of `seven_corpora.py` (variants `original`, `mean3`, `mean`);
  the paper uses `mean3`. Not read by the table modules.
- `results/not_used_by_the_paper/partial_repeat/`: see Known limits.

## Checks made during the run
- Every request of every shape passed `warm_minimal.verify` (full response field parity, recovered byte parity, ten
  distinct key fingerprints): `VERIFIED.json`, `status` PASS; asserted again by `tools/tables/_cost_raw.py`.
- Message sizes were equal over the ten requests of every shape (`sizes_constant` true for all 67 rows).
- Controls: `ctrl2_nq_pacmann192_step` (05:47, under load) measured 0.1901 server core-s against 0.2045 in the first
  run (ratio 0.93); `ctrl2_nq_ours_cluster` (06:49) 1.1145 against 1.1034 (1.01).

## Known limits
- Server and client times are single runs, except the PACMANN graph-record bucket (mean of three runs: first pass,
  `rep1`, `rep2`; `rep3` exists and is not used). Its server time differed by up to 24.7% between those runs
  (FEVER). Setup and memory of the PACMANN rows come from the first run.
- Several first-pass shapes ran while other jobs loaded the machine (load average 63 at the 03:13 launch, 16 at
  05:47). The partial repeat shows single-run differences of the other shapes: of nine clean repeats run before
  10:24, `nq_pillar_c3_level0` -18.8%, `nq_pillar_c3_emb` +21.6%, `nq_text10` -14.8%, `msmarco_pillar_c3_level0`
  -16.5%, the other five within 5%.
- Per search figures are arithmetic over one bucket per database; the fullest bucket stands for every bucket of
  its database.
- Server core-seconds are on-CPU seconds of the server process during one request (between the client's
  consecutive trial artefacts, so a request includes writing its artefacts), not wall time x cores.
- The Bin rows measure 2,048 and 4,096 of the 600,000 rows of a full t = 250 bucket; the "2,500 documents per bin"
  of Section 6.1 is a different PILLAR setting (t = 2,500), not measured.
- `results/not_used_by_the_paper/partial_repeat/`: `RESULTS_clean_9.jsonl` and `out/` are the nine shapes repeated
  before 10:24; `disturbed_after_1024/RESULTS_all_23.jsonl` holds those nine and 14 more measured after 10:24 while
  other experiments loaded the machine (load average 10 to 78). Neither is used by the paper or by the table modules.

## Not included
The random record files (deleted by the harness after each shape), `out_smoke`, `out_smoke2` (two smoke tests of the
harness), the per-request field dumps.
