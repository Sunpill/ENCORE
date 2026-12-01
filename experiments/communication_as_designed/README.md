# Communication of each system as designed (series C)

## What this is
The 2026-11-03 accounting behind Tables S15, S16 and S17: the communication of one search of every row of the
quality tables, each system on its own PIR (Tiptoe on its scheme, PACMANN on Piano, ENCORE on InsPIRe), split into
online, per-search precomputable (Pre.) and amortized hint-streaming (Epoch) traffic. The InsPIRe rounds (ENCORE's
cluster round, the R = 32 text round, the K = 10 document round of the baselines) are measured message sizes of one
fullest bucket per shape; Tiptoe's and PACMANN's own traffic comes from the counters of their baseline runs; PILLAR's
Piano traffic and every hint size come from a cost model. No row is an integrated search. This is series C of the
cost group; Table 4 (series A) puts PACMANN and PILLAR on InsPIRe instead.

## Paper items
- Table S15 (`table_baseline_traffic_new.tex`) -> `results/out/nq_*/VERIFIED.json`, `results/inputs/...`;
  `tools/tables/table_baseline_traffic_new.py`.
- Table S16 (`table_comm_all.tex`) -> `results/out/<shape>/VERIFIED.json`, `results/inputs/...`;
  `tools/tables/table_comm_all.py`.
- Table S17 (`table_comm_select.tex`) -> the same, the PILLAR count files of `experiments/baselines_pillar`, the
  MIRACL reports in `results/inputs/miracl/` and the MIRACL rounds of `experiments/pir_cost_same_backend`;
  `tools/tables/table_comm_select.py`.
- Text (`tools/claims/cost.py`): `sec6.3-saq1` (158.06, 180.56 MiB, measured shapes), `sec6.3-saq1-miracl`
  (329.06 MiB, size rule), `sec1-tiptoe-ce-share` (15-34%), `sec6.5-piano-hint-pacmann` (0.52 GiB, PACMANN's own
  report), `sec6.5-piano-hints-pillar` (4.55 to 30.92 GiB, cost model), `sec4.4-hint-range` (0.5 to 49 GiB),
  `sec4.4-first-search` (2.3 to 18.7 GiB), `sec4.4-epoch-searches` (41, 82), `sec4.4-index-vs-hint` (1.2, 2.0),
  `sec1-public-metadata` (0.04 to 0.41 GiB), `c7-identical-sizes`. `CLAIMS_TEXT.md` gives the kind of each
  (measured, derived, modelled, assumed).

## Variants
- InsPIRe shapes (`results/out/SHAPES.jsonl`, 29 shapes): for NQ, HotpotQA, MS MARCO, FEVER, Climate-FEVER, DBpedia
  and Wiki6M the K = 10 round (15 buckets) and the R = 32 round (48 buckets) over the corpus's real 2 KiB records,
  and the SAQ1 and SAQ2 cluster rounds at the selected p (128, or 64 on MS MARCO, Climate-FEVER and Wiki6M) over
  random records of the exact padded width (capacity x entry + 4 B; entry 140 or 132 B for SAQ1, 244 or 236 B for
  SAQ2); plus `check_nq_saq2_real`, the NQ SAQ2 cluster bucket with its real records.
- Rows of Table S16: Released Tiptoe and PACMANN (released encoders); adaptations (our embeddings): Tiptoe, Tiptoe
  + CE, PACMANN PCA-192 and 768 with and without CE; ENCORE SAQ1 and SAQ2. A baseline row pays the K = 10 round, a
  + CE row and ENCORE the R = 32 round.
- Table S17 adds PILLAR (released: MiniLM tree counts, its batches of 128 lookups; adaptation + CE: DenseOn
  PCA-192 counts with one Piano instance per PBC bucket) and MIRACL.

## Inputs
- The actor binary of `experiments/inspire_driver` (sha256 6e6010ab...).
- Corpus texts (2 KiB prefixes, truncated at a character boundary) of the seven corpora; not included.
- `results/inputs/` (raw counters of other runs, copied unchanged):
  - `seeds_pacimg/RESULTS.json`: Tiptoe adaptation message sizes (`comm`: online and token MiB, three runs) per corpus;
  - `released_beir5/RESULTS.json`: released Tiptoe and PACMANN counters on five corpora;
  - `released_nq/`: the released NQ runs of 2026-09-17 (PACMANN `cost_report.txt`, Tiptoe `queries.jsonl`);
  - `pacmann_released/<corpus>/pacmann_s{1,2,3}/cost_report.txt`;
  - `pacmann_adaptation/<corpus>/pac{192,768}_s{1,2,3}/{cost_report.txt, diag.json}` (NQ: the three clean runs of
    2026-09-27 with the corrected batching);
  - `miracl/released/` and `miracl/adaptation/`: the MIRACL PACMANN reports.
- PILLAR tree counts: `experiments/baselines_pillar/results/pillar_cmp_1104/work/<corpus>/COST_COUNTS[_minilm].json`
  and `experiments/miracl/results/base/pillar/work/miracl/COST_COUNTS[_minilm].json` (three builds each).
- The Piano formulas: `experiments/baselines_pillar/src/analysis/pl_costmodel.py` and `pl_batch_whatif.py` (as run);
  restated in `tools/tables/table_comm_select.py`, which also checks them against PACMANN's own cost reports.

## How it ran
1. `src/measure_shapes.py <out> [corpora]` per corpus: the fullest bucket of `build_directory(n, (3 b + 1) // 2)`,
   random cluster records from `numpy.random.default_rng(20261103)`, the same dim0 rule as every other experiment,
   `warm_cores.run_case(..., distinct_count=3)` (= `warm_minimal.run_case` with the server and client cores and the
   start timeout taken from the environment; `src/warm_cores.diff`). The corpora ran in parallel, each with its own
   four server and four client cores (`PLAN.json` of each shape: NQ 24-27 / 28-31, HotpotQA 32-35 / 36-39, MS MARCO
   40-43 / 44-47, DBpedia 64-67 / 68-71, Wiki6M 64-67 / 68-71 for its text rounds and 72-75 / 76-79 for its SAQ1
   round, ...). The SAQ2 cluster servers of HotpotQA, MS MARCO, FEVER, Climate-FEVER and Wiki6M did not reach READY
   in that setting (45 failed attempts in `failed/` on the server, under the default 48 GiB address-space limit and
   30-minute start timeout); `src/run_rest.sh` measured the text rounds of those five corpora again in parallel and
   then their SAQ2 cluster rounds one at a time on server cores 32-47 and client cores 48-51 with
   `RLIMIT_AS_GB=240 START_TIMEOUT_S=10800`. The failed attempts are not included.
2. `src/agg_comm.py` wrote `COMM.json` and `COMM.md`: online = buckets x (request - key + response), Pre. = buckets x
   key, per round; PACMANN adaptation online = sub-queries issued per search (sum of the `err_*` counters of
   `diag.json` / 400) x bytes per sub-query (report online KB x 1024 / 1920), Epoch = the report's amortized offline
   KB / 1024, mean of three seeds; released PACMANN = the report's online and offline KB / 1024; Tiptoe = online
   (Online) and token (Pre.) MiB. Its NQ inputs are constants (`NQ_PAC`, `NQ_REL`); they equal the files in
   `results/inputs/pacmann_adaptation/nq/` and `results/inputs/released_nq/` (45.46875 = 30,720 x 1,552 B, 55.8398 =
   57,179.94 KB / 1024; 0.6221 and 40.1623 MiB; 2.8418 = 2,910 KB / 1024).
3. Table S17's PILLAR cells and the GiB column were computed with `pl_costmodel.py` / `pl_batch_whatif.py` and
   written into the table by hand (the formulas are in the comment lines of the table source).

## Outputs
- `results/out/SHAPES.jsonl`: one line per shape: corpus, stage, bits, batch, public bucket count, bucket sizes of
  the directory, capacity and entry bytes (clusters), content (real / random), records, width, dim0, `request`,
  `key`, `response` (bytes) and `constant` (equal over the three measured requests).
- `results/out/<shape>/VERIFIED.json`, `PLAN.json`, `READY.json`, `SERVER.json`; `results/out/<shape>_PLAN.json`.
- `results/COMM.json`: `table` (per corpus and row: online, pre, epoch, total MiB) and `shapes`.
- `results/inputs/`: see Inputs.

## Checks made during the run
- Every request of every shape passed field and byte parity (`VERIFIED.json`); message sizes were identical over the
  three measured requests of every shape (`constant` true).
- The real NQ SAQ2 cluster bucket (`check_nq_saq2_real`) and random records of its width give the same request and
  response bytes as `nq_cluster_saq2_p128`.
- `agg_comm.py` asserts for every PACMANN adaptation run that all requested records were served
  (`out_served == requested_slots`, `out_missing == 0`).

## Known limits
- Message sizes only: the timings in these files ran with several measurements at once and are not used.
- PILLAR's rows, every hint size and the 2.3 to 18.7 GiB of the first search are a cost model (Piano's formulas
  over our PILLAR re-implementation's row counts), not runs of PILLAR on Piano.
- The MIRACL SAQ1 cluster round of Table S17 (329.06 MiB) was not measured: it follows the size rule, which matches
  the measured shapes elsewhere. The MIRACL document rounds and the MIRACL Tiptoe first stage come from series A.
- ENCORE's GiB in Table S17: NQ file sizes of the centroids, the rotation and the R = 32 directory; for MS MARCO and
  MIRACL the centroid count scales with L and the directory with N (an assumption, not a measurement).
- The cost reports call their units MB and KB; they are 2^20 and 2^10 bytes (the report's "DB Size (MB)" equals
  N x 896 / 2^20).

## Not included
Corpus texts, the random record files (deleted after each shape), the failed start-timeout attempts (`failed/`), the
launch log (it holds local dates in another language), `CLIENT.json` and `ISOLATED_MEMORY.json` of the shapes.
