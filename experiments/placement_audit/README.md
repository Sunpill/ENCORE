# Batch placement: audit of the query batches and Monte Carlo log

## What this is
PBC answers a batch of B lookups with ceil(1.5 B) equally padded buckets; each index has three public hash choices
and the client must give every index its own bucket. This folder holds (1) the audit of 2026-09-16 that checked,
for the actual query batches of the NQ and HotpotQA quality runs, whether a maximum matching places every index,
and (2) the stored log of a Monte Carlo simulation of random placement that Supplement C.9 quotes, with the script
that wrote it (`src/pbc_delta_sim.py`) and a rerun that reproduces the log exactly.

## Paper items
- Supplement C.9, "Maximum matching placed every request in all 5,600 audited query-stage cases" ->
  `results/PBC.json`; `tools/claims/cost.py` id `c9-placement-audit`.
- Supplement C.9, "3,595, 64 and zero failed batches in one million trials each at B=10,32,128 ... frequencies
  3.595 x 10^-3, 6.4 x 10^-5 and zero" and "The data include the log and its hash" -> `results/pbc_delta_sim.log`,
  sha256 `58dc515ca574100a041da437d4a50a6f35bc4d89e5adce8bdf53c07be5d466fd`; id `c9-placement-simulation`.
- Section 6.5 and Supplement C.9, "PBC uses ceil(1.5B) equally padded buckets" -> id `pbc-bucket-rule` (checked over
  the shapes of `experiments/pir_cost_same_backend`).

## Variants
The 5,600 cases are (6 + 8) x 400:

| corpus | batch source | p | lookups B | buckets | queries |
|---|---|---|---|---|---|
| NQ, HotpotQA | FP32 probe lists (Stage 1) | 64, 256, 512 | 64, 256, 512 | 96, 384, 768 | 400 each |
| NQ, HotpotQA | SAQ1 candidate batches of 256 (Stage 2) | 64, 256, 512 | 256 | 384 | 400 each |
| NQ | SAQ2 candidate batch of 256 | 256 | 256 | 384 | 400 |
| HotpotQA | SAQ2 candidate batch of 256 | 512 | 256 | 384 | 400 |

The candidate batches are the frozen candidate files of the September quality campaign (strict cap 1.5, top 256 per
query); SAQ2 at the other p had no frozen file and was skipped (`skipped_candidate_schedules`). The directories are
the public layouts of 4,096 cluster records at 96, 384 and 768 buckets and of the 2,681,468 (NQ) and 5,233,329
(HotpotQA) text records at 384 buckets.

## Inputs
- `src/pbc_layout_audit.py` (sha256 372ee830..., the same file as the copies in the other experiments): the hash
  family (SplitMix64 of the record id xor three fixed seeds, modulo the bucket count), the directory builder and the
  matching.
- The September quality runs' prepared probe lists, assignments, query ids and candidate files for NQ and HotpotQA
  (paths and sha256 in `PBC.json` `provenance`); not included.

## How it ran
`results/LAUNCH.json`: `pbc_layout_audit.py --out PBC.json --core 48 --study <NQ run> --study <HotpotQA run>
--backend-source <the September Rust backend>`, one worker thread pinned to core 48, 5.4 s (`results/launcher.log`).
The script first runs a self test (36 hash test vectors, 512 small graphs against an exhaustive matching oracle, six
directory geometries) and checks that the September Rust backend's source contains the hash constants, then builds
each public directory, and for every query and every batch source maps the batch's indices to their three buckets
(coinciding choices once), runs a deterministic augmenting-path maximum matching and counts the indices it cannot
place; unused buckets get dummy queries.

## Outputs
- `results/PBC.json`: `self_test`, `hash`, `algorithm`, `directories` (per layout: bucket record counts, padding,
  degree histogram, directory bytes), per corpus `probe_audits` and `codec_audits[*].candidate_audits` (per batch
  source: `queries`, `infeasible_query_count`, matched, dummy and physical query totals, `placement_sha256`,
  `sample_rows`), `infeasible_query_stage_cases` (0), `limitations`.
- `results/pbc_delta_sim.log`: three lines, B = 10, 32, 128 with 15, 48, 192 buckets, 10^6 trials each, failures
  3,595, 64 and 0, and the log's own approximate 95% upper bounds.

## Checks made during the run
`self_test.status` PASS; the hash constants were found in the backend source; every audited batch was placed
(`infeasible_query_count` 0 in all 14 audits).

## Known limits
- The audit checks that a maximum matching exists. The September Rust backend whose constants it checked placed
  batches with a randomized cuckoo procedure (500 kicks), which the audit does not emulate (`PBC.json`
  `limitations`); the NQ batch harness of the same week (`run_inspire_nq_batch.py`, in `experiments/inspire_driver`)
  places by deterministic maximum matching.
- None of the audited batches is a current operating point: the paper's NQ search probes SAQ2 at p = 128 (192
  buckets; 96 on MS MARCO, Climate-FEVER and Wiki6M at p = 64) and fetches R = 32 documents (48 buckets). The p = 64
  probe audit has the 96-bucket shape; no audit has B = 32.
- Neither the audit nor the simulation bounds the failure probability delta of the paper's PIR definition, which
  quantifies over adversarial index sequences (as Supplement C.9 says); the simulation is about random placement.
- A single run; deterministic.

### The simulation script and its rerun
`src/pbc_delta_sim.py` is the script that wrote `results/pbc_delta_sim.log` on 2026-09-22 (it ran as
`python3 pbc_delta_sim.py 1000000` in the run directory; default seed 20260923). The copy on the server was a temporary
file and is gone; this is its text as recorded when it was written and launched (sha256
`da56ad3ea4a414d66d73daf80ea0b5337e2c8327a630c23b165148a32a72c132`). Model: B indices, ceil(1.5 B) buckets, three
independent uniform choices per index drawn with replacement (two may coincide), placement by augmenting-path maximum
matching; a batch fails if some index cannot be placed.

We reran it on 2026-11-19 with the same arguments (`results/pbc_delta_sim_rerun_20261119.log`, Python 3.12.10 on a
laptop): 3,595, 64 and 0 failures at B = 10, 32, 128, identical to the stored log line for line apart from the run
times (Python's `random.Random` with an integer seed gives the same stream across Python 3 versions).

`tools/smoke/pbc_placement_simulation.py` is a separate re-implementation written for the release before the original
script was recovered. It uses its own random stream, so its counts differ from the log within sampling error, and it
adds `--hash N`, which draws the choices from the public hash family of the measured layouts instead of uniformly:

| command options | trials | B = 10 | B = 32 | B = 128 |
|---|---|---|---|---|
| (defaults: uniform choices, seed 20260923) | 2 x 10^5 | 722 (3.61e-3) | 12 (6.0e-5) | 0 |
| `--trials 1000000` | 10^6 | 3,794 (3.79e-3) | 67 (6.7e-5) | 0 |
| `--seed 777 --batches 10,32 --trials 1000000` | 10^6 | 3,639 (3.64e-3) | 64 (6.4e-5) | not run |
| `--hash 2681468 --trials 1000000` | 10^6 | 3,683 (3.68e-3) | 85 (8.5e-5) | 0 |
| `--hash 2681468 --seed 777 --batches 10,32 --trials 1000000` | 10^6 | 3,655 (3.66e-3) | 76 (7.6e-5) | not run |
| the stored log | 10^6 | 3,595 (3.60e-3) | 64 (6.4e-5) | 0 |

Over the four runs of 10^6 trials the re-implementation gives 14,771 failures at B = 10 (3.69e-3) and 292 at
B = 32 (7.3e-5), and none at B = 128 in 2 x 10^6 trials; the log's 3,595 and 64 lie about 1.5 and 1.0 standard
deviations below these means, within sampling error.

## Not included
The probe, assignment and candidate files of the quality runs it read, and the September Rust backend source whose
constants it checked (sha256 in `PBC.json` `backend_source`).
