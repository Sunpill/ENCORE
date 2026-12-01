# Server cost of one corpus update on NQ

## What this is
The run of 2026-09-24 behind the "Corpus updates" paragraph of Section 6.5. Changing one document in place changes
one cluster record (the record of the document's cluster) and one text record, and PBC stores each record in three
buckets, so six cap-padded buckets have to be preprocessed again. This run rebuilt exactly those six buckets with the
modified records and measured their server setup with the harness and binary of Table 7. Part of series D of the
cost group (on the cores of series B).

## Paper items
- Section 6.5, "changing one document in place re-preprocesses six buckets, three cluster and three text buckets,
  which took 1,155.62 s" -> `results/pir/COMPLETE.json` (`results[*].measured.total_server_setup_s.mean`) and
  `results/pir/<bucket>_rep<k>/VERIFIED.json`; `tools/claims/cost.py` id `sec6.5-corpus-update`.
- "a bucket's cost does not depend on how many of its records changed" is a property of the deployed procedure,
  which preprocesses the whole padded bucket whatever changed; only one changed record per bucket was measured.
  `results/ANALYSIS.json` (`single_record_footprint`, arithmetic over the actor's matrix layout) adds that one
  cluster record already touches all 63 packing groups of its bucket, while one text record touches 1 of 16, so a
  narrower text-bucket update would be possible in principle; it is not implemented.

## Variants
| stage | buckets (of) | changed record | real / padded records x bytes | dim0 |
|---|---|---|---|---|
| cluster, SAQ2 p = 128 | 52, 73, 114 (192) | cluster record 579 (the cell of document 0) at positions 5, 16, 8 | 63, 77, 68 / 88 x 239,612 | 2,048 |
| text, R = 32 | 28, 36, 41 (48) | text record 0 (document 0) | 164,205, 164,052, 164,057 / 164,995 x 2,048 | 16,384 |

The modified record has new bytes (old and new sha256 in `results/pir/PLAN.json`). Each bucket: four invocations,
the first discarded as warmup.

## Inputs
- The actor binary of `experiments/inspire_driver` (sha256 6e6010ab..., recorded in `PLAN.json`).
- `src/warm_minimal.py` (the September harness that produced Table 7's 267.15 s and 73.49 s), `src/memory_monitor.py`,
  `src/run_inspire_nq_batch.py` (`build_directory`, the bucket builder), `src/pbc_layout_audit.py` (the hash family):
  identical copies.
- The published NQ stores (cluster sha256 2bf13bfa..., text 062a44cb...); not included.

## How it ran
1. `src/geometry.py` derived from the PBC code which buckets one update dirties (`results/geometry/GEOMETRY.json`),
   and `src/geometry2.py` the bucket occupancy and when an insertion would raise the public capacity
   (`GEOMETRY2.json`). Both read only public layout data.
2. `src/measure_update.py`: for each of the six buckets, the bucket is rebuilt as `run_inspire_nq_batch.execute_bucket`
   builds it, with the changed record replaced, and `warm_minimal.run_case` runs the server (cores 24-27) and client
   (cores 28-31), four threads each, no GPU: the server preprocesses the bucket, writes `READY.json` with
   `matrix_s`, `server_context_s` and `database_dependent_offline_s`, and answers the client's requests; four
   invocations per bucket, one at a time (`results/logs/measure_update.log`).
3. `src/analyze.py` wrote `results/ANALYSIS.json`: per-bucket means and the arithmetic over them.

## Outputs
- `results/pir/COMPLETE.json`: `plan`, per bucket `runs` (per invocation: `warmup`, `database_dependent_offline_s`,
  `matrix_s`, `server_context_s`, `total_server_setup_s`, wall time, load average before and after, parity flags,
  input sha256) and `measured` (means of the three measured invocations), `summary`.
- `results/pir/<stage>_b<bucket>_rep<k>/{PLAN,READY,SERVER,VERIFIED}.json` (k = 0 is the warmup),
  `results/pir/<stage>_b<bucket>_COMPLETE.json`, `results/pir/PLAN.json`.
- `results/ANALYSIS.json`: labelled `measured` or `arithmetic`: per-bucket means (cluster 260.59 s offline, 278.73 s
  total setup; text 72.64 and 106.47 s), one update (six buckets: 999.70 s offline, 1,155.62 s total setup in
  sequence), the full rebuild of all 240 buckets, and further arithmetic (update rate of one server, insertions,
  capacity padding, the footprint of one record).
- `results/geometry/GEOMETRY.json`, `GEOMETRY2.json`.

1,155.62 s = 3 x 278.73 + 3 x 106.47: the total setup (matrix + server context + offline precomputation) of the six
buckets, summed as if they ran one after the other. Table 7 prints the offline part of other buckets of the same
shapes (267.15 and 73.49 s, series B); with those, six buckets would take 1,021.9 s offline.

## Checks made during the run
- Every invocation passed the harness's full response field parity and recovered-record byte parity against the
  MODIFIED records, so the measured preprocessing ran over the updated data (`parity_pass`, `record_byte_parity`).
- The actor binary's hash is asserted before the run; the source store, directory and old and new record hashes
  are recorded in `PLAN.json`, and the new record differs from the old one with the same width.

## Known limits
- One update, one run of three measured invocations per bucket; wall-clock times of the server's own timers on four
  cores.
- The six buckets were preprocessed one after the other; 1,155.62 s is their sum, not the time of a parallel
  re-preprocessing.
- `ANALYSIS.json` also holds arithmetic from two other parts of the same job that are not included (a split of the
  offline time into the SimplePIR hint and the packing precomputation measured with a separately compiled copy of the
  actor, and an insertion study on the NQ embeddings); no paper item uses them.

## Not included
The modified bucket files, the stores, the client-side memory traces and logs of each invocation (`CLIENT.json`,
`ISOLATED_MEMORY.json`, `client.log`, `server.log`), the split and insertion parts of the job.
