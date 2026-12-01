# InsPIRe measurement driver ("actor")

## What this is
The program through which every InsPIRe measurement of the paper was taken: one bucket of a PIR database is
preprocessed by a server process and queried by a client process. It is a derivative of the command-line driver
`src/bin/inspire.rs` of InsPIRe (github.com/google/private-membership, `research/InsPIRe`, commit
`037b451d7bb05e016d444f4fe98e0b3565a7fae1`, recorded as `build.git_head` in `results/build/inspire_build_audit.json`).
This folder holds the driver source, its two ancestors and two later variants, the build function and build
records, the cache gate that checked the change, and the Python harness (`warm_minimal.py`) that launches the two
processes and checks their outputs. The experiments of the cost group (`pir_cost_same_backend`, `pir_buckets_nq`,
`communication_as_designed`, `index_download_and_scaling`, `server_cpu_and_client_time`, `corpus_update`) all use the
binary built from `src/inspire_actor.rs`.

## Paper items
- Section 6.1, InsPIRe parameters (ring dimension 2^11, ciphertext modulus about 2^56, plaintext modulus 65,535) ->
  `src/inspire_actor.rs`, `params_rgswpir_given_input_size_and_dim0` (called by `main`); `tools/claims/cost.py`,
  id `sec6.1-inspire-parameters`.
- Section 6.1, "We change only its command-line driver, which reuses packing tables across calls and encodes, checks
  and times each request; every request carries fresh keys" and "the client and server run as separate processes on
  the same physical server, connected by a local socket" -> this README, sections "What the driver does" and "Notes on
  the paper's wording".
- Supplement C.7, "invertible 15-bit record encoding at plaintext modulus 65,535", "Fresh key material is serialized
  per bucket" -> `src/inspire_actor.rs` (`encode_record_15`, `decode_record_15`, `serialize_everything`);
  `tools/claims/cost.py`, id `c7-record-codec`.
- Every InsPIRe number of Tables 4, 7, 8, S15 to S21 and of Sections 6.1, 6.3, 6.5 -> the binary built from
  `src/inspire_actor.rs` (sha256 below), through the experiments named above.

## Variants

### What the driver does
One binary, two roles (`--role server`, `--role client`), two processes on the same machine connected by a Unix
domain socket (`--socket`); every message is an 8-byte little-endian length followed by the payload. The harness
pins the processes with `taskset` and sets `RAYON_NUM_THREADS`, `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS` and
`MKL_NUM_THREADS`. In the main measurements (series A, series B four-core group, series C, corpus update) the server
runs on cores 24-27 and the client on cores 28-31 with four threads each (`warm_minimal.run_case`); other layouts are
listed in the README of each experiment. Both processes compute the parameter set from `--record-count`,
`--record-bytes` and `--dim0` with `params_rgswpir_given_input_size_and_dim0` (poly_len 2^11, plaintext modulus
65,535, t_exp_left 3, the interpolation degree chosen from the noise bound `max_interpolate_degree`).

Server (`fn server`):
1. Reads `--record-file` (record_count x record_bytes bytes), cuts every record into 15-bit limbs
   (`encode_record_15`; limb < 2^15 < 65,535) and places record `rid` at row `rid mod rows`, interpolation
   sub-column `(rid / rows) mod degree`, limb offset `(rid / (rows x degree)) x limbs`. Timer `matrix_s`.
2. `YServer::new_rgswpir` (upstream code: interpolates the database, builds the packing parameter sets
   `packing_params_set` once). Timer `server_context_s`.
3. `perform_offline_precomputation_simplepir` (upstream code). Timer `database_dependent_offline_s`.
4. Writes `READY.json` (pid, the three timers, a `/proc/self/smaps_rollup` snapshot), accepts one connection.
5. For each of `query_count + warmup_trials` requests: `deserialize_everything` with a clone of the cached
   `packing_params_set[poly_len]` (timer `server_request_deserialize_s`); `perform_online_computation_simplepir_and_rgsw`
   (upstream: first-dimension product, packing-key expansion, InspiRING packing, RGSW step, modulus switching; timer
   `server_evaluate_and_response_encode_s`); writing the response frames (timer `server_response_write_s`);
   `response_bytes` = sum of the response blob lengths. Its per-request report goes back as one more frame, after
   the client has stopped its clock.
6. Writes `SERVER.json` (per-request timers and bytes, a final memory snapshot).

Client (`fn client`):
1. Builds the public `PackParams` once (timer `client_public_context_s`, about 5 s); it is not rebuilt per request.
2. Per request (first a warmup with the first target, then each target of `--target-records` once), with the
   round clock started before step (a): (a) `Client::init` (`client_init_s`); (b) a fresh secret key, fresh packing
   keys (`PackingKeys::init_full` from the cached PackParams), the RGSW encryption of the column selector, the
   first-dimension query and its packing (`client_query_generate_with_fresh_keys_s`); (c) `serialize_everything`
   (`client_request_serialize_s`); (d) writing the request and reading every response frame
   (`client_request_write_until_response_received_s`: includes the server's work and the socket transfer); (e)
   `recover_how_many` (`client_response_recover_ciphertext_s`); (f) decryption (`client_decrypt_s`); (g) decoding the
   target's 15-bit limbs (`client_bytes_decode_s`); the round clock stops here (`warm_single_bucket_wall_s`).
   Outside the clock it reads the server report, hashes the key part of the request (`public_key_fingerprint64`),
   writes `trial_<k>.fields.u64` (every decrypted field) and `trial_<k>.recovered.bin`, and takes a memory snapshot.
3. Byte counters per request: `request_bytes` = the serialized request = packing-key bodies (t_exp_left x poly_len x 2
   u64 = 98,304 B, reported as `key_bytes`) + the packed query row (dim0 u64 = 8 x dim0 B) + the RGSW body (196,608 B),
   so 294,912 + 8 x dim0 B; `response_bytes` = ceil(limbs / 2048) x 12,288 B. The 8-byte frame headers are not counted.
4. Writes `CLIENT.json`.

`warm_minimal.run_case` (this folder's `src/warm_minimal.py`, the same file in every experiment) starts the server,
waits for `READY.json`, starts the client with min(records, distinct) evenly spaced targets
(`round(i (n - 1) / (count - 1))`), and afterwards `verify` checks every request: the decrypted fields equal the
15-bit encoding of every record of the bucket that shares the target's row and sub-column (full response field
parity), the recovered bytes equal the target record (byte parity), all key fingerprints differ (fresh keys per
request), request >= key > 0, and the client's and server's response byte counts agree. It also polls
`smaps_rollup` of both processes every 0.2 s (`memory_monitor.ProcessTreeMemory`) and limits the address space to
48 GiB. The CPU-time harness of series A (`experiments/pir_cost_same_backend/src/ours_cpu.py`) runs the same two
commands and the same `verify`, without the 0.2 s polling, and adds a 10 ms schedstat sampler.

### Lineage of the driver and its variants
Line endings: files written on the workstation have CRLF line endings; a sha256 "with LF" is the hash after
replacing CRLF by LF.

| file | sha256 | what it is |
|---|---|---|
| upstream `src/bin/inspire.rs` (commit 037b451, not in this folder) | d4e789be... (LF) = be58237d... (CRLF, the value quoted in the derivatives' first line) | InsPIRe's own command-line driver |
| `src/inspire_record_measured.rs` | 05428baa... | 2026-09-16: one process; stores arbitrary records with the 15-bit codec, checks parity, adds phase timers |
| `src/inspire_record_cached.rs`, `src/inspire_record_cached.diff` | 1fcc2d70... | the same with the packing parameters built once and passed to `deserialize_everything` instead of `PackParams::new` per request, and warmup trials; the diff is against the measured file |
| `src/inspire_actor.rs` | 0db62300... (CRLF) = 7a6baa48... (LF) | the actor; `src/build_sources.py` assembles it from `inspire_record_cached.rs` and `src/actor_tail.rs` |
| `src/variants/inspire_actor_probe.rs` | c82d45f7... | `src/variants/make_probe.py` adds to the actor a memory accounting (`COURIER_MEMPROBE`) and a role `batchclient` that generates and decodes all bucket requests of a stage on 1 or 4 threads; server and cryptographic code unchanged |
| `src/variants/inspire_actor_pre.rs` | 9b0e6443... | the probe plus a role `preclient`, which generates the keys before the query is known |

`SOURCE_PROVENANCE.json` of the September run (a record of that run, not included) gives `derivative_sha256`
7a6baa48... while `BUILD.json` records `source_sha256` 0db62300...: they are the same text, the first with LF and the second with CRLF line endings
(`build_sources.py` ran on the workstation, whose text mode writes CRLF; reassembling the file from the two inputs
reproduces both hashes).

Comparing `inspire_actor.rs` with upstream (LF): the server code (`impl RGSWPIR for YServer`: database interpolation,
offline precomputation, online computation; 300 lines) and the parameter functions are identical; `serialize_everything`
additionally returns the number of key bytes; `deserialize_everything` takes the cached packing parameters; `main` is
replaced by the two roles.

Which measurement used which binary:
- `inspire_actor`, binary sha256 `6e6010abc7b8499e205a0e2f0084e86af2e110ea10a6f0d7b6cc149cda9c87c8`
  (`results/build/compile_preflight_v1`): every bucket measurement of series A, series B, series C, the L-sweep
  shapes, the online waves of 2026-09-25 (1.062 / 0.432 core-s, 1.53 s), the corpus update (1,155.62 s) and the
  servers of both client-batch runs. Each harness checks this hash before measuring.
- `inspire_actor_probe`, binary d5804a84... (`results/build/probe`): the client of the 2026-09-25 client batches and
  the memory probe; neither result is printed in the paper.
- `inspire_actor_pre`, binary 17e87a72... (`results/build/pre`): the client of the 2026-09-27/28 runs behind
  "5.17 s on four cores, or 1.24 s when its keys are generated ahead of the query" (Section 6.5).
- Not in this folder because no paper number used them: `inspire_actor_instrumented.rs` (2026-09-24, splits the
  offline time into the SimplePIR hint and the rest) and a variant of 2026-09-17 that reads targets from stdin (a
  PACMANN-on-InsPIRe gate).

## Inputs
InsPIRe at commit 037b451d7bb05e016d444f4fe98e0b3565a7fae1, built with `cargo build --release` on the server; the
rlibs the actor links against and their sha256 are listed in `results/build/compile_preflight_v1/BUILD.json`
(inspire, spiral_rs, clap, log, rand, rand_chacha, env_logger, serde_json).

## How it ran
1. `python build_sources.py` (workstation) wrote `inspire_actor.rs`.
2. `compile_preflight.py --out compile_preflight_v1` (server, 2026-09-17) called `run_actor_bench.compile_binary`:
   `rustc --edition=2021 --crate-name inspire_actor -C opt-level=3 -C target-cpu=native -L dependency=<InsPIRe>/target/release/deps
   -L native=<InsPIRe>/target/release/build/inspire-da9f60cef11153e4/out -l stdc++ inspire_actor.rs -o inspire_actor
   --extern inspire=... --extern spiral_rs=... --extern clap=... --extern log=... --extern rand=... --extern rand_chacha=...
   --extern env_logger=... --extern serde_json=...` with rustc of toolchain `nightly-2024-02-07`
   (`results/build/compile_preflight_v1/BUILD.json`, `compile.log`: four warnings, no error).
   `compile_preflight.py` pins itself to core 69 (`os.sched_setaffinity(0, {69})`), and `compile_binary` passes the
   folder `target/release/build/inspire-da9f60cef11153e4/out` of our InsPIRe build to the linker as a native search
   path: the output folder of the InsPIRe crate's build script, whose suffix cargo derives from the build. On another
   machine, look up the name of the `inspire-*` folder with an `out/` in your build and change the core and the folder
   name in the relocated copy. Twelve scripts carry a copy of `compile_binary` with that folder name (the
   `run_actor_bench.py`, `warm_minimal.py` and `warm_cores.py` files of `inspire_driver`, `pir_cost_same_backend`,
   `pir_buckets_nq`, `server_cpu_and_client_time`, `communication_as_designed`, `index_download_and_scaling`,
   `corpus_update`, `colbertv2_private` and `lateon`), but only `compile_preflight.py` and `run_actor_bench.py` of this
   folder call it; the measurement harnesses read the binary that a build record (`COMPLETE.json`) names and assert
   its sha256.
3. The variants were compiled with the same command and rlibs, the source path swapped
   (`src/variants/build_probe.py`, `src/variants/build_pre.py`; records in `results/build/probe`, `results/build/pre`).
4. The cache gate (`src/cache_gate/run_gate.py`, 2026-09-16) ran `inspire_record_cached` on one cluster and one text
   bucket and checked parity (`results/cache_gate`).

## Outputs
- `results/build/compile_preflight_v1/BUILD.json`: compile command, rlib sha256, source and binary sha256.
  `COMPLETE.json`: status and binary hash that every harness checks. `compile.log`: compiler output.
- `results/build/inspire_build_audit.json`: the earlier record-gate build (2026-09-16) with the InsPIRe git head and
  the upstream source hash.
- `results/build/probe/`, `results/build/pre/`: the same for the two variants.
- `results/cache_gate/`: `COMPLETE.json` (status per stage), per stage `VERIFIED.json`, `parity.json`,
  `measurement.json`, `gate.log`.

## Checks made during the run
- Every measurement: `warm_minimal.verify` (field parity, byte parity, distinct key fingerprints); its outcome is
  in the `VERIFIED.json` of each measured bucket in the other experiments.
- Every harness asserts the binary sha256 against `COMPLETE.json` before measuring.
- The actor runs `record_codec_selftest` (round trip of the 15-bit codec on 33 byte strings) at every start.
- Cache gate: PASS on a cluster bucket (one target) and a text bucket (three targets, one warmup).

## Known limits
- All timers in the driver are wall-clock (`Instant`). On-CPU seconds come from the harnesses (schedstat), not from
  the driver.
- The ciphertext moduli are `DEF_MOD_STR` of the InsPIRe crate at the pinned commit; this folder only shows the
  product 268369921 x 249561089 (2^55.89) that the driver uses in its noise bound.
- Per request the client copies the public packing parameters twice (in `PackingKeys::init_full` and in
  `serialize_everything(&mut packing_keys.clone(), ...)`; the server's two parameter sets occupy 335,642,624 B,
  `experiments/server_cpu_and_client_time/results/parallel_setup/step4/MEMPROBE_ALL.json`). A single-thread
  measurement of one search attributes 10.5 of 17.6 client core-seconds to these copies and their release
  (`experiments/server_cpu_and_client_time/results/baseline_x3/courier/COURIER_PRE_cl_a2_tx_a1.json`,
  `per_search_arithmetic.pre_1t.sub_cpu` against `rel_1t.online_cpu_s`). All client times in the paper include them.
- The 0.2 s `smaps_rollup` polling of `warm_minimal.run_case` lengthens the setup timers by about 9-10%
  (`experiments/server_cpu_and_client_time/results/parallel_setup/step2_control/CONTROL.json`).

### Notes on the paper's wording
1. Section 6.1, "We change only its command-line driver, which reuses packing tables across calls and encodes, checks
   and times each request". The packing parameters are reused (server: the set built at setup; client: one copy built
   before the first request); the driver is also split into a server and a client process, with the 15-bit record
   codec and parity outputs, phase timers and memory snapshots, and a dim0 chosen by the harness. The cryptographic
   code is upstream's.
2. Section 6.1, "the client and server run as separate processes on the same physical server, connected by a local
   socket". Every measurement behind the current numbers ran them that way, over a Unix domain socket; the
   single-process driver (`inspire_record_cached.rs`) was used only for measurements of 2026-09-16 that the paper does
   not use. The measured times include serialization and the local socket transfer, no network.
3. "every request carries fresh keys": each bucket request has a new secret key and new packing keys; the
   98,304-byte key is part of every upload.

## Not included
The InsPIRe checkout and its build directory, the compiled binaries (rebuild with the command above at the pinned
commit), the record files of the measured buckets (deleted after each measurement by the harness).
