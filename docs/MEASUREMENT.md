# Measurement protocol

All measurements ran on the server described in `env/README.md` (2 x Intel Xeon Gold 6448H, 64 physical cores, the
SMT sibling of core c is core c + 64); the two Tiptoe quality runs on a second machine (`env/README.md`) contribute no
time. This document says, for every cost number of the paper, what was measured, how,
and what is arithmetic over measured parts. The experiment READMEs give the files; quality timings are at the end.

## General rules

- **No end-to-end search was timed.** For every system, the cost of one search is the number of bucket queries the
  search issues (a public constant of the protocol and its parameters, `configs/pir.json`) times the measured cost of
  one bucket query of each PIR database. This holds for ENCORE and for every baseline. Network transmission is neither
  measured nor modelled: client and server run on the same machine as two processes connected by a local Unix socket.
- **Communication** per bucket query = request + response as serialized by the driver. With record width w bytes,
  limbs = (8w + 14) // 15 and the public `dim0` of the database (`configs/pir.json`): request = 294,912 + 8 dim0 bytes
  (a fresh 98,304-byte key, a 196,608-byte RGSW ciphertext and the 8 dim0-byte query row) and response =
  ceil(limbs / 2048) x 12,288 bytes. The driver's 8-byte frame headers are not counted. The driver checks that message
  sizes were identical across the measured requests of a database.
- **Units.** KiB = 2^10, MiB = 2^20, GiB = 2^30, TiB = 2^40 bytes. *core-s* = CPU seconds. The column headers of each
  table say whether a number is CPU time or elapsed time; the series below say which.
- **Fresh keys.** Every request generates and sends new keys; no key is reused across requests or searches. Only the
  public packing parameters of InsPIRe, which do not depend on any key, are computed once per process.
- **Correctness of every response.** The client writes each recovered record; the harness compares the decrypted
  response field by field and the recovered record byte by byte with the database (`VERIFIED.json` in the result
  folders). Every request behind the paper's cost tables passed both checks.
- **The machine was shared.** Other users' jobs ran during the measurements; their load was not under our control.
  Which numbers are single runs is stated per series.

## The PIR measurement driver

`experiments/inspire_driver/` holds the driver (`inspire_actor.rs`), its build and its records. One run measures one
bucket of one PIR database:

1. A server process (pinned with `taskset`) loads the bucket's records, encodes them into InsPIRe plaintexts (15-bit
   limbs), preprocesses the database, and writes `READY.json`.
2. A client process (pinned to other cores) never reads the database. For each target record it creates fresh keys,
   builds and serializes the request, sends it, receives the response, and decrypts and decodes the record.
3. The first request is a warmup and is excluded.

The driver records per request the client step times (key and query generation, serialization, ciphertext recovery,
decryption, decoding), the client-clock time of the whole round, the server's deserialization, evaluation and
response-encoding times, request, key and response bytes, and memory snapshots. Harnesses add CPU time from the
scheduler statistics of each process (series A, D).

## Series A: one PIR backend for every system (2026-11-19)

Tables 4, S18, S20, S21; the first-stage sizes of Table 8; the bucket counts and minima of Section 6.3; the document
rounds of Section 6.1; "about 232 server core-seconds" and "572 and 3,292" in Section 6.5; the cost multiples in the
abstract, introduction and conclusion. Folder: `experiments/pir_cost_same_backend`; Tiptoe's own scheme in
`experiments/tiptoe_first_stage_cost`.

- **What is measured.** For every PIR database of every system (PACMANN's graph records, each level of PILLAR's tree and
  its embedding blocks, ENCORE's cluster records, the 2 KiB document records), one bucket of the public batch layout:
  the fullest bucket of the layout built with the public hash family, filled with random records of the exact record
  width (`numpy.random.default_rng(20261119)`); for databases above 40 million rows a bucket of ceil(m + 4 sqrt(m))
  records with m = 3 rows / buckets. Message sizes and the cryptographic work do not depend on record contents.
- **Pinning.** Server on cores 24-27, client on cores 28-31, four threads each.
- **Requests.** One warmup, then ten distinct target records.
- **Server core-s** = on-CPU time of the server process during the evaluation of one request, summed over its threads
  from `/proc/<pid>/task/*/schedstat` sampled every 10 ms, mean over the ten requests; client core-s likewise.
  *Setup* = server on-CPU time from launch to `READY.json`; *peak memory* = the server's peak resident set at that point.
- **Repetitions.** The graph-record bucket of PACMANN was measured three times (the first pass and two repeats) because
  its server time moved by up to 25% between runs; its cells use the mean of the three for server and client time, and
  the first run for setup and memory. Every other bucket was measured in one run. Further repeats were started and
  stopped because other jobs loaded the machine; their partial outputs are kept apart
  (`experiments/pir_cost_same_backend/results/not_used_by_the_paper/`) and enter no number.
- **Per search.** MiB = sum over the system's databases of bucket queries x (request + response) / 2^20; server
  core-s = sum of bucket queries x server core-s per bucket query. `tools/tables/table_swap_*.py` show the arithmetic.
- PACMANN and PILLAR are not executed on InsPIRe: their access patterns are costed on InsPIRe buckets of their exact
  record widths and counts.

## Series B: per-bucket measurements on NQ with real records (September 2026)

Table 7; Table S19; the sums of supplement C.7 (229.08 s server evaluation, 31.46 s client, 54,821.30 s preprocessing).
Folder: `experiments/pir_buckets_nq`.

- **What is measured.** One real bucket of each public shape of ENCORE on NQ (cluster records at p = 64 and p = 128,
  candidate documents at R = 32, final documents at K = 10), with the records of the NQ store.
- **Four-core group (Table 7, first group of S19).** Server on cores 24-27, client on 28-31, four threads each; one
  warmup, then three targets.
- **Sixty-core group (other groups of S19).** A separate control: server on cores 0-59, client on 60-63; one warmup,
  then 30 targets x 3.
- **Elapsed times only** (no CPU time in this series): *server evaluation* = `server_evaluate_and_response_encode_s`;
  *client* = the sum of the six client step times, excluding the wait for the server; *wall* = the client-clock round;
  *server preprocessing* = the database-dependent offline step only.
- **Known bias.** The harness polled the server's memory every 0.2 s during setup; a control run without polling took
  243.19 s against 266.74 s for the offline step of the NQ cluster bucket (means of the two non-warmup repetitions,
  `experiments/server_cpu_and_client_time/results/parallel_setup/step2_control/CONTROL.json`), so the preprocessing
  times of this series are about 10% high. The preprocessing sum of C.7 inherits it.
- The sums of C.7 multiply the Table 7 means by 192 cluster and 48 text buckets: sequential sums, not timings.

## Series C: communication as designed (2026-11-03)

Tables S15, S16, S17. Folder: `experiments/communication_as_designed`, with the Piano cost model of
`experiments/baselines_pillar`.

- PACMANN and PILLAR on their own PIR (Piano): online traffic from the systems' reports and measured message shapes,
  and the amortized traffic of streaming the database to rebuild hints once per epoch.
- ENCORE and the document rounds: one fullest bucket per shape, one warmup and three requests, four plus four cores per
  corpus (corpora ran in parallel), random cluster records (`default_rng(20261103)`) and real 2 KiB text records; five
  cluster shapes that failed to start were rerun on cores 32-47 (server) and 48-51 (client). Only sizes enter the tables.
- *Online* = bucket queries x (request - key + response); *Pre.* = bucket queries x key (keys can be generated before
  the query is known); *Epoch* = amortized hint streaming.

## Series D: single numbers from September runs

| Number (where) | Definition | Folder |
|---|---|---|
| about 225 server core-s per search; 1.062 and 0.432 core-s per cluster and text bucket (C.7) | mean server on-CPU seconds per request over 90 requests (30 targets x 3 passes after one warmup) of one bucket, server on cores 24-27 (memory bound to NUMA node 0), client on the SMT siblings 88-91, scheduler statistics sampled every 50 ms; 225 = 192 x 1.062 + 48 x 0.432 | `server_cpu_and_client_time` |
| at least 1.53 s (6.5) | slowest single cluster answer (1.0913 s) plus slowest single text answer (0.4408 s) in that run: arithmetic that assumes one uncontended worker per bucket, not a measured latency | `server_cpu_and_client_time` |
| client 5.17 s, 1.24 s with keys generated ahead (6.5) | per stage, the elapsed time to generate all requests plus the time to decode all answers on four threads (cores 28-31, four servers on 32-47), summed over the cluster and text stages; excludes the one-time public context (4.91 and 4.94 s), server time, transport and the SAQ ranking | `server_cpu_and_client_time` |
| PACMANN on Piano 0.59 core-s (6.5) | PCA-192 with the corrected batching; CPU time (`CLOCK_PROCESS_CPUTIME_ID`) around the server's query handler, cores 24-31 with eight Go threads, mean of 400 searches per run, mean of three runs (0.5900, 0.5833, 0.5895); excludes the K = 10 round | `server_cpu_and_client_time` |
| 1,155.62 s per in-place document update (6.5) | total setup (loading, context and offline preprocessing) of three cluster and three text buckets in a separate run (3 x 278.733 + 3 x 106.473 s), cores 24-27 / 28-31, four invocations per bucket with the first discarded; one changed record per bucket | `corpus_update` |

The paper therefore gives three values for the server time of one NQ search: 229.08 s (series B, elapsed, sum over
Table 7), about 225 core-s (series D, CPU time) and about 232 core-s (series A, CPU time, the value used in the
comparison). They measure the same work in different runs with different timers.

## Tiptoe's first stage

`experiments/tiptoe_first_stage_cost`: Tiptoe's own test binary under `numactl --membind=1 taskset -c 56-63`, the
measured phase on core 56 with one Go thread, 20 queries after one warmup; MS MARCO and MIRACL on 2026-11-19, NQ on
2026-09-27 with the same settings. Server time = CPU time (`CLOCK_PROCESS_CPUTIME_ID`) of the hint-token call plus the
ranking call (NQ: 10.72 s and 0.12 s); communication = token and online messages. The K = 10 document round is added
from series A.

## Timings in the quality experiments

- Table S5 (reranker sizes): five queries after a warmup, on four CPU cores or one L40S GPU, tokenization included, on
  the candidates of the first clustering seed; a separate harness from the client replay.
- Client components of Section 6.5 (embedding 0.039 s, selection and rotation 0.010 s, SAQ scan 0.056 s, cross-encoder
  0.802 s): four pinned cores, three queries, excluding PIR, networking, model loading and fixture preparation.

## What no series measures

End-to-end latency of a search for any system; network time; concurrent clients; the cost of the image fetch of the
text-to-image workload (its quality is reported, its cost is not).
