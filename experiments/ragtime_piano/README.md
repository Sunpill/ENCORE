# RAGtime-PIANO: the released Piano backend, and Piano on ENCORE's cluster layout

Written for the artifact release; it is not part of any measured pipeline. The files under `src/` and `results/` are
copies of what ran (server paths replaced by `/encore/...`); `patch/transport_limit.diff` was written for the release
from the two as-run source copies.

## What this is

Two measurements of client-preprocessing PIR (Piano) behind Supplement C.6 and one sentence of Supplement C.4.

1. The public Piano backend of RAGtime-PIANO (januszewicz2026ragtime), built from its released tree and run on
   synthetic databases of known content, one 8 KiB record per vector: a correctness gate at n = 4,096, 1,048,576 and
   2,681,468 (20 requested records each), an overflow test at n = 4,096 (700 requested records against an epoch of 532
   accesses), and the hint, epoch budget, setup time and setup traffic that the client reports at n = 1,048,576
   (released build) and n = 2,681,468 (released build with the transport limit raised). Its homomorphic centroid stage
   was not built and no retrieval quality was measured.
2. The official Piano code on ENCORE's own padded NQ cluster layout: 4,096 synthetic records at the width of an SAQ1,
   SAQ2 or FP32 cluster record, three repetitions each.

## Paper items

- Table S14 (`table_ragtime.tex`), columns n = 1,048,576 -> `results/n1m/`, n = 2,681,468 -> `results/nqscale/`:
  - Epoch budget -> `client.log` "totalQueryNum N"
  - Local sets, Backup sets -> `client.log` "Local Set Num A, Local Backup Set Num B"
  - Hint (GiB) -> `client.log` "Local Storage Size X MB", X / 1024 (see the next section)
  - Client peak (GiB) -> `nqscale/time_rss.log` "Maximum resident set size (kbytes): 5252096", / 2^20 = 5.01
  - Database (GiB) -> "DBSize n" of `client.log` times "Entry Size 8192 Bytes" of `server.log`, / 2^30
  - Setup (s) -> `client.log` "Setup Phase took T ms" / 1000
  - Setup streamed (MiB) -> `client.log` "Setup Phase Comm Cost Y MB"
  - Caption: 8 KiB records -> `server.log` Entry Size; budget floor(sqrt(n) ln n) -> reproduces totalQueryNum at both
    sizes; transport constant 12 -> 96 MiB -> `patch/transport_limit.diff`
- Supplement C.6:
  - 2.68M records, 2.34 GiB hint, 20.46 GiB database, 24,238 accesses per epoch, 45.9 s per setup -> `results/nqscale/`
  - about 65,500 records per search -> 100 probes x 2,681,468 / 4,096 (the cited RAGtime-PIANO layout), arithmetic
  - all twenty requested records matched at n = 4,096, 1,048,576, 2,681,468 -> `results/{gate4096,n1m,nqscale}/GATE.json`
  - overflow: epoch 532, 700 requested, 532 correct, 168 dropped, normal completion -> `results/gate_overflow/GATE.json`,
    `client.log` ("totalQueryNum 532", "Finish Online Phase with 532 queries")
  - resident set 5.01 GiB, 2.14 times the hint -> `nqscale/time_rss.log` over the Local Storage Size of `nqscale/client.log`
  - 2.16 to 2.18 on our cluster layout -> `piano_on_cluster_layout/audit/VERIFIED.json`, NQ rows, `client_peak_rss_bytes`
    / `hint_bytes` (see Known limits)
  - released build completes at the smaller size and fails at the larger -> `results/n1m_launch.log` ("client exit 0"),
    `results/nqscale_launch.log` ("client exit 1")
  - 12,582,912-byte limit, 96 MiB, two lines -> `patch/transport_limit.diff`
  - 16,471,425-byte chunk -> only the comment of `src/ragtime/run_nq_mod.sh` (see Known limits)
  - 654.7 vectors per cluster against our capacity-padded 982 -> 2,681,468 / 4,096, and `cluster_capacity` of
    `piano_on_cluster_layout/RESULTS.json`
  - 4,096 records, 1.69 GiB hint against a 0.91 GiB database, about four searches per epoch ->
    `piano_on_cluster_layout/audit/VERIFIED.json`, NQ SAQ2 rows (`hint_bytes`, `streamed_db_bytes`, `epoch_queries` = 532,
    over p = 128 cluster records per search)
- Supplement C.4: hints of 0.97, 1.69 and 21.25 GiB for SAQ1, SAQ2 and FP32, 532 accesses per epoch ->
  `piano_on_cluster_layout/audit/VERIFIED.json`, NQ rows.

`tools/tables/table_ragtime.py` and `tools/claims/crossmodal_lateinteraction.py` recompute all of these.

## How the hint sizes of Table S14 are obtained, and what the client prints

The client prints its persistent storage itself. At n = 1,048,576 (`results/n1m/client.log`):

```
Every Local Set Size 8216 bytes
Every Local Backup Set Size 8200 bytes
Local Set Num 77824, Local Backup Set Num 49152
Local Storage Size 1378.53125 MB
```

and at n = 2,681,468 (`results/nqscale/client.log`) 159,744 sets, 73,472 backup sets and "Local Storage Size
2400.77734375 MB". The client's "MB" is bytes / 1024 / 1024, and the bytes are
A x 8,216 + B x 8,200 + B x (8 + 8,192): the parity sets (a record plus 24 bytes), the backup sets (a record plus 8
bytes) and one replacement database record with its 8-byte index for every backup set. `table_ragtime.py` recomputes
the printed value from the printed counts and sizes and asserts that they agree. The Hint column is the printed value
/ 1024: 1.35 and 2.34 GiB. Multiplying the set counts by 8 KiB instead, without the per-set headers and the
replacement records, would give 0.97 and 1.78 GiB; that accounting is incomplete. The full accounting, applied by the
official Piano client to our cluster records, gives the `hint_bytes` of the cluster-layout audit (Local Storage Size of
each run's `output.txt`).

"Client peak" is a different quantity: the resident set of the client process, measured by `/usr/bin/time -v` in a
second run of the same n = 2,681,468 case (`src/ragtime/run_nq_rss.sh`).

## Variants

| | RAGtime-PIANO backend | Piano on ENCORE's cluster layout |
|---|---|---|
| Code | github.com/nd-dsp-lab/Piano-PIR-RAG-MODIFIED, commit `34a61a4bed5f6303146247ebbb51bdd4dcdc8a0f` | github.com/wuwuz/Piano-PIR-new, revision `f7107cfadc15a0ac3df20f0bc64f126bf359b702` (`PLAN.json` `source_revision`) |
| Our changes | none at n = 4,096 and 1,048,576; at n = 2,681,468 the gRPC message limit 12 -> 96 MiB in client and server (`patch/transport_limit.diff`) | DBEntrySize = record width rounded up to 8 bytes, loopback bind, RPC limit derived from the chunk size, random seed logged (`PLAN.json` `modifications`, `run_piano_clusters.py`; hashes of the edited files in `nq_<repr>/ADAPTER.json`) |
| Records | n synthetic 64-character records in the compiled 8,192-byte entry (`src/ragtime_gate.py`) | 4,096 synthetic records of 137,488 (SAQ1), 239,616 (SAQ2) or 3,020,640 (FP32) bytes, the NQ cluster widths 137,484 / 239,612 / 3,020,636 rounded up to 8 |
| Requests | k indices sampled with seed 20260923 (`gate_list.json`): k = 20; k = 700 for the overflow test | one epoch, 532 queries per run |
| Threads | client `-thread 8` (gates), `-thread 16` (n1m, nqscale) | client 1 thread, server GOMAXPROCS = 2 |
| Runs | one per case; the n = 2,681,468 case once more under `/usr/bin/time -v` | three repetitions per representation |

## Inputs

- RAGtime-PIANO's Piano backend at the commit above; each run directory receives the released `config.txt`
  (contents `90301 1211212`; the client logs DBSeed 1211212). sha256 of the two edited files in the as-run copies:
  `client_new/client_new.go` released `442e97774590c44820dfcff84dd2862ba57d48363f1442947de397a00eeae712`, modified
  `57aedf01d44766476694b67f765eb8e70a4eba29c525e0c6b980aa96c7235a0b`; `server/server.go` released
  `361fb14c94e27db1adbb010cedfd4902c4b730063dad24159ea601fb54d09e6f`, modified
  `74b062bcea057bda19ec44d0a76c5867adf77ee68e14291f3ab08ec29fabaef7`. Applying `patch/transport_limit.diff` to the
  released pair gives the modified pair.
- Piano-PIR-new at the revision above; the record counts and widths of ENCORE's padded NQ cluster layout as recorded in
  `piano_on_cluster_layout/RESULTS.json` (`config`: N = 2,681,468, 4,096 records, capacity 982, `record_bytes`,
  `source_prepared_sha256`).
- No corpus text, embedding or model: every database is synthetic.

## How it ran

RAGtime-PIANO (`src/ragtime/`, `src/ragtime_gate.py`), on the loopback interface:
1. `python3 ragtime_gate.py make <dir> <n> <k>` writes `db.txt`, `gate_list.json` and `expected.json`; the released
   server and client then run in that directory: `run_gate.sh <dir> <n> [port]` for `gate4096` and `gate_overflow`
   (the `make` calls for these two are not in a script; their files show n = 4,096 and k = 20 and 700), `run_1m.sh`
   (n = 1,048,576) and `run_nqscale.sh` (n = 2,681,468, released build; the client exits with status 1).
2. `run_nq_mod.sh`: n = 2,681,468 with the binaries built from the patched tree (`results/nqscale/client.log`,
   `server.log`).
3. `run_nq_rss.sh`: the same case under `/usr/bin/time -v` (`time_rss.log`, `server_rss.log`).
4. `python3 ragtime_gate.py verify <dir>` writes `GATE.json`.
The stdout of steps 1 to 3 is in `results/<case>_launch.log`. The build commands of the four binaries are not recorded.

Piano on the cluster layout (`src/piano_on_cluster_layout/`): `run_piano_clusters.py <campaign> <out>` copies the
Piano tree per configuration, applies the four changes, builds with Go (GOMAXPROCS = 2), and runs server and client
three times for each of six configurations (NQ and HotpotQA; SAQ1, SAQ2, FP32), writing `PLAN.json`, `RESULTS.json`
and `COMPLETE.json`; `audit_piano_clusters.py <run> <out>` checks every client log against its recorded sha256,
re-derives the reported fields and writes `audit/VERIFIED.json` and `audit/measurements.csv`.

Hardware: the shared measurement server (machine description in `env/README.md`). The
RAGtime-PIANO scripts do not pin CPUs; the cluster-layout builds ran under `taskset -c 48-51`
(`go build -o <role>_bin`) and their processes with the thread settings above. Times (Setup in Table S14) are those
the clients print, from single runs.

## Outputs

- `results/<case>/client.log`, `server.log`: the logs of the two processes; `output.txt`: the client's standard output;
  `config.txt`; `gate_list.json` (requested indices), `expected.json` (their source records), `GATE.json` (requested,
  recovered, matched, first mismatches, extra indices).
- `results/nqscale/time_rss.log`, `server_rss.log`: the `/usr/bin/time -v` run.
- `results/<case>_launch.log`: what the run scripts printed (database size, epoch budget, exit codes).
- `piano_on_cluster_layout/PLAN.json` (configurations and changes), `RESULTS.json` (18 runs: configuration, reported
  fields, client-log sha256, resources), `COMPLETE.json`; `nq_<repr>/ADAPTER.json` (entry bytes, sha256 of the edited
  files); `nq_<repr>/rep<k>/output.txt` (client stdout), `server.log`, `client_resources.txt` (`/usr/bin/time -v` of
  the client), `VERIFIED.json`; `audit/VERIFIED.json` and `measurements.csv`: one row per run with N, entry bytes,
  epoch queries, hint bytes, streamed database bytes, times and client peak RSS.

## Checks made during the run

- The client's own correctness check is commented out in the released code, so `ragtime_gate.py verify` compares
  every recovered record with its source: 20 of 20 at each of the three sizes. Overflow case: 532 of 700 recovered,
  all 532 equal to their source, 168 missing, while the client logs "Finish Online Phase with 532 queries" and exits 0.
- `table_ragtime.py` asserts that the printed Local Storage Size equals the bytes recomputed from the printed set
  counts and sizes.
- `audit/VERIFIED.json`: status PASS; every client log matched its sha256 and every reported field was re-derived.

## Known limits

- The size of the chunk on which the released build failed, 16,471,425 bytes, is not in a raw file. `run_nq_mod.sh`
  deletes `client.log` and `server.log` before rerunning the case in the same folder, so the logs of the failed run are
  gone; what remains of it is its exit status in `nqscale_launch.log`. The value survives only in a comment of that
  as-run script (`src/ragtime/run_nq_mod.sh`).
- Each RAGtime-PIANO case ran once.
- The "2.16 to 2.18" of Supplement C.6 is reproduced by the median of the three repetitions per representation on NQ
  (SAQ1 2.1589, SAQ2 2.1740, FP32 2.1764), and also by the first repetition alone; the means over the three
  repetitions are 2.169 to 2.174, all 2.17.
- The fetch count of about 65,500 records per search is arithmetic over the layout of the RAGtime-PIANO paper (4,096
  clusters, 100 probes) and NQ's mean cluster occupancy, not a measured search. That the client's vector path decodes
  a record as 768 doubles is read in the released source, not measured.
- The cluster-layout runs serve synthetic records of the layout's counts and widths over the loopback interface.
- `RESULTS.json` and the audit also hold the HotpotQA runs; their run folders are not copied, since no paper item uses
  them.

## Not included

`db.txt` of every case (synthetic; `ragtime_gate.py make` regenerates it), the `client.log` of each cluster-layout
repetition (about 0.6 MB each; its sha256 is in `RESULTS.json`, its summary lines are in `output.txt`), the Piano and
RAGtime-PIANO source trees, the Go caches and all binaries.
