# Tiptoe: released configuration and our adaptation on the text corpora

Written for the artifact release; it is not part of any measured pipeline. The files under `src/`, `results/` and
`logs/` are copies of what ran (server paths replaced by `/encore/...`); the patch under `patch/` was written for the
release from the as-run trees.

## What this is

How well Tiptoe (henzinger2023private) retrieves on our text corpora, run through its own cryptographic protocol, in two
configurations: as released (its TAS-B encoder and its own parameters) and adapted to our embeddings (the DenseOn vectors
that ENCORE uses, under Tiptoe's own transform). Each run is the private protocol: the client sends an encrypted query
for one cluster, the server computes encrypted scores, and the client decrypts the scores of that cluster and keeps the
top 100. A ranking file per run is then scored with the same scorer as every other system (own nDCG@10 and MRR@10,
Crecall@32, and nDCG@10 after the cross-encoder reranks the run's top 32). Wiki6M and AToMiC runs of the same adaptation
are in `experiments/wiki6m_infoseek` and `experiments/atomic`; MIRACL runs are in `experiments/miracl`. The per-search
cost of Tiptoe in the cost tables comes from `experiments/tiptoe_first_stage_cost` and the communication experiment,
not from these runs.

## Paper items

- Table 3, block "Released", row "Tiptoe", NQ -> `results/released_saq1img_1103/released/quality/ARMS.json`, arms `tiptoe_s1..3`
  (own nDCG@10, `cand_recall_per_query`); DBpedia, HotpotQA, FEVER, Climate-FEVER, MS MARCO ->
  `results/released_beir5_1103/<corpus>/quality/ARMS.json`, arms `tiptoe_s1..3`; MIRACL -> `experiments/miracl`.
- Table 3, block "Our adaptations", the Tiptoe row and its "+ CE" row, six BEIR corpora -> `results/seeds_pacimg_1103/<corpus>/quality/ARMS.json`,
  arms `tiptoe_s1..3` (`own_per_query`, `cand_recall_per_query`, `ce17m_per_query`); MIRACL -> `experiments/miracl`.
- Table 3, row "N (millions)", six BEIR corpora -> `results/seeds_pacimg_1103/<corpus>/tiptoe_s1/inputs/COMPLETE.json`, key `documents`.
- Section 4.1, "Tiptoe duplicates 20% of its documents" -> `results/followup_0917/baselines/inputs/nq/COMPLETE.json`
  (`files.tiptoe_rows.u32.bytes` / 4 against `documents`).
- Supplement C.4, oracle match on all 400 queries, PCA-192, five-bit slots -> `results/seeds_pacimg_1103/nq/tiptoe_s<k>/`
  (`tiptoe_results/queries.jsonl`, `inputs/tiptoe_plaintext_oracle.json`, `inputs/COMPLETE.json`).
- Supplement C.4, released MRR@10 15.65 -> `results/released_saq1img_1103/released/quality/ARMS.json`, arms `tiptoe_s1..3`.
- Supplement C.4, 0.144 s online stage -> `results/followup_0917/baselines/results/tiptoe_nq/queries.jsonl`, mean of `online_seconds`.
- Shares of exhaustive search, released-to-adapted gains, gaps to ENCORE: arithmetic over the Table 3 cells
  (`tools/claims/baselines_text.py`).
The modules `tools/tables/table_baselines_new.py` and `tools/claims/baselines_text.py` recompute all of these.

## Variants

| | Released | Adaptation |
|---|---|---|
| Encoder | `sentence-transformers/msmarco-distilbert-base-tas-b`, revision `b12d9352e776979147078a8975a4885042984fd1`, FP32, documents cut to their first 512 words and 512 tokens, no normalization (`src/followup_0917/baselines/source_v3/encode_tasb.py`; five corpora: `src/released_beir5_1103/src/encode_tasb_beir.py`, differences in `encode_tasb_beir.diff`) | `lightonai/DenseOn` snapshot `cb9947ebccb33862d24e3c7ca2edb25e51acd887`: the normalized FP32 vectors of ENCORE under its orthogonal rotation (the `sweep_prepared` inputs of the quality campaign) |
| Transform | Tiptoe's: PCA to 192 dimensions fitted on round(32 x) (population covariance, uncentered projection), then clip(round(z / 10), -16, 15): five signed bits (`prepare_ann_inputs.py`) | the same structure with the two constants re-derived for DenseOn: s0 = 354 in place of 32, and the divisor t chosen so that the five-bit records have the r.m.s. of Tiptoe's native records (1.33); t per corpus in `inputs/COMPLETE.json` (`t_native`) (`prepare_denseon_pca192.py`, per-corpus copies `prep_tiptoe.py`) |
| Clusters | k-means (faiss, nredo 3, niter 25) on round(32 x), 768 dimensions | k-means on round(s0 x) |
| Cluster count | 64 ceil(1280 N / 2,681,468 / 64): 1,280 NQ, 2,240 DBpedia, 2,560 HotpotQA, 2,624 FEVER and Climate-FEVER, 4,224 MS MARCO, 15,744 MIRACL | same rule, same counts |
| Probes, duplication | one cluster per query (largest inner product with the centroid); documents whose two nearest centroids are closer than the 20th percentile of that gap are stored in both | same |
| Ranking | decrypted integer scores, top 100 by (score descending, row ascending) | same |
| PIR backend | Tiptoe's own (underhood: SimplePIR with BFV-compressed hint) | same |
| Batching | not applicable | not applicable |
| Cross-encoder | own ranking only in Table 3 (the ARMS files also hold + CE values) | own ranking, and + CE: `cross-encoder/ettin-reranker-17m-v1` on the run's top 32 (first 2 KiB of each text) |
| Runs | k-means seeds 1234, 1235, 1236 (seed 1 = 1234) | k-means seeds 1234, 1235, 1236 |
| Queries | 400 per BEIR corpus (the same identifiers as ENCORE, `data/queries/beir_<corpus>_selected400.json`); MIRACL 799 | same |

## Inputs

- Corpora: the six BEIR corpora in the row order of the ENCORE campaign (`docs_ordered.jsonl`, not included), queries
  and judgments of the 400-query subsets (prepared by the quality experiment). `src/released_beir5_1103/src/verify_enc.py`
  checks that the encoded rows are the scorer's documents in the scorer's order.
- Tiptoe: https://github.com/ahenzinger/tiptoe.git, commit `ba7cae43ab8686328897aabd3b7f861622d8ac8a` (HEAD recorded
  in `results/followup_0917/baselines/SOURCES.json`); underhood `f053a81c63855e452fe0129302a6644b2d46d3ed`, SEAL
  `206648d0e4634e5c61dcf9370676630268290b59` (`BUILD_DEPENDENCIES.json`; the build includes `SEAL-4.1` and links
  `libseal-4.1`). The upstream `go.mod` names underhood by a pseudo-version that the Go toolchain rejects
  (DEPENDENCIES record: "invalid pseudo-version: does not match version-control timestamp"); the build therefore used a
  `replace` directive to a local checkout of the same underhood commit. The `go.mod` and `go.sum` of the tree that was
  built, with that directive, are in `src/tiptoe_go_modules/` (section "Toolchain and Go modules").
- Our additions to the Tiptoe tree, copied in by `cpu_job.py` (stage build): `matched_baseline_test.go` (test
  `TestMatchedBaseline`, into `search/protocol`) and `matched_binary.go` (into `search/corpus`); and the port offset of
  `patch/port_offset.diff` for the build of 2026-11-03.
- Cross-encoder: `cross-encoder/ettin-reranker-17m-v1`, snapshot `9e4aa35321a6dd1a43ca313f500c4b4f7cfb5cc6`; the scorer
  asserts 16,797,440 parameters (trained head).

## How it ran

Binaries (sha256 from the records):

| Binary | Source | Runs |
|---|---|---|
| `bin/tiptoe.test` of 2026-09-17, `23299c5f...` (`results/followup_0917/baselines/BUILD_VERIFIED.json`) | Tiptoe tree + the two added files (harness version `source_v13`) | released NQ, seed 1 |
| `tiptoe.test` of 2026-09-22, `8deedadacb...` (`results/seeds_pacimg_1103/build/sha.txt`) | the same tree and harness (`run_tiptoe_pca192.sh`) | adaptation seed 1 on NQ, MS MARCO, HotpotQA, FEVER |
| rebuild on a second machine, `2eec82c9...` (`results/beir4_baselines_1103/<corpus>/tiptoe/tiptoe19_run.txt`) | validated rebuild (its validation record is not in this folder) | adaptation seed 1 on Climate-FEVER and DBpedia |
| `tiptoe_ports.test` of 2026-11-03, `0501bdcb...` (`sha.txt`) | 2026-09-22 tree + `patch/port_offset.diff` (`build_ports.sh`) | adaptation seeds 2, 3; released NQ seeds 2, 3; released five corpora, seeds 1-3; MIRACL |

Build commands as recorded (`results/followup_0917/baselines/jobs/build/COMMANDS.json`): SEAL and NGT with cmake
(Release; SEAL with `-DSEAL_THROW_ON_TRANSPARENT_CIPHERTEXT=OFF -DSEAL_USE_INTEL_HEXL=ON -DSEAL_BUILD_TESTS=OFF
-DSEAL_BUILD_EXAMPLES=OFF -DBUILD_SHARED_LIBS=ON`), hnswgo with `make`, `go mod download`, then
`go test -c -o bin/tiptoe.test ./search/protocol` in the Tiptoe tree with `CGO_CXXFLAGS=-std=c++20 -I<prefix>/include
-I<prefix>/include/SEAL-4.1`, `CGO_LDFLAGS=-L<prefix>/lib -L<prefix>/lib64 -lstdc++`; the later builds repeat the last
step (`run_tiptoe_pca192.sh`, `build_ports.sh`). The builds did not print the Go version; the toolchain directory their
scripts use holds go1.22.5 (section "Toolchain and Go modules").

Steps:
1. Released NQ seed 1 (2026-09-17): `encode_tasb.py` (two shards on GPUs), then `cpu_job.py --stage prepare_nq`
   (`prepare_ann_inputs.py`), `--stage crypto_smoke`, `--stage tiptoe_nq`
   (`bin/tiptoe.test -test.run ^TestMatchedBaseline$ -test.v -test.timeout 12h` with `MATCHED_INPUT`, `MATCHED_OUTPUT`),
   then `collect_quality.py`. This is the timed run: one Go thread (`GOMAXPROCS=1`, set by `cpu_job.py`).
2. Adaptation seed 1, NQ (2026-09-22): `run_tiptoe_pca192.sh` (prepare, smoke on 3 queries, full run on cores 24-31
   with `GOMAXPROCS=8`, `collect_pca192.py`).
3. Adaptation seed 1, MS MARCO and four BEIR corpora (2026-11-03): `src/msmarco_baselines_1103/run.sh` (Tiptoe part),
   `src/beir4_baselines_1103/run_beir4.sh` (per-corpus script copies made with `sed` from the MS MARCO ones;
   `remote19/run_tiptoe19.sh` for the two runs on the second machine); `tiptoe_rankings.py` writes `rankings.txt`.
4. Seeds 2 and 3 on six corpora (2026-11-03): `src/seeds_pacimg_1103/run_seeds.sh` (`prep_tiptoe_seeded.py` = the
   preparation with the k-means seed as an argument; four runs at a time on 8 cores each, port offsets), scored
   together with seed 1 by the corpus's `score_x3.py`; `src/seeds_pacimg_1103/src/agg_seeds.py` writes `RESULTS.json`.
5. Released, five corpora (2026-11-03): `src/released_beir5_1103/src/run_beir5.sh` (`patch_sources.py` makes the
   corpus-agnostic copies `encode_tasb_beir.py` and `prepare_seeded.py`, differences in the two `.diff` files);
   released NQ seeds 2 and 3: `src/released_saq1img_1103/src/run.sh` (`prepare_ann_inputs_seeded.py`).
6. Scoring: `score_x3.py` (NQ: `src/baseline_x3_0927/quality/score_x3.py`; the copies differ only in the prepared
   folder and the corpus name).

Hardware: one server with 64 physical cores and 128 hardware threads, 503 GB of RAM
(`results/followup_0917/baselines/RESOURCES.json`); the two Climate-FEVER and DBpedia runs of step 3 ran on a second
machine (8 cores, `GOMAXPROCS=8`, `tiptoe19_run.txt`). The drivers of steps 4 and 5 state that their runs share the
machine and that their timings are not cost evidence; step 3 ran next to the PACMANN runs of the same drivers. No time
from steps 2 to 5 is used by the paper items above.

## Outputs

- `results/<run>/.../quality/ARMS.json` (score_x3.py): per arm `own_means`, `own_per_query` (`ndcg_at10`, `mrr_at10`
  per query id), `cand_recall_at32` and `cand_recall_per_query` (share of judged-relevant documents in the first 32),
  `ce17m_means` and `ce17m_per_query` (after the cross-encoder), `rankings` (the ranking file); `_meta`: model, R = 32,
  queries, max_length, parameter count.
- `tiptoe_s<k>/rankings.txt`: one line per query (query order of the prepared query list), the top 100 row indices.
- `tiptoe_s<k>/inputs/COMPLETE.json`: the preparation's manifest (clusters, transform, `t_native`, sizes and sha256 of
  the inputs); `quality_plaintext.json`: plaintext quality of the transform variants; `tiptoe_plaintext_oracle.json`:
  the top 100 rows per query by the exact integer scores (the oracle).
- `tiptoe_results/COMPLETE.json` (harness): setup seconds, serialized server hint and client map sizes.
- `tiptoe_results/queries.jsonl` (NQ runs only): per query the decrypted top 100 (`scores`: row, score), `online_seconds`,
  `token_seconds`, message sizes in MiB, `decrypted_scores_verified`.
- `SUMMARY.json` (collect scripts): status, metrics, mean costs per query, transform, per-query metrics.
- `RESULTS.json` of `seeds_pacimg_1103`, `released_beir5_1103`, `released_saq1img_1103`: the aggregation scripts' per-run
  values and message sizes (the table modules recompute from `ARMS.json` instead).
- `results/followup_0917/baselines/`: `SOURCES.json` (commits), `BUILD_DEPENDENCIES.json`, `BUILD_VERIFIED.json`,
  `jobs/*/COMMANDS.json` and `COMPLETE.json` (commands and source hashes of each stage), `encodings/nq/shard*/COMPLETE.json`
  (encoder identity), `results/followup_0917/baselines/results/tiptoe_nq/QUALITY.json` (collect_quality.py).

## Checks made during the run

- Every Tiptoe run compares its decrypted ranking with the plaintext integer-score oracle: `collect_quality.py`
  (released NQ seed 1), `collect_pca192.py` and `collect_tiptoe.py` (adaptation; `SUMMARY.json` status `PASS`) and, on
  MIRACL, `tiptoe_rankings_miracl.py` assert equality; the harness also verifies every decrypted score outside the
  timed interval (`decrypted_scores_verified`). The released runs of step 5 (five corpora, and NQ seeds 2 and 3) were
  not asserted by their driver (`tiptoe_rankings.py` only converts); for this release every ranking file in this folder
  and in `experiments/miracl` was compared with its oracle again: all 42 runs (21 released, 21 adapted, including
  MIRACL) equal their oracle on every query.
- The port-offset binary returns the same ranks and scores as the 2026-09-22 binary, also with two runs at once
  (`results/seeds_pacimg_1103/build/SMOKE_EQUAL.json`, all true).
- Rescoring seed 1 with the scorer of the three-seed job reproduces the numbers reported for it
  (`RESULTS.json`, `seed1_minus_rescored`; `released_saq1img_1103/RESULTS.json`, `released_minus_rescored_s1`).

## Known limits

- Two adaptation seed-1 runs (Climate-FEVER, DBpedia) ran on a second machine with a rebuilt binary whose validation
  record is not here; their rankings equal their oracles.
- The released configuration on corpora other than NQ uses Tiptoe's NQ-tuned constants and our cluster-count rule; it is
  "Tiptoe as released" in encoder and parameters, not a reproduction of Tiptoe's own corpus.
- Timings in `queries.jsonl` and `SUMMARY.json` are per-run measurements under different thread settings and loads; the
  paper's Tiptoe cost numbers come from `experiments/tiptoe_first_stage_cost`.
- Released + CE values exist in the ARMS files but are not printed in the paper.

## Not included

TAS-B and DenseOn embeddings, the five-bit records (`tiptoe_records.i8`), row maps, bounds, centroids, PCA matrices,
encrypted-query inputs (`tiptoe_queries.json`), `queries.jsonl` of the runs outside NQ (about 1.2 MB each; their
`rankings.txt` is included), the Go module cache, the Tiptoe, underhood and SEAL source trees and all binaries.
Everything except the trees is regenerable with the scripts in `src/` from the corpora and the pinned commits.

## Toolchain and Go modules (checked after the runs)

- The Go toolchain in the base directory that the build scripts use (`/encore/base/goroot/go/bin/go`) reports
  `go1.22.5` (its `VERSION` file, built 2024-06-27). The server's system Go (1.21.10) was not used for these builds.
- `src/tiptoe_go_modules/go.mod` and `go.sum` are the module files of the Tiptoe working tree that was built: Tiptoe
  requires `github.com/henrycg/simplepir` at `v0.0.0-20230920020624-026ee7bd6783` and `github.com/fatih/color`
  v1.15.0, and replaces `github.com/ahenzinger/underhood` by the local checkout at commit `f053a81c6385`.
