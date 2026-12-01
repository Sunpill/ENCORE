# ColBERTv2 in a private retrieval protocol

Written for the artifact release; it is not part of any measured pipeline. The files under `src/`, `results/` and
`logs/` are copies of what ran (server paths replaced by `/encore/...`); `cited/colbertv2_published_beir.json` was
written for the release from the ColBERTv2 paper.

## What this is

How a late-interaction model fares as the scorer of a private retrieval protocol (Fig. protocol_late of the
supplement): the released `colbert-ir/colbertv2.0` checkpoint with its native 1- and 2-bit residual codecs, two
cluster probes per query token, a candidate budget of R = 8,192 (its released setting) or 256, on the six BEIR
corpora with the same 400 queries per corpus as ENCORE. Quality comes from three independent index builds per corpus.
On NQ the token index is laid out in fixed 64 KiB pages, and the per-search communication is the sum over the three
PIR stages (Stage 1 token pages, Stage 2 candidate documents, Stage 3 texts) of buckets x measured per-bucket request
and response bytes of InsPIRe with PBC batching. A storage audit of the six indexes gives the stored token volumes.

## Paper items

- Table native_new (`table_native_new.tex`): Reported -> `cited/colbertv2_published_beir.json` (CITED, Santhanam et al.,
  NAACL 2022, Table 5(a); none for MS MARCO); CB1, CB2 at R = 8,192 and R = 256 ->
  `results/x3/per_query/<corpus>__colbert_b<bits>_p2_r<R>__run<r>.json` (`ndcg10`, 400 queries), mean over the three
  builds; ENCORE -> `experiments/quality_three_seeds/results/per_query/<corpus>__saq2ce__seed<s>.json`.
- Table native_storage (`table_native_storage.tex`) -> `results/storage/native_storage_data.json` (`tokens`, `documents`,
  `b1_code_plus_residual_bytes`, `b2_code_plus_residual_bytes`, `courier_saq2_padded_embedding_db_bytes`); token counts
  checked against `results/x3/<corpus>/run<r>/FINALIZE.json`.
- Section 6.4 and Section 1, Section 8: within 0.73 of the published values; ENCORE leads on four corpora (MS MARCO and
  DBpedia to ColBERTv2); 59.4 to 93.7 tokens per document; 3.24 to 5.12 times our SAQ2 database; Stage 1 355.30 and
  578.06 MiB (1.8 and 2.9 times our 198.75); 4,299.44 and 4,666.20 MiB at R = 8,192 (20 and 21 times our 218.81);
  -2.40 to 0.00 points at R = 256 and five corpora; 528.44 and 755.70 MiB at R = 256 (2.4 and 3.5 times; token index
  67 and 76%) -> the per-query files above and `results/x3/geometry/nq_r<r>_b<bits>.json` (stages, buckets, request and
  response bytes); ENCORE's MiB from `experiments/pir_buckets_nq` (through `tools/tables/_cost_raw.py`).
- Supplement B: 64 KiB pages, page budget 446 and 722 -> `nq_r1_b<bits>.json` `page_bytes`, `fixed_page_batch_nprobe2`.
- Supplement C.4: settings 128 / 180 / 300 / 32 / 64 -> `results/x3/<corpus>/run1/INPUTS.json` `model`; 8-byte page
  header; 669/1,083 Stage 1 buckets, 12,288 and 15; 339.73, 3,936.00, 8.14 and 549.96, 4,080.00, 8.14 MiB; 96 KiB keys
  on 12,972 and 13,386 requests (1,216.13, 1,254.94 MiB) -> `nq_r1_b<bits>.json`; R = 256 shapes (384 buckets of
  21,277 records, request 311,296 -> 425,984 bytes, response unchanged), 512.87 / 727.61 against 471 / 686 MiB,
  three-build means 699.7 / 1,138.3 buckets, bit-identical Stage 1 and 3 directories, 91 of 91 gate checks ->
  `results/r256/LAYOUT_CHECKS.json`, `results/r256/TOTALS.json`, `results/r256/results/COMPLETE.json`,
  `results/pir_r8192/*_COMPLETE.json`.

`tools/tables/table_native_new.py`, `table_native_storage.py` and `tools/claims/crossmodal_lateinteraction.py`
recompute all of these.

## Variants

| | |
|---|---|
| Model | `colbert-ir/colbertv2.0`, revision `c1e84128e85ef755c096a95bdb06b47793b13acf`; 128-dimensional tokens; documents FP16, queries FP32 (`INPUTS.json` `model`) |
| Lengths | documents 300 tokens (180 on MS MARCO), queries 32 (64 on Climate-FEVER) |
| Codecs | native residual codec at 1 and 2 bits; 131,072 centroids (16 sqrt(estimated tokens), rounded down to a power of two), 20 k-means iterations on a 26,200-document sample (`CODEBOOK.json`) |
| Builds | three per corpus, codebook seeds 20260915, 20260916, 20260917 (runs 1, 2, 3); run 1 equals the single-build campaign |
| Search | two cluster probes per query token, partial-MaxSim candidate generation, candidate budget R = 8,192 and 256, final top 10 |
| PIR (NQ) | InsPIRe with PBC batching, buckets = ceil(1.5 x batch); Stage 1 batch = the public page budget (largest per-cell page counts over the 64 probed cells); Stage 2 batch = R; Stage 3 batch = K = 10; pages of 65,536 bytes with an 8-byte header |
| Queries | the 400-query subsets of the quality experiment (`INPUTS.json` `query_sha256`) |

## Inputs

- The six BEIR corpora in the row order of the ENCORE campaign and the 400-query subsets (`INPUTS.json`:
  `corpus_stats`, `corpus_sha256`, `query_sha256`); they are prepared by the quality experiment.
- ColBERTv2 checkpoint as above; the official implementation `https://github.com/stanford-futuredata/ColBERT`, commit
  `cc4f3dc91c0b45d2d08c251d9d95178285c65f1c`, served as the reference of the parity gate
  (`results/campaign_0915/parity/official_reference_MANIFEST.json`); the indexer and searcher that ran are ours
  (`src/x3/published/`, hashes in `src/x3/PUBLISHED_SOURCE_SHA256.txt`).
- InsPIRe client/server actor: `src/r256/inspire_actor.rs` (binary sha256 in `results/r256/PLAN.json`); the driver and
  the pinned InsPIRe commit are described in `experiments/inspire_driver`.
- ENCORE's per-query nDCG@10 (`experiments/quality_three_seeds`) and its NQ per-bucket costs (`experiments/pir_buckets_nq`).

## How it ran

1. Single-build campaign (2026-09-15): `src/campaign_0915/run_native_campaign.py` with the indexer and searcher of
   `src/x3/published/` (`build_native_index.py`, `search_native_index.py`, `native_common.py`), and the audits
   `src/campaign_0915/audit/verify_native_quality_metrics.py`, `verify_tiny_native_index.py`; the parity gate against
   the official implementation (`results/campaign_0915/parity/GPU_NATIVE_PARITY.json`).
2. Three builds (2026-09-30, `src/x3/`, environment `cx_env.sh`): `cx_chain_encode.sh <corpora>` (chunk offsets, three
   codebooks, one encode, three compressions), `cx_chain_post.sh <corpora>` (`cx_finalize.py`, `cx_search.py` for the
   eight configurations, `cx_perquery.py`), `cx_chain_geometry.sh` (NQ only: `cx_export_pages.py`, `cx_layout_gate.py`,
   `cx_geometry.py` per build and bit width), then `cx_aggregate.py`, `cx_record_tables.py`, `cx_claims.py`.
3. Per-bucket InsPIRe measurement at R = 8,192 (`results/pir_r8192/`: plan and the COMPLETE records of the cluster,
   document and text shapes; per shape one warmup and 90 measured trials, 30 targets three times each).
4. R = 256 rebuild (2026-09-23, `src/r256/`): `build_plan.py` (layout, which stages depend on R), `run_actor_bench.py`
   (the two new document shapes), `aggregate.py` (`TOTALS.json`).
5. Storage audit: `src/storage/collect_native_storage_evidence.py` (stat of every code and residual file against its
   chunk manifest) -> `results/storage/native_storage_data.json`.

The per-search MiB are arithmetic over measured parts: buckets (public layout parameters) x the measured request and
response bytes of one bucket of each shape. Hardware: the shared measurement server; no time from this folder is used
by the paper.

## Outputs

- `results/x3/per_query/`: per corpus, configuration (`b<bits>_p2_r<R>`, four of the eight searched) and build the
  per-query `ndcg10` and `mrr10` with `query_ids`, `seed`, `config`, `codec_sha256`; `__mean3.json` the per-query mean
  over the builds.
- `results/x3/<corpus>/run<r>/`: `INPUTS.json` (model, lengths, corpus and query hashes), `CODEBOOK.json`,
  `ENCODE_COMPLETE.json`, `INVERT_COMPLETE.json`, `FINALIZE.json` (documents, tokens), `SEARCH_COMPLETE.json`,
  `SUMMARY.json`.
- `results/x3/geometry/nq_r<r>_b<bits>.json`: page layout (page bytes and header, page counts, fixed page batch per
  probe count), the three stages (buckets, records per bucket, dim0, request, key and response bytes), totals at
  R = 8,192 and 256; `gate_nq_r<r>_b<bits>.json`: the layout gate; `REFERENCE.json`: the published per-search totals
  reproduced; `manifests/`: export records.
- `results/x3/aggregate/`: `AGGREGATE.json` (three-build means, paired bootstrap against ENCORE SAQ2: 10,000 draws,
  seed 20260923), `TABLES.md`, `RECORD_TABLES.md` (tables written by the aggregation scripts).
- `results/x3/pregate/`: the search of the single-build index repeated with the new code, compared query by query.
- `results/r256/`: `PLAN.json`, `LAYOUT_CHECKS.json`, `TOTALS.json`, `results/r256/results/COMPLETE.json` (91 trials per document
  shape with field parity and byte equality) and the server logs of the two cases.
- `results/b1_r256/CB1_R256.json`: the CB1/CB2 quality at R = 256 and 8,192 of the single-build candidate sweep.
- `results/campaign_0915/`: `PLAN.json`, `ENVIRONMENT.json`, `SOURCE_MANIFEST.json`, parity records.
- `results/storage/native_storage_data.json`: per corpus documents, tokens, code and residual bytes, ENCORE's padded SAQ2
  database bytes.

## Checks made during the run

- Parity gate against the official ColBERT implementation at commit `cc4f3dc9...`: tokenizer, encoder and residual
  codec within the declared tolerances (`GPU_NATIVE_PARITY.json`, status PASS).
- Layout gate of every exported NQ page store (headers, zero padding, full-field re-derivation of every token, byte
  comparison of sampled pages): PASS for all six (`gate_nq_r<r>_b<bits>.json`).
- `REFERENCE.json`: the geometry code reproduces the published per-search totals of the first build (all reproduced).
- `pregate/.../SUMMARY.json`: the search code of the three-build job, run on the single-build NQ index, returns the
  same per-query results as the single-build search on all eight configurations (no query differs).
- R = 256: Stage 1 and 3 directories recomputed at R = 256 equal those at R = 8,192 (`LAYOUT_CHECKS.json`); every
  measured trial has whole-response field parity and record byte parity (`results/r256/results/COMPLETE.json`).
- `table_native_storage.py` checks that the stored bytes equal tokens x (4 + 128 b / 8) and that the three builds store
  the same tokens.

## Known limits

- The communication numbers are arithmetic over measured per-bucket lengths; a full private search was not executed.
  The per-bucket lengths depend only on the public shape and were measured once per shape (Stage 1 and 3 at R = 8,192
  reused for R = 256, where the layouts are bit-identical).
- Only NQ has a page layout; the other corpora have quality and storage only.
- The budgets are not matched against ENCORE's R = 32.
- The published values use all test queries; our runs use the 400-query subsets.
- The Stage 1 batch of the implementation is the public page budget, larger than p T_q; the protocol figure keeps the
  one-record-per-cluster abstraction.

## Not included

The token indexes, codebooks, page stores, PIR databases, embeddings, the corpus text, the official ColBERT source tree,
the InsPIRe source tree and all binaries. Everything except the third-party trees is regenerable with the scripts in
`src/` from the corpora and the pinned checkpoint.
