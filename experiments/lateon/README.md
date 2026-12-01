# LateOn: a late-interaction model of the same generation

Written for the artifact release; it is not part of any measured pipeline. The files under `src/`, `results/` and
`logs/` are copies of what ran (server paths replaced by `/encore/...`).

## What this is

LateOn (`lightonai/LateOn`, the multi-vector model released with DenseOn) on the six BEIR corpora, with the same 400
queries per corpus as ENCORE: retrieval quality of PyLate's PLAID index at 1 and 2 bits (three independent builds of
every shard), the stored volume (payload and measured index bytes, from a single build), and, on NQ, the per-search
communication of a padded page layout built for it (three codec seeds), priced with the measured InsPIRe message
lengths of the same layout family. Each corpus is indexed as independent shards of about 425,000 to 450,000
documents; each shard is built by one create call, searched, measured and deleted before the next.

## Paper items

- Table S13 (`table_lateon.tex`): ENCORE -> `experiments/quality_three_seeds/results/per_query/<corpus>__saq2ce__seed<s>.json`;
  1-bit, 2-bit -> `results/x3/results/<corpus>_b<bits>_run<r>.json`, `per_query[q]["ndcg_at10"]`, mean over the 400
  queries and the three builds; GiB: ENCORE -> `experiments/colbertv2_private/results/storage/native_storage_data.json`
  (`courier_saq2_padded_embedding_db_bytes`), Pay. -> tokens x (2 x 128 / 8 + 4) bytes with `tokens` of
  `results/allcorpora_0923/results/<corpus>_b2.json`, Index -> `index_bytes` of the same file (the sum of the measured
  2-bit shard indexes of the single build).
- Section 6.4: 2.87 / 2.37 above on FEVER / DBpedia, 5.83 below on Climate-FEVER, within 1.5 elsewhere (differences of
  the printed cells); payload 6.5 to 11.0 and index 15.6 to 26.3 times our SAQ2 database; eight probes and
  R = 8,192 (`n_ivf_probe`, `n_full_scores` of every shard search in `logs/x3/<corpus>/search_*.log`); the padded
  layout: 5,815.72 MiB (26.58 times our 218.81) at eight probes, 4,728.33 MiB (21.61 times) at two ->
  `results/x3/results/b2/nq/geometry_s<seed>_b2.json`, `results/x3/results/B2_TABLE_quality.json` (see the totals below).
- Section 1: 0.78 to 2.87 above on five corpora, 5.83 below on the sixth. Section 8: at or above on five of six, six
  to eleven times the data (the 2-bit payload ratio, 6.46 to 10.99).
- Supplement C.5: 128-dimensional tokens, document length 300, query length 32 ->
  `results/pir_layout_0924/work/index_nq/INPUTS.json` (`model`); 65.7 to 111.7 tokens per document, 266M (NQ), 627M
  (MS MARCO) -> `allcorpora_0923/results/<corpus>_b2.json`; the six signed differences and 8.81 at one bit; shards of
  425,000 to 450,000 documents -> `results/x3/work/<corpus>/run1/shardinfo_b2_*.json`; a single index failing past
  1.35M documents -> `logs/nq_prototype_0923/lateon/index_lowmem.log`, `index_once6.log`; top 100 per shard ->
  `k_per_shard`; three builds -> `seed_effective` 42, 43, 44 of the shard records; Climate-FEVER's 2-bit index (48.57
  GiB) larger than the free space at the start (43.53 GiB) -> `results/allcorpora_0923/results/climate-fever_b2.json`,
  `logs/allcorpora_0923/climate-fever/driver.log`; index over payload about 2.4 -> `allcorpora_0923/results/<corpus>_b2.json`.

`tools/tables/table_lateon.py` and `tools/claims/crossmodal_lateinteraction.py` recompute all of these.

## The per-search totals of the padded NQ layout, as the raw files give them

Per codec seed (20260915, 20260916, 20260917), at 2 bits, R = 8,192, K = 10, the total is
[Stage-1 buckets x (311,296 + 221,184) + 12,288 x (311,296 + 36,864) + 15 x (557,056 + 12,288)] bytes / 2^20:

| probes per token | Stage-1 buckets per seed | totals per seed (MiB) | mean (MiB) |
|---|---|---|---|
| 8 | 3,336 / 3,420 / 3,450 | 5,782.20703125 / 5,824.86328125 / 5,840.09765625 | 5,815.72265625 |
| 2 | 1,200 / 1,251 / 1,331 | 4,697.51953125 / 4,723.41796875 / 4,764.04296875 | 4,728.326822916667 |

The means are stored by the run itself (`B2_TABLE_quality.json`, `corpora.nq.summary.b2.nprobe.{8,2}.total_mib_R8192.mean`).
They round to 5,815.72 and 4,728.33, the values the paper prints. The ratios 26.58 and 21.61 against
ENCORE's 218.8125 MiB reproduce.

## Which LateOn snapshot the runs loaded

All records that name a snapshot name `62911e105059585d244384c7d17826e35f669c17`:
- three builds (`src/x3/`): `lateon_encode_shard.py` and `shard_search.py` pin this snapshot path, `lateon_common.py`
  takes the first entry of the sorted snapshot listing; `results/x3/work/b2/nq/s<seed>/INPUTS.json`,
  `results/x3/results/b2/nq/EXPORT_COMPLETE_*.json` and `sample_s<seed>/SAMPLE_COMPLETE.json` record it.
- padded layout (`src/pir_layout_0924/`): `results/pir_layout_0924/work/index_nq/INPUTS.json` records it.
- NQ prototype (`src/nq_prototype_0923/`): the scripts take the first entry of the (unsorted) snapshot listing;
  `logs/nq_prototype_0923/lateon_download.log` ends with this snapshot's path and `b1_search.log`,
  `search_shards.log` print it.
- single build of the other five corpora (`src/allcorpora_0923/`) and the NQ quality control
  (`src/pir_controls_0924/`): the scripts take the first entry of the unsorted listing and no copied file names the
  snapshot; a run record of the single build that is not included in this repository names `62911e10...`.
A second cached snapshot of the same model is named by no file of this folder.

## Variants

| | |
|---|---|
| Model | `lightonai/LateOn` snapshot `62911e10...` (above), loaded with `pylate.models.ColBERT`; 128-dimensional tokens, document length 300, query length 32, prefixes `[Q] ` and `[D] `, no query expansion (`config_sentence_transformers.json` as recorded in `INPUTS.json`); documents FP16, queries FP32 |
| Index | PLAID (PyLate / fast-plaid), 1 and 2 bits; one index per shard of about 425,000 to 450,000 documents; k-means 4 iterations, at most 256 points per centroid (`shardinfo_*.json`) |
| Builds | three per shard: run 1 the library default seed (42), runs 2 and 3 seeds 43 and 44 (`seed_passed`, `seed_effective`) |
| Search | per shard top 100 (`k_per_shard`), `n_ivf_probe` 8, `n_full_scores` 8,192; shards merged by MaxSim score; final top 10 |
| Padded layout (NQ) | global residual codec of 131,072 centroids per codec seed (20260915, 20260916, 20260917; 20 k-means iterations on a 26,200-document sample), tokens in 64 KiB pages, a public page budget per probe count (1, 2, 4, 8), PBC buckets ceil(1.5 x batch); Stage 2 R = 8,192, Stage 3 K = 10 |
| Queries | the 400-query subsets of the quality experiment (hashes in `INPUTS.json`) |

## Inputs

- The six BEIR corpora in the row order of the ENCORE campaign and the 400-query subsets (corpus and query hashes in
  the `INPUTS.json` files); prepared by the quality experiment.
- LateOn as above. The library versions of the runs (PyLate, fast-plaid, PyTorch) are not recorded; the
  `__version__` block inside `config_sentence_transformers` (sentence-transformers 5.1.1, transformers 4.57.5, PyTorch
  2.9.0+cu128) is part of the model's own configuration file. faiss 1.14.3 (`faiss_version` of the codec records).
- Per-bucket InsPIRe message lengths of the page layout: measured by the padded-layout run
  (`results/pir_layout_0924/results/TOTALS.json`, `bench_*`), with the actor of `experiments/inspire_driver`.
- ENCORE's per-query nDCG@10 (`experiments/quality_three_seeds`), its padded SAQ2 database bytes
  (`experiments/colbertv2_private/results/storage`) and its NQ per-search MiB (`experiments/pir_buckets_nq`).

## How it ran

1. NQ prototype (2026-09-23, `src/nq_prototype_0923/`): encoders feeding a PLAID indexer (`launch_lateon*.sh`,
   `lateon_encode_shard.py`, `lateon_index*.py`); the one-index attempts ran out of GPU memory after 900,000
   (`logs/nq_prototype_0923/lateon/index_once.log`) and after 1,350,000 documents (`index_lowmem.log`,
   `index_once6.log`), so NQ was built as six shards (`lateon_index_shards.py`, `build_b1.sh`, `search_shards.sh`;
   logs `shard_*.log`, `index_b2.log`, `b1_build.log`, `search_shards.log`).
2. Single build of the other five corpora (2026-09-23, `src/allcorpora_0923/scripts/`): `run_rest_lateon.sh` ->
   `run_corpus.sh <corpus>` (streaming encoders with a free-space floor, `build_shard.py` at 1 and 2 bits,
   `shard_search.py`, then the index and chunks deleted), `merge_score.py` (merge by MaxSim, metrics, payload),
   `bootstrap_vs_courier.py`, `make_table.py`.
3. NQ quality control and independent geometry (2026-09-24, `src/pir_controls_0924/scripts/`): a fresh re-encode of NQ
   (`run_quality_control_v3.sh`), `lateon_geometry_independent.py`, `compare_lateon_colbert.py`.
4. Padded page layout of NQ (2026-09-24, `src/pir_layout_0924/scripts/`): codec (`train_codec.py`), encode, export of
   the page stores, layout and document gates, per-bucket InsPIRe benchmark (`driver_b2.sh`, `driver_bench.sh`,
   `run_actor_bench.py`), `aggregate.py` (`TOTALS.json`).
5. Three builds (2026-09-30, `src/x3/scripts/`): `run_all.sh` -> `run_corpus_x3.sh <corpus>` (encode once, build every
   shard six times: three runs x two bit widths, search each build, delete), `merge_score.py`, `bootstrap_x3.py`,
   `per_query_export.py`; for NQ the three codec seeds `b2_prep.sh` (`encode_sample.py`, `train_codec.py`),
   `b2_assign.py`, `b2_chain.sh` (`assemble_manifest.py`, `export_pages.py`, `layout_gate.py`, `geometry.py`) and
   `b2_totals.py` (`B2_TABLE_quality.json`). `src/x3/scripts/published_b1/`, `published_b2/`: the copies of the
   earlier scripts the job started from.

Hardware: the shared measurement server (GPUs selected by UUID). No time from this folder is used by the paper.

## Outputs

- `results/x3/results/<corpus>_b<bits>_run<r>.json`: shards, `k_per_shard`, documents, tokens, `index_bytes`,
  `payload_bytes` (and its formula), mean `ndcg_at10` and `mrr_at10`, `per_query`; `TABLE_x3.json`, `BOOTSTRAP_x3.json`
  (paired bootstrap against ENCORE SAQ2).
- `results/x3/work/<corpus>/run<r>/shardinfo_b<bits>_<k>.json`: per shard the chunk range, documents, tokens,
  measured index bytes, seeds, k-means settings, GPU and CPU placement, times.
- `results/x3/results/b2/nq/`: `geometry_s<seed>_b<bits>.json` (page counts, fixed page batch, Stage-1 buckets, dim0
  and bytes per probe count; the measured per-bucket shape), `EXPORT_COMPLETE_*`, `control_s<seed>.json`,
  `gate_s<seed>_b<bits>/` (layout gates); `B2_TABLE_quality.json`: per seed and summary, the Stage-1 MiB and the
  per-search totals; `results/x3/work/b2/nq/`: codebooks, inputs and sample records of the three codecs.
- `results/allcorpora_0923/results/<corpus>_b<bits>.json`: the single build (as above, one run); `token_sample.json`;
  `nq_b<bits>_control.json`; `results/allcorpora_0923/work/<corpus>/shardinfo_*.json`.
- `results/pir_layout_0924/results/TOTALS.json` (correctness gates of every measured shape, per-bucket lengths,
  totals) and, in the same folder, `bench_*/COMPLETE.json`, `gate_*`, `docgate_*`, `plan_*`,
  `fidelity/CODEC_FIDELITY.json`; inputs in `results/pir_layout_0924/work/`.
- `results/pir_controls_0924/`: the quality control and independent geometry records.
- `logs/`: the drivers' logs, and the shard-search logs of the three builds (`logs/x3/<corpus>/search_*.log`).

## Checks made during the run

- Layout gate of every exported page store (headers, zero padding, full-field re-derivation, byte comparison of
  sampled pages): PASS (`gate_s<seed>_b<bits>/`, `layout_gate` in `B2_TABLE_quality.json`).
- The per-bucket shapes of the page layout were measured with full-field and byte parity in 91 of 91 trials per shape
  (`pir_layout_0924/results/TOTALS.json`, `correctness_gate`); `geometry.py` flags any shape that differs from a
  measured one (`shape_equals_measured_shape`).
- `B2_TABLE_quality.json` `regression`: the first codec seed reproduces the earlier published Stage-1 and total MiB.
- `table_lateon.py` checks that the three builds store the same tokens as the single build and that their index sizes
  agree at two decimals.

## Known limits

- The index and payload columns come from the single build; the quality columns from the three builds.
- The shards hold one centroid table each, so the index column is slightly above what one index would occupy, and the
  merge by MaxSim is an approximation on top of the per-shard approximation.
- The one-index attempts on NQ ended with a CUDA out-of-memory error while adding the next 450,000 documents after
  1,350,000 (the supplement says the index "stalled").
- The padded layout exists for NQ only, and its per-search MiB are arithmetic over measured per-bucket lengths.

## Not included

The PLAID indexes, token encodings, codebooks, page stores, PIR databases, the corpus text, the Python environments and
the model weights. Everything except the weights and the corpora is regenerable with the scripts in `src/`.
