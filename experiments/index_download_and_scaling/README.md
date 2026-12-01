# Downloading the index, more centroids, and corpus-size scaling

## What this is
Three runs of 2026-11-04 behind the "Downloading the index" paragraph of Section 6.5 and Table 8:
1. `index_download`: the alternative of downloading the 2-bit index once and scanning it on the client. On the six
   BEIR corpora the whole SAQ2 code file of each of the paper's three builds is re-encoded and scanned exhaustively,
   and its top 32 go to the same cross-encoder as ENCORE's own candidates; an exhaustive FP32 search with the same
   cross-encoder is the reference. Nothing is downloaded: the download cost is the index size N x 244 B.
2. `lsweep_msmarco`: MS MARCO with more centroids (L = 16,384 and 65,536; L = 4,096 as control), and InsPIRe message
   sizes of three of its cluster-round shapes.
3. `nscale_msmarco`: MS MARCO subsamples (N/8, N/4, N/2, N) at two fixed cluster sizes, to see how the probed fraction
   needed for a given quality moves with N.

## Paper items
- Table 8 (`table_download.tex`), header index sizes -> `results/index_download/{nq,msmarco}/INDEX_SCAN.json`
  (`runs.<build>.packed_bytes`); row "N/L=540, p=256" -> `results/lsweep_msmarco/shapes/msmarco_L16384_saq2_p256/`
  (`VERIFIED.json` and `_PLAN.json`); `tools/tables/table_download.py`. The other rows of Table 8 come from
  `experiments/pir_cost_same_backend` and `experiments/tiptoe_first_stage_cost`.
- Section 6.5 (and Sections 1 and 4.4 for 0.61 and 2.01), `tools/claims/cost.py`:
  - "236--244 B per document: 0.61--2.01 GiB ... 7.47 GiB on MIRACL" -> `INDEX_SCAN.json`, `SUMMARY.json`; id `sec6.5-index-sizes`;
  - "within 0.31 nDCG@10 points of exhaustive FP32 search" -> `SUMMARY.json` (`ce17.exhaustive` against
    `ce17.fp32_exhaustive`); id `sec6.5-download-quality`;
  - "within 51 searches, and within 2 for PACMANN and PILLAR" -> Table 8; id `sec6.5-breakeven`;
  - "the break-even stays below 9 searches" (L fixed) -> `SUMMARY.json` `index_mib` over the measured Stage 1 MiB
    of `experiments/pir_cost_same_backend`; id `sec6.5-fixed-L-breakeven`;
  - "With N/L=540 ... 348 MiB per search" -> the L = 16,384, p = 256 shape; id `sec6.5-fixed-cluster-size`;
  - "On MS MARCO, from 1.1M to 8.8M documents ... 1.7--2.4 points at p=256 and 0.7--1.4 at p=512, and the
    break-even reaches 5.9 searches at 8.8M" -> `results/nscale_msmarco/NSCALE_QUALITY.json`; ids
    `sec6.5-msmarco-subsamples`, `sec6.5-msmarco-subsample-max`.
  The MIRACL sentence of the same paragraph is backed by `experiments/miracl`.

## Variants
- `index_download`: NQ, HotpotQA, MS MARCO, FEVER, Climate-FEVER, DBpedia; the three builds `pub_s1`, `leg_s2`,
  `leg_s3` (the paper's three clustering runs, L = 4,096, strict cap 1.5, SAQ2); the 400-query subsets; top R = 32;
  rerankers Ettin 17M (the paper's) and, in `CE_150m.json`, Ettin 150M; `LI_RERANK.json` reranks the same candidates
  with LateOn MaxSim.
- `lsweep_msmarco`: L = 4,096 (the paper's FAISS builds), 16,384 and 65,536 (`lbuild.py`, seeds s = 1, 2, 3); probe
  grid per L; message sizes measured for (L, p) = (16,384, 256), (65,536, 512), (65,536, 64).
- `nscale_msmarco`: N = 1,105,227, 2,210,455, 4,420,911 and 8,841,823 (`work/n8`, `n4`, `n2`, `n1`); runs s = 1, 2, 3,
  each with its own subsample (every document judged relevant for the 400 queries, 423 of them, plus a uniform draw
  by `RandomState(100 + s)`; `work/<size>/s<k>/SUBSET.json`); families N/L = 2,159 (`c2159`, the paper's L = 4,096
  at full N) and 540 (`c540`, L = 16,384 at full N); probes p = L/256 ... L/8; rerankers Ettin 17M and 150M.

## Inputs
- The paper's builds, frozen candidate files and search binary of the quality runs (`experiments/quality_three_seeds`),
  the corpus embeddings and 2 KiB text prefixes; not included.
- Cross-encoder `cross-encoder/ettin-reranker-17m-v1` with the quality runs' score signature and score caches.
- `src/helpers/`: the shape-measurement code of `experiments/communication_as_designed` (`measure_shapes.py`,
  `warm_cores.py`) and identical copies of the shared harness (`memory_monitor.py`, `run_inspire_nq_batch.py`,
  `pbc_layout_audit.py`), used by `lshapes.py`; the actor binary of `experiments/inspire_driver`.

## How it ran
1. Index download (`src/index_download/`): `run_all.sh` / `run_group.sh` ran per corpus `index_scan.py DATASET OUT`
   (scan on four cores `SCAN_CPUS`, cross-encoder on one GPU) and `li_rerank.py`; `run_after.sh` and `fixup.sh`
   finished the corpora that had not completed in the first parallel pass (`courier_cands.py` regenerates ENCORE's
   own top 32 per build, since the original candidate files had been deleted); `ce_chain.sh` ran `ce_bigger.py ...
   150m` and `ce400_chain.sh` the same with `400m`; `aggregate.py` wrote `SUMMARY.json`. Per build, `index_scan.py` re-encodes the SAQ2 codes with the build's
   encoder seed (20260915), runs the frozen search binary over all 4,096 clusters in 8 probe chunks of 512, merges the
   per-chunk top 256 by estimate (ties: document row), sends the top 32 to the cross-encoder and scores nDCG@10,
   MRR@10 and candidate recall@32 with the quality runs' metric code; once per corpus it computes the exhaustive FP32
   cosine top 32 and reranks it the same way.
2. L sweep (`src/lsweep_msmarco/run_lsweep.sh`): `gate.py` first checks, on build `leg_s2`, that the encoder's own
   search mode in probe chunks of 128 returns the frozen search binary's candidate lists at p = 64, 128, 256, 512;
   then `lbuild.py L` for the three L in parallel (four cores each; k-means with FAISS semantics on the GPU, sample
   400,000 x L / 4,096 rows, 20 Lloyd iterations; strict cap ceil(1.5 N / L); SAQ2 encode; chunked search), next to
   `lshapes.py` (server cores 100-107, client cores 108-111, `RLIMIT_AS_GB=240`, `START_TIMEOUT_S=10800`; the
   fullest PBC bucket of the padded cluster records, random records of width capacity x 244 + 4 B, one warmup and
   three measured requests); `lscore.py` reranked every (L, seed, p) top 32 with Ettin 17M; `lagg.py` wrote
   `LSWEEP_SUMMARY.json`, applying the size rule (response = ceil(limbs / 2048) x 12,288 B, request = 311,296 B
   whenever dim0 = 2,048) to the shapes it did not measure after checking it on the three it did.
3. N scaling (`src/nscale_msmarco/sscale.py WORKROOT RESULTS`): per size and run the subsample, the two builds by
   `lbuild.py`'s procedure (the SAQ variance and PCA basis stay the full corpus's), the probe grid, the exhaustive FP32
   reference on the subsample, Ettin 17M and 150M scoring; `nscale_agg.py` wrote `NSCALE_SUMMARY.json`.

## Outputs
- `results/index_download/<corpus>/INDEX_SCAN.json`: `runs.<build>`: `packed_bytes`, `record_bytes_with_id`, `N`,
  `saq_seed`, `encode_s`, `scan_s` (per chunk) and `scan_s_per_query`, per-query `candidates`, `means` (nDCG@10, MRR@10,
  candidate recall@32); `saq2_exhaustive_mean`, `fp32_exhaustive` and its candidates.
- `results/index_download/<corpus>/LI_RERANK.json`, `CE_150m.json`: the LateOn and Ettin 150M reranking of the same
  candidate sets. No paper item of the cost group uses them.
- `results/index_download/SUMMARY.json`: per corpus `index_mib`, `stage1_mib`, `stage2_mib`, `breakeven_searches`,
  `scan_s_per_query` and nDCG@10 x 100 per arm and reranker (`ce17`, `ce150`, ...), means of three runs.
- `results/lsweep_msmarco/GATE.json`, `LSWEEP_QUALITY.json`, `LSWEEP_SUMMARY.json` (`rows` per (L, p): nDCG@10,
  candidate recall, probed-pool recall, Stage 1 MiB, buckets, dim0, request, response, `size_source`; `size_checks`);
  `shapes/SHAPES.jsonl` and `shapes/<shape>/{PLAN,READY,SERVER,VERIFIED}.json`, `shapes/<shape>_PLAN.json`.
- `results/nscale_msmarco/NSCALE_QUALITY.json` (`rows`: size, run, family, p, nDCG@10, MRR@10 and qrels candidate
  recall per reranker), `NSCALE_SUMMARY.json`, `sscale.log`, `work/<size>/s<k>/SUBSET.json` and
  `work/<size>/s<k>/c<family>/BUILD.json` (k-means, assignment, codec and pool records of each build).

## Checks made during the run
- `index_scan.py`: the re-encoded packed codes of every build have the sha256 of the build's
  `codec_search.done.json`, so the scanned index is the one the paper's candidates came from.
- `GATE.json`: at p = 64, 128, 256 and 512, all 400 queries give identical top 256 and top 32 (`passed` true).
- `LSWEEP_SUMMARY.json` `size_checks`: bucket count, dim0, request and response of every measured shape equal the
  size rule; `VERIFIED.json` of each shape PASS with constant message sizes.
- `ce_bigger.py`: each arm's own 17M nDCG@10 is reproduced before it is reranked.

## Known limits
- The download alternative is costed, not run: its communication is N x 244 B (DBpedia 236 B, its records are
  shorter), and the scan quality is the client-side computation it would allow.
- `results/index_download/dbpedia/INDEX_SCAN.json` was added after the other corpora (it is larger than the first copy
  allowed); its `packed_bytes` 1,094,077,592 (1,043.39 MiB, 236 B records) equals the `index_mib` of `SUMMARY.json`.
- Of the L-sweep shapes only three were measured; the others follow the size rule. The 348 MiB at every subsample
  size is the measured full-N shape: at N/L = 540 every subsample and MIRACL have the same record width (197,644 B)
  and dim0, hence the same bytes (checked in `tools/claims/cost.py`, not measured per size).
- The new L builds use a GPU k-means with FAISS semantics, not the paper's FAISS builds (which are the L = 4,096 control).
- The upper end of "1.7--2.4 points" is the 4.4M loss 2.44998 (the run's table printed 2.45).
- One run of each script; each quality number is a mean of three builds or three subsamples.

## Not included
The re-encoded indexes, candidate pools, subsample embeddings and builds (only their `BUILD.json` records), corpus
texts, score caches, the work directories, the logs of the scans and builds other than `sscale.log`,
`COURIER_CANDS.json` (ENCORE's regenerated candidates per build), `CE_400m.json` (the Ettin 400M pass of
`ce400_chain.sh`) and a diagnostic of that pass; no paper item of the cost group uses them.
