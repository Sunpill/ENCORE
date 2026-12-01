# Wiki6M / InfoSeek: image queries over Wikipedia articles

Written for the artifact release; it is not part of any measured pipeline. The files under `src/`, `results/` and
`logs/` are copies of what ran (server paths replaced by `/encore/...`).

## What this is

The image-to-text workload of Table 3: InfoSeek validation images as queries and the 6,084,491 articles of Wiki6M as
the corpus, both embedded by jina-clip-v2, with jina-reranker-m0 as the cross-encoder on the top 32 candidates. It
covers ENCORE with SAQ2 and SAQ1 (three builds each), the Tiptoe adaptation (three k-means seeds), the PACMANN
adaptation at PCA-192 (walk seeds 1 to 3, with every requested record delivered and with its Piano client) and PACMANN
at 768 dimensions (Piano client). The released encoders take no images, so there is no released row; Table 3 prints
n/a for PILLAR on this workload and this folder has no PILLAR run. Retrieval quality is computed from the candidate
lists and rankings; this folder measures no PIR cost of ENCORE.

## Paper items

- Table 3 (`table_baselines_new.tex`), column Wiki6M:
  - N (millions) -> `results/imgquery/corpus/prepared.done.json`, `N`
  - Ours SAQ2 (nDCG@10 / Crecall@32) -> `results/imgquery/results/RESULTS.json`, `per_cell.test["s<s>_p64_saq2_ce"]`
    (`ndcg10`, `crecall32`), s = 1, 2, 3, at p = `summary.p_selected_on_dev`
  - Ours SAQ1 -> `results/saq1/imgsaq1/RESULTS.json`, `per_seed["s<s>_saq1_ce"]`
  - Tiptoe, Tiptoe + CE -> `results/baselines_seeds/imgquery/quality/RESULTS.json`, `arms["tiptoe_s<s>"]`, `own` and `ce`
  - PACMANN, PACMANN + CE -> `results/pacmann_exact/quality/RESULTS.json`, `arms["exact_s<s>"]`, `own` and `ce`
- Table S12 (`table_baselines_768.tex`), column Wiki6M: PACMANN 768 -> `results/baselines_seeds/imgquery/quality/RESULTS.json`,
  `arms["pac768_s<s>"]`; the Ours rows as above.
- Section 6.1: 6,084,491 articles (`prepared.done.json`); first 2 KiB of title and text (the 2,048-byte cut of
  `src/imgquery/embed_corpus.py`); one relevant article per query (`results/imgquery/qsets/{dev,test}/qrels.json`);
  768-dimensional embeddings (`truncate_dim` of `results/imgquery/emb/DONE_*.json` and `qsets/QUERIES.json`); 400 test
  images (`qsets/test/query_ids.json`).
- Section 6.2: p = 64 selected on 400 development images disjoint from the test images
  (`RESULTS.json` `summary.p_selected_on_dev`, `per_cell.dev`; `qsets/{dev,test}/query_ids.json`); 144 of the 243 test
  entities appear among the development entities (`qsets/{dev,test}/qrels.json`; also `qsets/QUERIES.json`).
- The Table 3 statements over all nine workloads (abstract, Sections 1, 6.3, 8) use the Wiki6M cells above.

Every number is a mean over three runs of the per-run means over the 400 test images, times 100.
`tools/tables/table_baselines_new_crossmodal.py`, `table_baselines_768_crossmodal.py` (both through `_wiki6m_raw.py`)
and `tools/claims/crossmodal_lateinteraction.py` recompute them.

## Variants

| | ENCORE SAQ2 / SAQ1 | Tiptoe | PACMANN 192 | PACMANN 768 |
|---|---|---|---|---|
| Encoder | jina-clip-v2, 768 dimensions: text tower for the articles, image tower for the queries | same vectors | same vectors | same vectors |
| Transform | full orthogonal rotation; SAQ at 2 bits (official SAQ commit `2163ebcedd0ad9c9f4de326e6ca7a860f9eafe52`, `codec_search.done.json`) or 1 bit | PCA to 192 dimensions on round(354 x), divisor t = 18.40, five signed bits (`inputs/COMPLETE.json`) | PCA 768 -> 192, no quantization (`inputs_pac192/COMPLETE.json`) | none |
| Structure | L = 4,096 k-means clusters (faiss 1.14.3, 400,000 training points, 20 iterations), capacity ceil(1.5 N / L) = 2,229; p = 64 clusters per query, R = 32 | 2,944 clusters, one probe, 20% duplication | graph of degree 32, 20 rounds, 3 parallel walks, top 100 | same |
| PIR in the run | none (plaintext estimate over the fetched clusters) | Tiptoe's own protocol | every requested record delivered (`-nonprivate`, `pacmann_exact`); and its Piano client (`baselines_seeds`) | Piano client |
| Cross-encoder | jina-reranker-m0 on the top 32 | own ranking, and + CE on the top 32 | same | same |
| Seeds | builds s1-s3: k-means seeds 1, 2, 3 with sample seeds 0, 1, 2 (`KMEANS.json`), SAQ seeds 20260915, 20260916, 20260917 (`codec_search.done.json`) | k-means seeds 1234, 1235, 1236 | walk seeds 1, 2, 3 | walk seeds 1, 2, 3 |
| Queries | 400 test images; 400 development images for the choice of p | 400 test | 400 test | 400 test |

## Inputs

- `Wiki6M_ver_1_0.jsonl.gz` (the Wiki6M knowledge base of OVEN), `infoseek_val.jsonl` and `infoseek_val_withkb.jsonl`
  (InfoSeek validation questions and their entity annotations), read from the run's `raw/` folder
  (`src/imgquery/common.py`, `sample_queries.py`). The query images were extracted with `tar` from the M2KR image
  archive (`embed_queries.py` docstring; `logs/imgquery/images.log`, `images2.log`: images not found in the archive,
  exit status 2). Which copy of the archive was used is recorded only in a note of the run that is not included,
  which names the hub copy `BByrneLab/M2KR_Images`. How these files were downloaded is not recorded:
  `logs/imgquery/download.log` holds only `DL_DONE`, and no download script is in the run folder.
- Query sets (`sample_queries.py`, `embed_queries.py`): InfoSeek validation images whose questions point to a single
  entity, in a permutation with seed 20261103 (`raw/query_order.tsv`); the first 1,200 and then 4,000 more were
  requested from the archive (`raw/extract_list.txt`, `extract_list2.txt`), and the first 400 present images form the
  development set and the next 400 the test set. `qsets/QUERIES.json`: 1,563 images skipped as absent, 238 development
  and 243 test entities, 144 shared. The query identifier lists are also in `data/queries/wiki6m_infoseek/`.
- Models: `jinaai/jina-clip-v2` snapshot `e10d47f5691d0454a0fb5d13f46f2199b74cb436` (`embed_corpus.py`,
  `embed_queries.py`), bf16, truncated to 768 dimensions; `jinaai/jina-reranker-m0` snapshot
  `94bfe0aeb2d4dd7978362699cddd5893d4e0adc8` (`score_img.py`, `logs/imgquery/dl_reranker.log`).
- Tiptoe and PACMANN: the binaries described in `experiments/baselines_tiptoe` and `experiments/baselines_pacmann`
  (commits, patches and build records are there); the Tiptoe build of seeds 2 and 3 is named in
  `results/baselines_seeds/build/sha.txt`.

## How it ran

1. ENCORE (`src/imgquery/run_chain.sh`, resumable steps): `embed_corpus.py` on six GPUs (`run_embed.sh`), then
   `embed_queries.py`, `prepare_corpus.py` (rotation and the kept rows), `kmeans_img.py 1|2|3`, `prepare_seed_img.py`
   (exhaustive top 32, assignments), `codec_search_img.py 1|2|3` (SAQ2 encode and search over the probe grid),
   `score_img.py pairs`, `score_img.py ce K N` (reranker on six GPUs), `score_img.py metrics` (RESULTS.json, TABLE.md).
2. ENCORE SAQ1: `src/saq1/run.sh` part (2), `saq1_img.py search S`, `pairs`, `ce`, `metrics` on the same three builds
   at p = 64; aggregation `src/saq1/agg.py`.
3. Tiptoe seed 1 (k-means seed 1234), driven by the imgquery stage of `src/baselines_seed1/run_beir4.sh`:
   `imgquery/src/prep_tiptoe.py`, the Tiptoe harness (binary `tiptoe.test` of 2026-09-22, sha256 in
   `results/baselines_seeds/build/sha.txt`), `collect_tiptoe.py`, then `score_tiptoe_img.py` (reranker) and
   `tiptoe_rankings.py` (`rankings.txt`); output in `results/baselines_seed1/imgquery/tiptoe/`.
4. Tiptoe seeds 2 and 3, PACMANN 192 and 768 with the Piano client: `src/baselines_seeds/run_seeds.sh`
   (`prep_tiptoe_seeded.py`, `prep_pacmann192.py`, `prep_pacmann768.py`; four Tiptoe runs at a time with port offsets,
   `build_ports.sh`), scored with `src/baselines_seeds/src/score_rank_img.py` and aggregated by `agg_seeds.py`.
5. PACMANN 192 with every requested record delivered: `src/pacmann_exact/run_exact.sh` (same binary, graphs, queries
   and walk seeds as the Piano-client runs, with `-nonprivate`), scored by `score_exact_img.sh`, compared with the
   Piano-client rankings by `diff_rankings.py`.

Hardware: the shared measurement server (GPUs selected by UUID in the drivers). The drivers state that these runs
share the machine and that their timings are not cost evidence; no time from this folder is used by the paper.

## Outputs

- `results/imgquery/results/RESULTS.json` (`score_img.py metrics`): `summary` (selected p, exhaustive search, three-build
  means), `per_cell.dev` and `per_cell.test`: per build, p and arm (`_est` = SAQ2 or FP32 estimate ranking, `_ce` =
  after the reranker) the means of `ndcg10`, `mrr10`, `hit10`, `crecall32` over the 400 images; `TABLE.md` the same in
  text.
- `results/imgquery/builds/s<s>/`: `KMEANS.json`, `assignment_stats.json`, `codecs/*.codec.json`,
  `codec_search.done.json`, `candidate_files_{dev,test}/*.search.json` (per query the retained candidates at p = 64
  and 128), `prepared_{dev,test}/` (exhaustive top 10 and 32 and pool metrics for build 1, manifests).
- `results/imgquery/ce/scores_*.json`: reranker score of every scored (set, image, article) pair.
- `results/imgquery/qsets/`, `corpus/`, `emb/DONE_*.json`, `raw/` (query order and extraction lists): the inputs above.
- `results/saq1/imgsaq1/`: `RESULTS.json` (`per_seed`: SAQ1 estimate and + CE per build, and a recheck of SAQ2),
  per-build search records and reranker scores.
- `results/baselines_seed1/imgquery/tiptoe/`, `results/baselines_seeds/imgquery/tiptoe_s<s>/`: Tiptoe inputs manifest
  (`inputs/COMPLETE.json`), plaintext oracle, `tiptoe_results/` (harness record, decrypted top 100 per query),
  `rankings.txt`, `SUMMARY.json`.
- `results/baselines_seeds/imgquery/pacmann_runs/pac{192,768}_s<s>/`: `rankings.txt`, `run.log`, `cost_report.txt`,
  `diag.json` (requested, issued and served records), `cpu_report.json`; `quality/RESULTS.json` (`arms`: own and + CE
  metrics of every Tiptoe and PACMANN run, `rankings`), `quality/ce_*.json` (reranker scores).
- `results/pacmann_exact/`: `s<s>/rankings.txt`, `run.log`, `cost_report.txt`; `quality/RESULTS.json` (`exact_s<s>` and
  the Piano-client `priv_s<s>` rescored together); `wiki6m.json` (the regenerated document vectors equal the stored ones).

## Checks made during the run

- Every Tiptoe run compares its decrypted ranking with the plaintext integer-score oracle (`SUMMARY.json` status
  `PASS`); the port-offset binary returns the same ranks and scores as the earlier binary
  (`results/baselines_seeds/build/SMOKE_EQUAL.json`).
- `codec_search.done.json`: the packed SAQ records round-trip without mismatch and the reloaded estimator matches.
- `logs/pacmann_exact/diff.log`: per walk seed, how many top-10, top-32 and top-100 lists differ between the
  exact-delivery and Piano-client rankings (Wiki6M: 14, 12 and 17 top-10 lists of 400), with no short list.
- `logs/imgquery/*.log` and the `.ok` markers of `run_chain.sh`: every step finished.

## Known limits

- The choice of p used the rule of Section 6.2 on build 1 with the FP32 first stage and the reranker on the
  development images, but `score_img.py` reranked only at p = 64 and p = 128 (`CE_P`), so the rule chose between these
  two values (development images, build 1: p = 64 MRR@10 0.2178, nDCG@10 0.2443; p = 128 0.2145, 0.2411; both within
  the 0.005 tolerance of the best, and the rule takes the smaller p).
- Per-query metric values were not written; `RESULTS.json` holds per-run means, which the table modules average. The
  candidate files, rankings and reranker scores in this folder allow per-query recomputation.
- The `encoder` and `configuration` strings of the Tiptoe records (`inputs/COMPLETE.json`, `SUMMARY.json`) say
  "DenseOn"; they were carried over from the text-corpus scripts. The `source` field of the same records shows that the
  inputs were this run's jina-clip-v2 vectors.
- The PACMANN 768 rows were not rerun with every requested record delivered.

## Not included

The Wiki6M text, the InfoSeek files, the query images, every embedding (`emb/*.npy`), rotation and PCA matrices,
centroids, SAQ codes, Tiptoe records and graphs, PACMANN graphs and vectors, the Python environment and the model
weights. Everything except the source data and the weights is regenerable with the scripts in `src/`.
