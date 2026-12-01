# AToMiC: text queries over images

Written for the artifact release; it is not part of any measured pipeline. The files under `src/`, `results/` and
`logs/` are copies of what ran (server paths replaced by `/encore/...`). `figure/DISPLAYED_IMAGES.json`,
`figure/RECHECK.json` and `results/ROW_IMAGE_IDS.json` were written for the release by the tools named below;
`figure/candidates.json` is the selection record of the run.

## What this is

The text-to-image task of the TREC 2023 AToMiC track: the 74 NIST-judged image-suggestion topics (a Wikipedia section
given as page title, section title and section text) over the 11,019,202 images of AToMiC-Images-v0.2, embedded by
jina-clip-v2 (image tower for the images, text tower for the queries) and reranked by jina-reranker-m0 on each
system's top 32. It covers exhaustive search, ENCORE with SAQ2 and SAQ1 at p = 64 and p = 128 (three builds), the
Tiptoe adaptation (three k-means seeds), the PACMANN adaptation at PCA-192 (walk seeds 1 to 3, with every requested
record delivered and with its Piano client) and the PILLAR adaptation (Tree C3, on the cluster order of the three
ENCORE builds). Because the judging pool did not include our runs, Judged@10 and the condensed nDCG'@10 are reported
next to nDCG@10. The folder also holds the record of the example queries of Fig. 1 and of the supplementary figure,
and a recheck of that selection against the released rankings. Retrieval quality only; no PIR cost.

## Paper items

- Table eval_atomic (`table_atomic.tex`): every cell -> the ranking files listed under Outputs, recomputed per query and
  run by `tools/tables/_atomic_metrics.py`; rows Exhaustive (`builds/s1/prepared_test/exact_top{10,32}.json`), Tiptoe
  (`tiptoe/s<s>/rankings.txt`), PACMANN (`pacmann_exact/s<s>/rankings.txt`), PILLAR (`pillar/rankings_c3_qstar_s<s>.txt`),
  ENCORE p = 64 and p = 128 (`builds/s<s>/candidate_files_test/strict_cap1.5__saq_b2__p<p>.candidates.tsv`); "+ CE"
  reranks a list's top 32 with `ce/ce_0*.json`. The module also asserts equality with the run's own metric files
  (`results/RESULTS.json` `per_run`, `CONDENSED.json`; `pacmann_exact/quality/`).
- Table 3 (`table_baselines_new.tex`), column AToMiC: N (millions) -> `results/corpus/prepared.done.json`; Tiptoe,
  PACMANN (every record delivered), PILLAR own and + CE, Crecall@32; Ours SAQ1 and SAQ2 at p = 64 (SAQ1 candidates:
  `strict_cap1.5__saq_b1__p64.candidates.tsv`).
- Section 6.1: 74 queries, 11,019,202 images, three judgment levels (`qsets/test/qrels.json`, `qsets/QUERIES.json`,
  `corpus/prepared.done.json`); 768 dimensions (`emb/DONE_*.json`, `qsets/QUERIES.json`).
- Section 6.3: at most 46% of a top 10 judged; ENCORE at p = 128 above the three baselines and at 89.5 to 93.3% of
  exhaustive search; the gaps 1.73-3.53, 4.08-6.81, 7.60-11.49 (all from the cells of Table eval_atomic); the two
  queries of Fig. 1 and three of the supplementary figure; "20 of the 74 queries" (see Recheck below).
- Fig. 1 and the supplementary figure: the query rows and, per system, the NIST judgment of its top image ->
  `figure/candidates.json`; the image ids, source URLs and grades of the twenty displayed images ->
  `figure/DISPLAYED_IMAGES.json`.
- The Table 3 statements over all nine workloads (abstract, Sections 1, 6.3, 8) use the AToMiC cells above.

`tools/tables/table_atomic.py`, `table_baselines_new_crossmodal.py` and `tools/claims/crossmodal_lateinteraction.py`
recompute all of these.

## Variants

| | ENCORE SAQ2 / SAQ1 | Exhaustive | Tiptoe | PACMANN | PILLAR |
|---|---|---|---|---|---|
| Encoder | jina-clip-v2, 768 dimensions | same | same vectors | same vectors | same vectors, PCA to 192 (centered, renormalized) for the pool ranking |
| Representation | rotation, SAQ 2 or 1 bit | full precision | PCA-192 on round(354 x), t = 16.64, five signed bits | PCA 768 -> 192 | BM25 over the images' caption fields (reference, alt-text, attribution; k1 0.9, b 0.4) |
| Structure | L = 4,096, capacity 4,036, p = 64 or 128, top 32 | all 11,019,202 images | 5,248 clusters, one probe, 20% duplication | graph walk (20 rounds, 3 walks, top 100) | Tree C3: B 16, r 128, q* 8, W 400, s 8, k_s 256 over ENCORE's clusters split by recursive PCA bisection |
| Delivery | plaintext | plaintext | Tiptoe's own protocol | every requested record delivered (`pacmann_exact`, used by the paper); its Piano client (`pacmann/runs`) | plaintext |
| Cross-encoder | jina-reranker-m0, top 32 | same | same | same | same |
| Seeds | builds 1-3: k-means seeds 1, 2, 3, sample seeds 0, 1, 2, SAQ seeds 20260915-20260917 | one run | k-means seeds 1234, 1235, 1236 | walk seeds 1, 2, 3 | trees on builds 1, 2, 3 |

All runs use the 74 queries of `qsets/test/query_ids.json`.

## Inputs

- AToMiC-Images-v0.2: 361 parquet shards, and the TREC 2023 topics and NIST judgments (`query.jsonl`, `qrels.jsonl`
  of the `nist2023` folder), read from the data folder `/encore/scratch/atomic` (`src/common.py`). A separate process
  downloaded them: `src/download/download.py`, which was kept next to the data and not in the run folder, with its log
  `logs/download.log`; `run_atomic.sh` waits until that log says `ALL_DONE`. The script pins no revision; the
  revisions it received are in the section "Download" below. `results/qsets/QUERIES.json`: 74 queries, 24,728
  judgments, 3,845 positives, every judged image present in the corpus, query text = `page_title. section_title.
  context_section_description`; the judgments of the 74 queries, as the scorer reads them, are
  `results/qsets/test/qrels.json` (source and license in `docs/DATA.md`). The dataset card of
  `TREC-AToMiC/AToMiC-Images-v0.2` carries the license tag cc-by-sa-4.0 (read from the card for the release, not
  recorded by the run).
- Models: `jinaai/jina-clip-v2` snapshot `e10d47f5691d0454a0fb5d13f46f2199b74cb436` (`src/common.py`), bf16, 768
  dimensions; `jinaai/jina-reranker-m0` snapshot `94bfe0aeb2d4dd7978362699cddd5893d4e0adc8` (`src/score_atomic.py`).
- PILLAR's analyzer and BM25 helpers: `src/pl_common.py` (a copy of the PILLAR comparison's helper, imported by
  `pillar_atomic.py`). Tiptoe and PACMANN binaries: see `experiments/baselines_tiptoe` and `experiments/baselines_pacmann`.

## How it ran

`src/start.sh` launches `src/run_atomic.sh` (resumable steps; a finished step leaves a marker `<step>.ok` in the
run's log folder, not copied):
1. wait for the download; `embed_images.py` on six GPUs; `embed_queries.py`; `prepare_corpus.py`; `kmeans_img.py`
   (three builds); `prepare_seed_img.py` (exhaustive top 10 and 32, assignments); `codec_search_img.py` (SAQ2; SAQ1
   by `run_saq1.sh`) at p = 64 and 128.
2. Tiptoe: `tiptoe/prep_tiptoe_atomic.py --seed 1234|1235|1236`, the Tiptoe harness, `tiptoe/collect_tiptoe_atomic.py`.
3. PACMANN: `prep_pacmann192.py`, then the PACMANN binary per walk seed with its Piano client (`results/pacmann/runs/`).
4. PILLAR: `pillar_atomic.py index 16`, `pca192`, `tree S` for builds 1 to 3.
5. `score_atomic.py todo|ce|metrics`: rerank every list's top 32, write `results/RESULTS.json` and `TABLE.md`;
   `condensed.py`: `CONDENSED.json`.
6. Later, PACMANN with every requested record delivered: `src/pacmann_exact/run_exact.sh` (same binary, graphs,
   queries and walk seeds, `-nonprivate`), scored by `score_exact_img.sh` into `results/pacmann_exact/quality/`.
7. Examples: `pick_examples.py` (selection, `figure/candidates.json`), `count_examples.py` (how many queries qualify
   under each rule; printed, not saved), `example_captions.py` (URL and captions of each candidate image),
   `extract_originals.py` (original image bytes of given ids; the files are not included), `rank_examples.py`
   (contact sheets of the candidates; not included).

Hardware: the shared measurement server; no time from this folder is used by the paper.

## Recheck of the figure examples and of "20 of the 74 queries"

The examples were picked by `pick_examples.py` on the rankings of the main run, in which PACMANN ran with its Piano
client; the PACMANN rows of the paper were later replaced by the runs with every requested record delivered.
`tools/figures/atomic_examples_check.py` applies the selection rule again to the released rankings, once with each
set of PACMANN rankings, and writes `figure/RECHECK.json`. Rule: top 1 after jina-reranker-m0 reranks each system's
top 32 (ENCORE: SAQ2, p = 128); a query qualifies when ENCORE's top image is judged relevant and the top image of
PILLAR, PACMANN and Tiptoe is not, in at least one run of every system. Findings:
- With either PACMANN ranking set, 15 queries qualify, and the outcome (run shown, number of runs in which the rule
  holds, image id, grade, and the consistency over the 12 runs) equals `candidates.json` for every query: no
  difference. All 20 displayed images are confirmed.
- The rule holds in all 12 runs (4 systems x 3 builds) on five queries: Feminism (projected-00011185-022), Library
  (projected-00017727-001), State (projected-00028151-002), Organism (projected-19653842-002) and Robotics
  (projected-20903754-001). The supplementary figure shows Feminism, Organism and State, Fig. 1 shows Robotics and
  Ganges (projected-00012448-002, which qualifies in fewer runs); Library is the fifth query of the caption.
- "ENCORE and PILLAR each rank a relevant image first, in at least two of three builds, on 20 of the 74 queries":
  20 for ENCORE SAQ2 at p = 128 and 20 for PILLAR (9 queries for both); for reference ENCORE at p = 64 20, PACMANN 7
  with either ranking set, Tiptoe 8. The count does not involve PACMANN, so the change of PACMANN rankings does not
  affect it. `count_examples.py` printed this count during the run, but its output was not saved; `RECHECK.json`
  holds the recomputed values.

## Images of the figures

`tools/figures/atomic_examples_manifest.py` lists the twenty displayed images from `candidates.json` in
`figure/DISPLAYED_IMAGES.json`: query, system, run, image id, NIST grade, reranker score, the source URL that the
AToMiC collection records for the image, and the file name in the manuscript. 18 of the 20 are Wikimedia Commons
files. Two are not: `robotics_tiptoe.jpg` (image `2cae99a2-35c3-3645-9825-1de3575f4de5`) is a file of the Ukrainian
Wikipedia (`upload.wikimedia.org/wikipedia/uk/...`), and `feminism_pacmann.jpg` (image
`caf596dc-4119-3eb8-a918-8cc7a4e59390`) is a file of the English Wikipedia (`.../wikipedia/en/8/85/Homeownership_by_household_type.jpg`).
No license or attribution was recorded for any of the twenty, and none of the image files is in this repository.
`tools/figures/atomic_row_ids.py` wrote `results/ROW_IMAGE_IDS.json` (corpus row -> image id for the 53,576 rows that
occur in the released ranking files, from the 361 shards) so that the rankings can be read without the images.

## Outputs

- `results/RESULTS.json` (`score_atomic.py metrics`): `summary`, `per_run` (per arm and run: own and + CE nDCG@10,
  MRR@10, Hit@10, Judged@10, Crecall@32), `rankings`, `scored_pairs`; `CONDENSED.json` (`condensed.py`): nDCG'@10 per
  arm; `TABLE.md`, `CONDENSED.md`: the same in text.
- `results/builds/s<s>/`: `KMEANS.json`, `assignment_stats.json`, `codecs/`, `codec_search*.done.json`,
  `candidate_files_test/*.candidates.tsv` (first-stage candidates as corpus rows, best first; SAQ1 and SAQ2, p = 64 and
  128) and `*.search.json` (search records); `prepared_test/` (exhaustive top 10 and 32 for build 1, pool metrics).
- `results/ce/ce_0*.json`: reranker score of every scored (query, image) pair.
- `results/tiptoe/s<s>/`: inputs manifest, plaintext oracle, `tiptoe_results/` (harness record, decrypted top 100),
  `rankings.txt`, `SUMMARY.json`.
- `results/pacmann/`: inputs manifest, `runs/pac192_s<s>/` (`rankings.txt`, `cost_report.txt`, `diag.json`,
  `cpu_report.json`); `results/pacmann_exact/`: `s<s>/rankings.txt`, run logs, `quality/{RESULTS,CONDENSED}.json`,
  `atomic.json`.
- `results/pillar/`: `INDEX.json` (BM25 index statistics), `PCA192.json`, `TREE_s<s>.json`, `rankings_c3_qstar_s<s>.txt`.
- `results/qsets/`, `corpus/`, `emb/DONE_*.json`: the inputs above; the query lists are also in `data/queries/atomic/`.
- `figure/candidates.json`, `DISPLAYED_IMAGES.json`, `RECHECK.json`: see the two sections above.

## Checks made during the run

- `prepare_corpus.py`: every embedded row kept, no duplicate image id (`corpus/prepared.done.json`); `qsets/QUERIES.json`:
  every judged and every positive image is in the corpus.
- Tiptoe: decrypted rankings equal the plaintext oracle (`SUMMARY.json` status). `logs/pacmann_exact/diff.log`: per walk
  seed, the number of lists that differ between the exact-delivery and Piano-client rankings (AToMiC: 2 of 74 top-10
  lists per seed), no short list. `logs/diag_check.out` (`src/diag_check.py`): where the small gap between the batch
  embedding path and `encode_image` (minimum cosine 0.9976 in the embedding check) comes from, on 64 images.
- `table_atomic.py` reproduces the run's own metric files to 1e-9 from the ranking files.

## Known limits

- The judging pool did not include these runs: on average at most 46% of a top 10 is judged, so nDCG@10 counts many
  unjudged images as not relevant; nDCG'@10 and Judged@10 are reported for that reason.
- Exhaustive search has one run.
- The selection of the examples used the Piano-client PACMANN rankings; the recheck above shows the same outcome with
  the exact-delivery rankings.
- The licenses of the displayed images were not checked by the run; two of them are not Commons files.

## Not included

The images and their parquet shards, the topics and judgments files as downloaded (the judgments of the 74 queries
are included as `results/qsets/test/qrels.json`), every embedding, rotation and PCA matrix,
centroids, SAQ codes, the BM25 index and PILLAR trees, Tiptoe records, PACMANN graphs, the image files of the figures
and the model weights. Everything except the source data and the weights is regenerable with the scripts in `src/`.

## Download (checked after the runs)

`src/download/download.py` is the script that fetched the data (log: `logs/download.log`, 2026-11-04, about 53 min for
the images). It calls `huggingface_hub.snapshot_download` for three dataset repositories without a pinned revision;
the revisions it received, read after the runs from the `main` reference files of its download cache, are:

| Dataset | Revision |
|---|---|
| `TREC-AToMiC/TREC-2023-Text-to-Image` (topics) | `55e4567289a74ddb0c809a221cc95f8c84d03365` |
| `TREC-AToMiC/atomic2023-small_text2image` (NIST 2023 queries and judgments) | `4316e0c5513cb9f46b8256dc5fc53da82dfa7ef3` |
| `TREC-AToMiC/AToMiC-Images-v0.2` (11,019,202 images, 363 files) | `dac7bbcb9c7deeb898b12859a2ea9d5b0c1ecc91` |

To fetch the same data, pass `revision=` with these values. The image repository is gated (its terms must be accepted
on the hub) and its card states the CC BY-SA 4.0 license; the two other cards state no license.

