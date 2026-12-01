# PILLAR: our re-implementation, released-style and adapted, on the text corpora

Written for the artifact release; it is not part of any measured pipeline. The files under `src/`, `results/` and
`logs/` are copies of what ran (server paths replaced by `/encore/...`).

## What this is

PILLAR (nguyen2026pillar, arXiv 2609.36326v2) was not run from its released code. Everything in this folder is **our
re-implementation** of its two retrieval structures, Bin and Tree, written from its paper and from rules of its released
code (the docstring of `src/pillar_cmp_1104/src/pl_run.py` says which rule comes from where). The released code was read
on 2026-11-04; the reading recorded no commit, and the repository's head on that day was
`ba8ed78f9e4fa564638c4b7dcd0a2ba78aabb39b` (section "PILLAR code that was read"). The re-implementation runs in
plaintext: a PIR only transports rows, so the candidate pool that a query would decode is computed directly from the
rows, and no PIR runs. The pool is ranked by cosine with
the variant's vectors, the first 256 are kept, and the ranking is scored like every other system (own nDCG@10 and
MRR@10, Crecall@32 over the first 32, nDCG@10 after the cross-encoder reranks the first 32). `COURIER` in script
comments and outputs is the earlier name of ENCORE.

## Paper items

- Table 3, released-style PILLAR row, six BEIR corpora -> `results/pillar_cmp_1104/results/<corpus>_PILLAR_QUALITY_minilm.json`,
  `per_variant.tree_C3_qstar_s{1,2,3}.own` (`ndcg_at10`, `qrels_candidate_recall`); MIRACL -> `experiments/miracl/results/base/pillar`.
- Table 3, PILLAR adaptation and "+ CE" -> `<corpus>_PILLAR_QUALITY_denseon192_tree.json`,
  `tree_C3_qstar_{pub_s1,leg_s2,leg_s3}` (`own`, and `17m.ndcg_at10` for + CE).
- Table S12, PILLAR 768 and "+ CE" -> `<corpus>_PILLAR_QUALITY.json`, same keys; NQ MiB and GiB -> `work/nq/COST_COUNTS.json`
  (node and (term, node) counts of the three orders) through the Piano formulas restated in
  `tools/tables/table_baselines_768.py` (PBC batching, mode C of `pl_batch_whatif.py`).
- Section 6.1, Bin -> `<corpus>_PILLAR_QUALITY_denseon192_bin.json`, `bin_beta3_t2500.17m.ndcg_at10`; configuration ->
  `pl_run.py` (`BIN_T`, `R_ROWS`).
- The cost modules that count PILLAR's PIR databases (`tools/tables/table_comm_select.py`, `_cost_raw.py`,
  `tools/claims/cost.py`) read `work/<corpus>/COST_COUNTS[_minilm].json`; the InsPIRe measurements of PILLAR's
  databases are in `experiments/pir_cost_same_backend`.
`tools/tables/table_baselines_new.py`, `table_baselines_768.py` and `tools/claims/baselines_text.py` recompute the quality
items.

## Variants

| Variant | Structure | Ranking vectors | Clustered order (Tree) | Runs | File (`results/pillar_cmp_1104/results/`), key | Paper items |
|---|---|---|---|---|---|---|
| Released-style | Tree C3, first q* query terms | `sentence-transformers/msmarco-MiniLM-L-6-v3` snapshot `fea93b3df3924e5649a4e322c345f951239d2c13` (PILLAR's MS MARCO encoder), normalized, PCA 384 -> 192 fitted on the first 100,000 documents (as the released `make_pca`: centered, no whitening), renormalized (`pl_minilm.py`) | k-means on these vectors, L = 4,096, 400,000 sampled documents (`RandomState(s-1)`), k-means seed s (`kmeans` of `src/lsweep_msmarco_1104/src/lbuild.py`), nearest centroid | s = 1, 2, 3 | `<corpus>_PILLAR_QUALITY_minilm.json`, `tree_C3_qstar_s{1,2,3}` | Table 3, block "Released", row "PILLAR$^\dagger$" (the dagger: our re-implementation; nDCG@10, Crecall@32) |
| Adaptation | Tree C3, first q* query terms | DenseOn (`lightonai/DenseOn` snapshot `cb9947ebccb33862d24e3c7ca2edb25e51acd887`) at PCA-192: PCA 768 -> 192 fitted on the whole corpus, centered, no whitening, renormalized (`pl_pca192.py`) | the cluster assignments of the three ENCORE builds of the corpus (`assignment_strict_cap1.5.u32` of builds `pub_s1`, `leg_s2`, `leg_s3`, see `experiments/quality_three_seeds`) | the three orders | `<corpus>_PILLAR_QUALITY_denseon192_tree.json`, `tree_C3_qstar_{pub_s1,leg_s2,leg_s3}` | Table 3, block "Our adaptations", the PILLAR row and its "+ CE" row; the PILLAR numbers of the abstract and Sections 1, 6.3 and 8 |
| 768 | Tree C3, first q* query terms | DenseOn 768 (ENCORE's rotated FP32 vectors, no reduction) | as the adaptation | the three orders | `<corpus>_PILLAR_QUALITY.json`, `tree_C3_qstar_<order>` | Table S12 rows "PILLAR 768" and its "+ CE" row; the NQ MiB and GiB cells through `work/nq/COST_COUNTS.json` |
| Bin | Bin, the first beta = 3 distinct query rows, R = 10^6 rows, t documents per row | DenseOn PCA-192 (as the adaptation) | none | one run (no clustering involved) | `<corpus>_PILLAR_QUALITY_denseon192_bin.json`, `bin_beta3_t2500` | Section 6.1: "2.4 to 34 points below" (+ CE nDCG@10, six BEIR corpora) and "2,500 documents for each of 10^6 keyword bins" |

Within each cluster the Tree order splits the documents recursively along their first principal direction (PILLAR does
not say how it clusters); the split uses the MiniLM vectors for the released-style variant and the DenseOn 768 vectors
otherwise (`pl_run.py`, `pca_order`).

Tree configurations, (B, r, q*, W, s, k_s), from PILLAR's Table 3 (`TREE` in `pl_run.py`): C1 (64, 128, 2, 50, 16, 32),
C2 (64, 128, 4, 50, 16, 64), **C3 (16, 128, 8, 400, 8, 256)**, C4 (64, 128, 8, 400, 4, 256), C5 (16, 8, 8, 400, 16, 256).
Every paper row uses C3 with q*: leaves of B = 16 documents in clustered order, r = 128 children per node, the first
q* = 8 distinct query terms, a beam of W = 400 nodes per level from the root, then sub-blocks of s = 8 documents inside
the W leaves, of which the best k_s = 256 are opened. A node's bound for a term is the uint8 quantum (scale 10) of
idf x BM25-tf(largest tf in the node, smallest document length in the node), the rule of the released `prepare_data.py`.
Bin configurations: t = 250, 1,000, 1,500, 2,000, 2,500 (`BIN_T`; PILLAR's Table 4 names them C1 250, C2 1,500,
C3 2,000, C4 2,500, C5 1,000, `pl_paper_table.py`), R = 1,000,000 rows (`R_ROWS`), term -> row
SHA-256(term || 0)[0:8] mod R, each term's best t documents by single-term BM25, colliding terms merged by the released
`mergeIntoBin` rule; the paper's Section 6.1 numbers use t = 2,500 (C4) with beta = 3.

Text side (`pl_common.py`, `pl_index.py`): the Tree and the BM25-only reference use a Lucene-EnglishAnalyzer-like
analyzer (lower case, alphanumeric tokens, possessive 's removed, Lucene's 33 English stop words, Porter stemmer) and
Pyserini's BM25 (k1 0.9, b 0.4, Lucene idf). Bin uses an index built with PILLAR-Bin's bluge analyzer (letter runs,
bluge's 174 English stop words, Porter in place of its Snowball stemmer, terms of 2-40 letters) and bluge's BM25 (k1 1.2,
b 0.75). The cross-encoder reranks the first 32 of each ranking (first 2,048 bytes of each text). Queries: 400 per
corpus.

The same JSON files hold the other configurations (Tree C1, C2, C4, C5; Tree with all query terms; Bin with every query
term, or capped at the released batch of 14 rows; BM25 alone in `<corpus>_PILLAR_QUALITY.json`); no table or claim
module reads them.

### What the released-style row models, and what it does not

It models: PILLAR's Tree C3 retrieval (bounds, beam, sub-blocks, q* = 8 terms) over a clustered order made from its own
encoder; its MS MARCO encoder with the released PCA procedure; the cosine ranking of the decoded pool.

It does not model:
- the PIR. Every lookup returns its row; the cells are those of a PIR that serves every lookup. In particular no quality
  run in this folder (or in `experiments/miracl`) drops a lookup: `pl_run.py` truncates only by the algorithm's own
  parameters (q*, W, k_s; for Bin beta or the 14-row cap). The batch PIR that PILLAR ships (Piano: a batch of b
  lookups split over b/2 partitions, two sub-queries per partition, `pl_costmodel.py`) appears only in the cost model,
  as traffic (`pl_costmodel.py` `batch_pir`, `pl_batch_whatif.py` mode `code`);
- PILLAR's own clustering, which its paper does not specify (we use k-means plus the recursive split above);
- PILLAR's analyzer for the Tree (we use the Lucene-like analyzer above); for Bin, Porter stands in for Snowball;
- a corpus-specific encoder: MiniLM-L-6-v3 is PILLAR's MS MARCO encoder, used here on every corpus.

## Inputs

- Corpora: the six BEIR corpora as the quality experiment prepared them (`docs_ordered.jsonl`, row i = DenseOn vector
  row i; not included); queries and judgments of its 400-query subsets (`data/queries/beir_<corpus>_selected400.json`).
- ENCORE's DenseOn FP32 vectors under the full 768-dimensional rotation (`fp32_prepared/vectors_pca.f32` of the quality
  campaign; not included) and the cluster assignments of the three ENCORE builds per corpus
  (`assignment_strict_cap1.5.u32` of each build of `experiments/quality_three_seeds`; for NQ they are included as
  `experiments/quality_three_seeds/results/work/builds/nq/<build>/prepared/assignment_strict_cap1.5.u32.gz`).
- Models: `sentence-transformers/msmarco-MiniLM-L-6-v3` snapshot `fea93b3df3924e5649a4e322c345f951239d2c13`
  (`work/<corpus>/minilm/MINILM.json`); `cross-encoder/ettin-reranker-17m-v1` with the identity record of the quality
  campaign's scorer (`model_metadata.json`, read by `pl_score.py`; scores taken from that campaign's caches by
  signature, or computed); `cross-encoder/ettin-reranker-150m-v1` (key `150m`; not used by the paper items here; its
  snapshot is the one in the run's model cache, not recorded in these outputs).
- Third-party code: none was run. PILLAR's released code was read for the rules named in `pl_run.py` and
  `pl_costmodel.py`, on 2026-11-04, when the repository's head was `ba8ed78f9e4fa564638c4b7dcd0a2ba78aabb39b` (the
  reading itself recorded no commit).
- From other folders: `src/lsweep_msmarco_1104/src/lbuild.py` is here because `pl_minilm.py` imports its `kmeans`
  (the same file is in `experiments/index_download_and_scaling/src/lsweep_msmarco/`); the analysis scripts read
  `COMM.json` and the index-download summary named under "How it ran".

## How it ran

On the server (`pillar_cmp_1104`, 2026-11-04), from `src/pillar_cmp_1104/src/`:
1. `run_index.sh`: `pl_index.py` per corpus (96 analyzer workers): CSR term frequencies, document lengths, document
   frequencies, vocabulary, analyzed query terms (`logs/.../index_<corpus>.log`).
2. `run_cands.sh`: `pl_run.py <corpus> index work` (DenseOn 768: BM25, Bin, Tree), six corpora in parallel;
   `run_score.sh`: `pl_score.py` per corpus on its GPU.
3. `run_minilm.sh`: `pl_minilm.py` (MiniLM vectors, PCA, k-means on the GPU), `pl_run.py ... minilm`, `pl_score.py ... minilm`.
4. `run_paper.sh`: `pl_pca192.py`, `pl_index.py ... bluge` (the Bin index), `pl_run.py ... denseon192 bin` and
   `... denseon192 tree`, `pl_score.py` per part. `run_split_tree.sh` ran MS MARCO's Tree with one process per
   clustered order and merged the three outputs.
5. `run_counts.sh`: `pl_cost_counts.py` per corpus for the DenseOn orders and the MiniLM orders (`work/<corpus>/COST_COUNTS*.json`).
Hardware: the server of the other baseline runs (the same `/encore/runs` root; described in
`experiments/baselines_tiptoe/results/followup_0917/baselines/RESOURCES.json`); the drivers name the GPUs by UUID. Times
in the logs are not used by any paper item.

The analysis scripts of `src/analysis/` (`pl_costmodel.py`, `pl_batch_whatif.py`, `pl_pir_swap.py`, `pl_paper_table.py`,
`pl_agg.py`) ran on a workstation, in a folder holding copies of the `*_PILLAR_QUALITY*.json` files and of the counts
(named `COST_COUNTS[_minilm]_<corpus>.json`) under `results/`, next to `../index_download/results/SUMMARY.json` (in this
release `experiments/index_download_and_scaling/results/index_download/SUMMARY.json`), and with `COMM.json` from a local
folder (`SCRATCH`; in this release `experiments/communication_as_designed/results/COMM.json`). Their outputs are
`results/analysis/*.md`, `PILLAR_COST.json` and `costmodel_stdout.txt`. The paper's cost cells do not come from these
outputs: the table and claim modules restate the formulas and recompute from `COST_COUNTS*.json`.

## Outputs

- `results/pillar_cmp_1104/results/<corpus>_PILLAR_QUALITY<suffix>.json` (`pl_score.py`): `per_variant` (one entry per
  configuration and order: `own`, `17m`, `150m` with `ndcg_at10`, `mrr_at10`, `qrels_candidate_recall` (Crecall@32),
  and `recall_at10` in the later files; `mean_pool`, the mean pool size), `summary` (means over the orders), `pairs`.
- `results/pillar_cmp_1104/work/<corpus>/COST_COUNTS[_minilm].json` (`pl_cost_counts.py`): per order and tree shape
  (B, r) the nodes and distinct (term, node) pairs of every level; `denseon192/PCA192.json` (variance kept);
  `minilm/MINILM.json` (model path, PCA fit size, k-means statistics per seed).
- `results/analysis/`: as described above. `costmodel_stdout.txt` begins with the check that the Piano formulas
  reproduce PACMANN's own cost reports (storage, offline and online KB per query) for 12 runs.
- `logs/pillar_cmp_1104/`: one log per step and corpus.

## Checks made during the run

- `pl_run.py` asserts that the number of DenseOn rows equals the number of indexed documents, that the query lists of
  the vectors and of the scorer agree, and that each Tree order is a permutation of all documents.
- `pl_score.py` asserts that every ranked document's text was found and that every cross-encoder score is finite; the
  17M scorer's `max_length` is checked against the campaign's identity record.
- `pl_costmodel.py` asserts that its formulas reproduce the 12 PACMANN cost reports exactly.

## Known limits

- A re-implementation: no PIR runs; PILLAR's released code was not executed; its clustering is not specified by its paper.
- The quality cells assume that every lookup is served (see above); only the cost model charges the released batching.
- The released-style row uses PILLAR's MS MARCO encoder on every corpus and our analyzer.
- Bin was run on the six BEIR corpora only (not on MIRACL).

## Not included

The BM25 indexes (`index/`, `index_bluge/`), the vectors (`docs192.npy`, `queries192.npy`, `pca.npz`), the k-means
assignments of the MiniLM orders (`assign_s*.u32`), the candidate pools (`CANDIDATES*.json`) and the driver status file.
All are regenerable with the scripts in `src/` from the corpora, ENCORE's vectors and the ENCORE builds' assignments.

## PILLAR code that was read (checked after the runs)

The released PILLAR code (`github.com/dkblackley/bins-go`, MIT) was read on 2026-11-04 to fix the rules of this
re-implementation; the reading recorded no commit. The repository's head on that day, from its commit history, was
`ba8ed78f9e4fa564638c4b7dcd0a2ba78aabb39b` (committed 2026-09-25); the repository has received further commits since
(head `71d0154315a4145d13ebdea6140ee9a7da0a9b5a` on 2026-11-19).
