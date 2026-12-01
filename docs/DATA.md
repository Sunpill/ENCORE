# Data and models

The repository redistributes no corpus text, query text, image or model weight. It does contain the identifiers of
every query set (`data/queries/`), the relevance judgments of the two image workloads in the form our scorers read
(listed under "Relevance judgments in this repository"), the raw outputs of our runs (`experiments/*/results`), and,
for NQ, the centroids, assignments and PCA basis of the three builds
(`experiments/quality_three_seeds/results/work/builds/nq/`). This page says where every input comes from, which
revision our runs used, and under which license it is distributed. License tags are those of the providers' cards on
2026-11-19; check the providers' terms before you redistribute anything.

## Datasets

| Dataset | Used for | Source | Revision used | License (provider) |
|---|---|---|---|---|
| BEIR NQ, HotpotQA, FEVER, Climate-FEVER, DBpedia-Entity | text workloads | the BEIR download server: `experiments/quality_three_seeds/src/encbench/bench/data.py` fetches `https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/<name>.zip` (`BEIR_URL` in `bench/registry.py`) with `beir.util.download_and_unzip` | the archives carry no version; each corpus is identified by the sha256 of its `corpus.jsonl` as downloaded (`corpus_sha256` in `experiments/quality_three_seeds/results/inputs/beir_prepared/<corpus>/_stats.json`) and by the sha256 of the canonical file built from it (`docs_ordered.jsonl`: `source_corpus_sha256` in `experiments/quality_three_seeds/results/inputs/encoder_full_run/<corpus>/COMPLETE.json`); both values are also in `configs/corpora.json` | the hub cards of the same data (`BeIR/<name>`) state CC BY-SA 4.0; the underlying Wikipedia / DBpedia content keeps its own terms |
| BEIR MS MARCO (dev judgments) | text workload | as above (`msmarco.zip`, split `dev`) | as above | the hub card says CC BY-SA 4.0; MS MARCO itself is released by Microsoft for non-commercial research under its own terms |
| MIRACL English v1.0 | text workload (32,893,221 passages, 799 dev queries, 400 training queries for selection) | hub `miracl/miracl-corpus` (66 `docs-*.jsonl.gz` files) and `miracl/miracl` (topics and judgments), fetched by `experiments/miracl/src/download.py` | branch `main` on 2026-11-05; the corpus files by LFS sha256 in `experiments/miracl/results/MANIFEST.json` (the branch head `d921ec7e349ce0d28daf30b2da9da5ee698bef0d` has had no commit since 2023-01-05); the development topics and judgments by size in the same manifest, the training topics and judgments by sha256 in `experiments/miracl/README.md` | Apache-2.0 (hub cards); Wikipedia text under CC BY-SA |
| InfoSeek and Wiki6M | image-to-text workload (6,084,491 articles, 400 test and 400 development images) | `infoseek_val.jsonl`, `infoseek_val_withkb.jsonl`, `Wiki6M_ver_1_0.jsonl.gz` from the InfoSeek release; query images from the M2KR image collection (on the hub as `BByrneLab/M2KR_Images`) | the files are named in `experiments/wiki6m_infoseek/README.md` (Inputs) and read by `experiments/wiki6m_infoseek/src/imgquery/common.py` and `sample_queries.py`; how they were downloaded was not recorded | InfoSeek / Wiki6M: the providers' terms (not checked by us); M2KR images: no license stated on the card, images come from their original sources |
| TREC 2023 AToMiC text-to-image | text-to-image workload (11,019,202 images, 74 NIST-judged queries) | hub `TREC-AToMiC/TREC-2023-Text-to-Image`, `TREC-AToMiC/atomic2023-small_text2image`, `TREC-AToMiC/AToMiC-Images-v0.2` (gated) | `55e4567289a74ddb0c809a221cc95f8c84d03365`, `4316e0c5513cb9f46b8256dc5fc53da82dfa7ef3`, `dac7bbcb9c7deeb898b12859a2ea9d5b0c1ecc91` (download script and log in `experiments/atomic`) | the image collection's card states CC BY-SA 4.0; the other two cards state none; each Wikimedia image keeps its own license |

### BEIR: from the archive to the files every encoder and scorer read

`bench/data.py` (`ensure_dataset`) is the as-run preparation of each BEIR corpus. Per corpus it downloads and unzips
`<name>.zip`, records the sha256 of `corpus.jsonl`, and writes, under `data/<corpus>/` of its base folder (on our
server `/encore/base/encbench/data/<corpus>/`):

- `docs_ordered.jsonl`, one line per document `{"i": row, "id": document id, "t": text}`, where `t` is the title, a
  space and the text (the text alone when there is no title), and the rows are in the order of the document ids
  sorted as strings (Python `sorted`). Row i of every embedding, cluster assignment and candidate list is document
  i of this file;
- `queries.jsonl` and `qrels_<split>.tsv` (`test`; `dev` for MS MARCO), the archive's files unchanged;
- `_stats.json`: `n_docs`, `n_queries` (queries with at least one judgment in the split), `n_qrels`, `corpus_sha256`
  and the byte size of `docs_ordered.jsonl`.

It then deletes the archive's `corpus.jsonl`. The six `_stats.json` of our runs are in
`experiments/quality_three_seeds/results/inputs/beir_prepared/`; `n_queries` is 3,452 (NQ), 7,405 (HotpotQA), 6,980
(MS MARCO), 6,666 (FEVER), 1,535 (Climate-FEVER) and 400 (DBpedia), 26,438 in all: the full evaluation splits of
Table S8 (`data/queries/beir_<corpus>_full.json`).

## Query sets

Identifiers only, in `data/queries/`:

| File | Content |
|---|---|
| `beir_<corpus>_selected400.json` | the 400 queries per BEIR corpus used for selection and comparison (sorted identifiers, positions floor(j Nq / 400)); DBpedia: all 400 |
| `beir_<corpus>_full.json` | all evaluation queries of each corpus (26,438 in total), Table S8 |
| `devtest_<corpus>_{all400,development200,test200}.json` | the separate selection study of Table S9 |
| `miracl_en_dev_all799.json`, `miracl_en_train_selected400.json` | MIRACL evaluation queries and the training queries used to select p |
| `wiki6m_infoseek/` | the 400 test and 400 development query images with their entities |
| `atomic/` | the 74 NIST-judged AToMiC queries |

## Relevance judgments in this repository

The judgments of the BEIR corpora and of MIRACL are not included; they are the `qrels` files of the distributions
above. The tree does contain these judgment files, written by our runs from the providers' files:

| File | Content | Written by | From | License |
|---|---|---|---|---|
| `data/queries/wiki6m_infoseek/{dev,test}/qrels.json` (copies of `experiments/wiki6m_infoseek/results/imgquery/qsets/{dev,test}/qrels.json`) | per query image (InfoSeek image id), the one relevant Wiki6M article as `{Wikidata entity id: 1}`; 400 images each | `experiments/wiki6m_infoseek/src/imgquery/embed_queries.py` | the entity annotations of InfoSeek validation (`infoseek_val.jsonl`, `infoseek_val_withkb.jsonl`) | InfoSeek's terms (not checked by us) |
| `experiments/atomic/results/qsets/test/qrels.json` | per AToMiC topic, every judged image with its NIST grade (0, 1 or 2); 74 topics, 24,728 judgments | `experiments/atomic/src/embed_queries.py` | `qrels.jsonl` of `TREC-AToMiC/atomic2023-small_text2image` at `4316e0c5513cb9f46b8256dc5fc53da82dfa7ef3` | the dataset card states no license |

Related files derived from the same annotations: `entities.json` next to the Wiki6M judgment files (the entity name
of each query image), `experiments/wiki6m_infoseek/results/imgquery/raw/query_order.tsv` (image id, entity id and
entity name of the 37,946 single-entity InfoSeek validation images in the seeded order that chose the queries), and
the NIST grades of the displayed images in `experiments/atomic/figure/`.

## Models

`configs/models.json` lists every checkpoint with its role and revision. Licenses on the hub cards:

| Model | License | Note |
|---|---|---|
| `lightonai/DenseOn`, `lightonai/LateOn` | Apache-2.0 | |
| `cross-encoder/ettin-reranker-{17m,150m,400m}-v1` | Apache-2.0 | |
| `colbert-ir/colbertv2.0` | MIT | |
| `sentence-transformers/msmarco-distilbert-base-tas-b`, `sentence-transformers/msmarco-MiniLM-L-6-v3` | Apache-2.0 | encoders of the "Released" baseline rows |
| `jinaai/jina-clip-v2`, `jinaai/jina-reranker-m0` | **CC BY-NC 4.0** | non-commercial use only; both load remote code from `jinaai/jina-clip-implementation` and `jinaai/xlm-roberta-flash-implementation` at the revisions in `configs/models.json` |

The training data of the models are not inputs of our experiments; the paper's supplement says which training mixtures
overlap with the evaluation domains.

## Fetching the inputs

`python tools/fetch_inputs.py` lists every model and dataset with the revision our runs used (no network access);
with `--run --dest R` it downloads them under `R`, the directory that replaces `/encore` in the scripts relocated by
`tools/relocate.py`, each to the place where those scripts read it (the tool's help lists the places), and for the
BEIR archives it checks the sha256 of each `corpus.jsonl` against our `_stats.json`.

## Derived data

Embeddings, cluster databases, PIR databases and indexes are regenerated by the scripts of each experiment;
`docs/NOT_INCLUDED.md` gives their sizes and the step that rebuilds each.
