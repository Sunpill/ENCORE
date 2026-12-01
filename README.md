# ENCORE: artifact repository

This repository accompanies the paper **"ENCORE: Private Retrieval Beyond Vector Similarity"** (Yunki Kim, Sunpill
Kim, Hyunjung Son, Jae Hong Seo; submitted to PVLDB Volume 20). It holds the code that ran, the raw outputs of the
runs, and tooling that recomputes every number of the paper from those outputs.

ENCORE is a two-stage private retrieval protocol: the client selects candidates with quantized embedding vectors that
it fetches through private information retrieval (PIR), fetches the candidates' texts through PIR as well, and
reranks them locally with a cross-encoder. During development the system was called COURIER; code identifiers, file
names and environment variables keep that name (`courier_*`, `COURIER_SAQ_SEED`).

## Check the paper's numbers in a minute

Nothing to install; Python 3.9 or newer.

```bash
python tools/check_paper_numbers.py
```

The tool reads the raw result files under `experiments/*/results`, recomputes every cell of every table of the paper
and every number stated in the running text, and compares them with the tables as printed
(`paper/tables/*.tex`, taken from the manuscript commit in `paper/MANUSCRIPT_COMMIT.txt`). `CHECK_OUTPUT.txt` is the
output of our last run. `CLAIMS.md` and `CLAIMS_TEXT.md` list, for every table and every in-text number, the raw
files it comes from and its kind: measured, derived by arithmetic from measured values, modelled (a cost model or a
projection), assumed (an extrapolation that rests on a stated assumption), configured (a constant set in code),
recorded (stated in a script comment or a record with no raw output behind it), or cited from other work. The
summary at the end of the output separates exact reproductions, values that match through a stated rounding
convention (`tools/conventions.json`), known differences between the paper and the raw files, numbers that the
repository cannot reproduce, and cited numbers; the tool exits with 0 only if no difference is left unexplained.

Two checks that need no data:

```bash
python tools/smoke/protocol_smoke.py                        # Python 3.10+ and numpy; seconds
python experiments/placement_audit/src/pbc_delta_sim.py 1000000   # standard library; about 12 minutes on a laptop
```

The first walks through the protocol of the paper (Fig. 3) on a small synthetic corpus in plaintext, with the as-run
assignment, centroid selection, batch layout, placement and record codec, and stand-ins for the models, the quantizer
and PIR (`docs/PROTOCOL_MAP.md`); its output should equal `tools/smoke/protocol_smoke_output.txt`. The second is the
batch-placement simulation of the supplement with the script that produced its log; it reproduces
`experiments/placement_audit/results/pbc_delta_sim.log` exactly apart from the run times.

## What is here

| Path | Content |
|---|---|
| `experiments/<name>/` | One folder per experiment as it ran: `README.md` (what it measures, variants, inputs, commands, outputs, checks, limits), `src/` (scripts and sources as they ran), `results/` (raw outputs of our runs) |
| `tools/` | Written for this release: `check_paper_numbers.py`, one module per table (`tools/tables/`), the in-text numbers (`tools/claims/`), the rounding conventions (`conventions.json`), figure scripts (`tools/figures/`), the protocol walk-through and a re-implementation of the placement simulation (`tools/smoke/`), `fetch_inputs.py` (models and datasets at the revisions of our runs), `relocate.py` (copies of the as-run scripts pointed at your own directories) |
| `paper/tables/` | The tables of the paper as printed (LaTeX, comments removed); `paper/TABLE_INDEX.md` maps table numbers to files and experiments |
| `docs/REPRODUCE.md` | How to rerun things, in tiers from "check the numbers" to "rebuild everything", with the resources each tier needs and a runbook for a fresh machine |
| `docs/PROTOCOL_MAP.md` | Every step of the protocol of the paper, and the files that implement it in the quality pipeline and in the PIR measurements |
| `docs/MEASUREMENT.md` | Hardware, core pinning, warmup and repetitions, timer boundaries, units, and which measurement series each cost number belongs to |
| `docs/CONFIGURATIONS.md` | The variants of every system that appear in the paper (encoder, dimensionality, PIR backend, batching, with or without the cross-encoder) and where each is built |
| `docs/DATA.md` | Datasets and model checkpoints: source, revision, license, what is redistributed here and what is not |
| `docs/THIRD_PARTY.md` | Third-party code: repository, pinned commit, license, and our changes as patches |
| `docs/NOT_INCLUDED.md` | What is absent from the repository, and why |
| `configs/` | Corpora and operating points, seeds, model revisions, PIR parameters, in machine-readable form |
| `data/queries/` | The query identifiers of every evaluation set used in the paper |
| `env/` | The measurement server and the software environments |
| `third_party/` | Patches to third-party code with the tests that show what they change |
| `PROVENANCE.tsv` | For every file copied from a run directory: its checksum here and the checksum of the file as it ran, the number of renamed paths and of recorded text fixes, and the kinds of those fixes |

## How the paper maps to the experiments

| Paper | Experiment folder(s) |
|---|---|
| Table 2 (quality of ENCORE), Tables S1, S3, S4, S6, S7, Fig. 4 | `quality_three_seeds`, `bit_sweep_full_split`, `miracl` |
| Table S2 (precision sweep), Table S8 (full evaluation splits) | `bit_sweep_full_split`, `quality_three_seeds` |
| Table S5 (reranker sizes) | `reranker_ladder` |
| Table S9 (separate development / test selection) | `dev_test_selection` |
| Table S11 (first-stage storage) | `storage_accounting` |
| Table 3 (retrieval quality of all systems), Table S12 | `baselines_tiptoe`, `baselines_pacmann`, `baselines_pillar`, `miracl`, `wiki6m_infoseek`, `atomic`, `quality_three_seeds` |
| Table 5, Fig. 1, Fig. S2 (text-to-image retrieval) | `atomic` |
| Table 6, Table S10 (ColBERTv2), Table S13 (LateOn) | `colbertv2_private`, `lateon` |
| Table S14 (released RAGtime-PIANO backend) | `ragtime_piano` |
| Table 4, Tables S18, S20, S21 (cost per search on one PIR backend) | `pir_cost_same_backend`, `tiptoe_first_stage_cost`, `inspire_driver` |
| Table 7, Table S19 (per-bucket measurements on NQ) | `pir_buckets_nq`, `inspire_driver` |
| Tables S15, S16, S17 (communication as designed) | `communication_as_designed`, `baselines_pillar` |
| Table 8 and the scaling paragraph of Section 6.5 | `index_download_and_scaling`, `miracl` |
| Server CPU time, client time and client storage sentences of Section 6.5 | `server_cpu_and_client_time` |
| Corpus update (Section 6.5) | `corpus_update` |
| Batch-placement audit and simulation (supplement) | `placement_audit` |

Table 1 of the paper compares protocols from the literature and Figs. 2, 3 and S1 define protocols; they hold no
measurements. `paper/TABLE_INDEX.md` has the same map per table file, and `CLAIMS_TEXT.md` covers the numbers that
appear only in the running text.

## What kind of evidence this is

- **One measurement campaign over several months, on one server, as separate run directories.** The exception: two
  runs of the Tiptoe adaptation (its first k-means seed on Climate-FEVER and on DBpedia) ran on a second machine with
  a Tiptoe binary rebuilt there (`experiments/baselines_tiptoe`, `env/README.md`). This repository is an organized
  copy of the run directories: the scripts as they ran and their outputs.
- **What differs from the files as they ran.** Absolute paths of our machines were renamed to placeholders under
  `/encore/` (`docs/REPRODUCE.md` says how to map them to your own layout). In addition, recorded text fixes replaced,
  in comments and strings only, mount names, local paths, account and workspace names, the second machine's address
  and account, host names, tool or person names inside identifiers and file names, the folder names of an earlier
  manuscript repository, and internal wording; addresses and accounts became placeholders (`SERVER`, `SERVER2`,
  `USER`). No fix changes what a script computes. `PROVENANCE.tsv` lists every copied file with its checksum as it ran and here, the number of renamed paths,
  the number of text fixes, and the kinds of those fixes (column `note`; the replaced text is not repeated).
- **Quality numbers** are computed from ranked outputs on the stated queries. Most of them are means of three runs
  that repeat the randomized steps (clustering, assignment order, quantization rotation, baseline index builds,
  late-interaction index builds); what the three runs vary differs by system (for PACMANN, the walk seed over one
  graph per corpus), and each experiment README says it. Some items are single runs or single builds, for example
  the separate development / test selection (Table S9), the reranker sizes (Table S5), the exhaustive AToMiC
  reference, the LateOn index sizes, PILLAR's Bin and every RAGtime-PIANO case; the experiment READMEs list them, and
  `docs/MEASUREMENT.md` gives the repetitions of every cost series (most PIR buckets were measured in one run).
- **Cost numbers are not end-to-end search timings.** Communication is the serialized length of requests (including
  the fresh keys of every request) and responses, times the public number of bucket queries. Server and client time
  per search are sums of per-bucket measurements times bucket counts. The paper's cost numbers come from four
  measurement series taken at different times; `docs/MEASUREMENT.md` identifies the series behind every table and
  sentence. No end-to-end latency of a full search was measured for any system, and no program in the repository
  runs a full private search: the quality pipeline runs the protocol's selection and reranking in plaintext, and the
  PIR measurements run the bucket queries of each round on records of the right shape (`docs/PROTOCOL_MAP.md`).
- **Baselines.** Tiptoe and PACMANN run their public code, pinned by commit, with the adaptations and the one
  correction described in their experiment folders. PILLAR is our own re-implementation of its Tree C3
  configuration. PACMANN and PILLAR are not executed on InsPIRe: their access patterns are costed on measured InsPIRe
  bucket shapes.

## What is not here

Corpus text, embeddings, indexes, PIR databases, model weights, images and third-party source trees are not in the
repository: they are large, covered by their own licenses, or regenerated by the included scripts. `docs/DATA.md`
tells where each input comes from and under which license; `docs/NOT_INCLUDED.md` lists every omission with its
reason and the script that regenerates it.

## License

Our own code and documentation in this repository are released under the Apache License 2.0 (`LICENSE`). Third-party
code is not redistributed here; patches to it follow the license of the patched project (`docs/THIRD_PARTY.md`).
Datasets and model checkpoints keep their own licenses (`docs/DATA.md`); two of the models used for the image
workloads are licensed for non-commercial use only.

## Citation

See `CITATION.cff`.
