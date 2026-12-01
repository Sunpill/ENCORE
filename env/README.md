# Environment

The experiments ran on one server, described below, with one exception: two runs of the Tiptoe adaptation (its first
k-means seed on Climate-FEVER and on DBpedia, 2026-11-03) ran on a second machine, on its cores 0-7 with
`GOMAXPROCS=8` and a Tiptoe binary rebuilt there (sha256 `2eec82c9...`;
`experiments/baselines_tiptoe/results/beir4_baselines_1103/<corpus>/tiptoe/tiptoe19_run.txt`). The configuration of
that machine was not recorded, and no time from those two runs is used by the paper; their rankings equal Tiptoe's
plaintext oracle (`experiments/baselines_tiptoe/README.md`). This file records what the server and its software were.

| File | What it is |
|---|---|
| `conda_encoder_env_20260729.yaml` | the conda specification (conda and pip packages with versions) of the encoder environment, named `plir_encbench`, as it was created on 2026-07-29; the scripts reach this environment as `/encore/base/micromamba/envs/encbench` (absolute paths, renamed for the release) or as `/encore/base/micromamba/envs/plir_encbench` (paths joined in the code, which the release did not rename, for example in `experiments/quality_three_seeds/src/quality_source/run_study.py`) |
| `python_encoder_env.txt` | `pip freeze` of the same encoder environment |
| `python_reranker_env.txt` | `pip freeze` of the cross-encoder environment (`ce_eval` in the scripts) |
| `python_image_env.txt` | `pip freeze` of the virtual environment of the image workloads |

The three `pip freeze` lists were captured on 2026-11-19; for a run before that date, a package upgraded in between
appears in its later version. Where a run recorded the versions it used, its experiment README gives them.

## Hardware

| Item | Value |
|---|---|
| CPU | 2 x Intel Xeon Gold 6448H, 32 cores per socket, 2 threads per core (128 logical CPUs), AVX-512 |
| NUMA | 2 nodes, one per socket; L3 cache 120 MiB per socket |
| Memory | 512 GiB installed (503 GiB reported by the operating system) |
| GPU | 8 x NVIDIA L40S, 46 GiB each (driver 580.178.04) |
| Storage | NVMe SSDs |
| Operating system | Ubuntu 24.04.4 LTS, Linux 6.8.0-146-generic, glibc 2.39 |
| CPU frequency governor | `powersave` (the default of the installation); simultaneous multithreading enabled |

The machine is shared. Other users' jobs ran while our measurements were taken, and their load was not under our
control. `docs/MEASUREMENT.md` says how each timing series dealt with this and which numbers are single runs.

GPUs were used to compute embeddings, to run the cross-encoders in the quality experiments, to build the
late-interaction indexes and for the GPU column of the reranker table. Every PIR measurement and every other timing
in the paper is CPU-only on pinned cores; `docs/MEASUREMENT.md` gives the core sets.

## Toolchains

| Tool | Version | Used for |
|---|---|---|
| Rust | nightly-2024-02-07 (pinned by the `rust-toolchain.toml` of InsPIRe) | InsPIRe library and our measurement driver |
| Go | 1.22.5 (the toolchain in the base directory that the build scripts use; the system Go 1.21.10 was not used) | Tiptoe, PACMANN, Piano, RAGtime-PIANO |
| GCC / G++ | 13.3.0 | SAQ adapter and first-stage scan (C++20), SEAL, NGT |
| CMake | 3.28.3 | third-party builds |
| Python | 3.11.15 in the three environments below | everything else |

Build commands and flags are in the README of each experiment that compiles something
(`experiments/inspire_driver`, `experiments/quality_three_seeds`, `experiments/baselines_tiptoe`,
`experiments/baselines_pacmann`) and in `docs/THIRD_PARTY.md`.

## Python environments

| File | Environment | Main packages |
|---|---|---|
| `python_encoder_env.txt` | text encoding, clustering, late-interaction indexes, first-stage evaluation | torch 2.11.0+cu126, sentence-transformers 5.3.0, transformers 5.3.0, faiss-cpu 1.14.3, pylate 1.6.0, fast_plaid 1.4.6.2110, beir 2.2.0 |
| `python_reranker_env.txt` | cross-encoder scoring, PIR harness scripts, aggregation | torch 2.13.0, sentence-transformers 5.7.0, transformers 5.15.0, numpy 2.4.6 |
| `python_image_env.txt` | image workloads (jina-clip-v2, jina-reranker-m0) | torch 2.11.0+cu126, transformers 4.46.3, sentence-transformers 5.3.0, timm 1.0.30, pillow 13.0.0 |

The tools under `tools/` that recompute the paper's numbers (`check_paper_numbers.py`, `tools/tables/`,
`tools/claims/`), `relocate.py`, `tools/smoke/pbc_placement_simulation.py` and the listing mode of
`fetch_inputs.py` need only the Python standard library (3.9 or newer). `tools/smoke/protocol_smoke.py` needs Python
3.10 or newer and numpy; `tools/figures/fig4_quality_tradeoffs.py` needs matplotlib to draw the figure (its check of
the plotted series runs without it); downloads from the Hugging Face hub with `fetch_inputs.py --run` need
`huggingface_hub`.
