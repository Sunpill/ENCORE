# Reproducing the results

The experiments behind the paper ran as one campaign over several months on one server (`env/README.md`); two
Tiptoe quality runs (its adaptation with the first k-means seed, on Climate-FEVER and on DBpedia) ran on a second
machine whose configuration was not recorded. Rerunning the experiments needs that class of machine, the public
datasets and models, and time. This document is organized in tiers, each of which checks more of the paper and needs
more resources; tiers 0 and 1 run on a laptop. The section "Fresh-machine runbook" gives three concrete reruns.
`docs/PROTOCOL_MAP.md` says which file implements each step of the protocol.

## Tier 0: recompute every number of the paper from the raw results (about a minute, any machine)

```bash
python tools/check_paper_numbers.py                 # every table and every in-text number
python tools/check_paper_numbers.py --verbose       # print every compared value
python tools/check_paper_numbers.py --only table_swap_cost
python tools/check_paper_numbers.py --write-claims  # also regenerate CLAIMS_TEXT.md and CLAIMS.md
```

Python 3.9+ and the standard library only. Each table module in `tools/tables/` reads the raw outputs of our runs under
`experiments/*/results` and recomputes its table cell by cell with the arithmetic written out in the module (means of
the three runs, differences, sums of per-bucket costs, ratios); the modules in `tools/claims/` do the same for the
numbers stated in the text. The tool compares every recomputed value with the paper as printed (`paper/tables/`, and
the printed values listed in the claim modules) and puts each in one class: exact; reproduced only through a rounding
convention of the paper (a difference or ratio of printed values, a truncation, a double rounding, rounding up or to a
round number, an exact tie), each listed with its unrounded value in `tools/conventions.json` and in the output;
matched only to a script comment (kind *recorded*); a known difference, with its reason; or a mismatch. It also lists
the numbers of the paper that no file supports, the cited ones, and cross-checks. It exits with status 0 only if no
value is a mismatch, every table cell with digits is covered, and `tools/conventions.json` lists exactly the values
that need a convention. The output starts with the date, the Python version and the manuscript commit
(`paper/MANUSCRIPT_COMMIT.txt`). `CHECK_OUTPUT.txt` is the output of our run; `CLAIMS.md` lists the raw files each table
module read and `CLAIMS_TEXT.md` the numbers of the text with their kind of evidence (measured, derived, modelled,
assumed, configured, recorded, cited).

Figure 4: `python tools/figures/fig4_quality_tradeoffs.py` rebuilds its three panels from the raw per-seed results,
checks them against the data file the figure was drawn from, and redraws it if matplotlib is installed.

## Tier 1: small checks of the mechanisms (minutes, laptop)

- `python tools/smoke/protocol_smoke.py` (Python 3.10+ and numpy, a few seconds, deterministic): a plaintext walk
  through the protocol on a synthetic corpus of 16,384 documents with the as-run code wherever it needs only Python
  and numpy: the capacity-constrained assignment (`strict_cap` of `experiments/miracl/src/build.py` and the loop of
  `experiments/quality_three_seeds/src/three_seeds/prepare_seed.py`, which must agree), centroid selection, the public
  batch-code layout, placement by maximum matching with dummy queries, the reassembly of a batch, the 15-bit record
  codec, the bucket shape of InsPIRe, and the metrics of the scorer. Embedding, k-means, SAQ, the PIR itself and the
  cross-encoder are plaintext stand-ins, marked in the output. It also checks that the as-run layout code reproduces
  the three NQ buckets measured for Tables 7 and S19, and it constructs a batch that cannot be placed, the one path of
  the protocol that no program of the repository implements. Compare your output with
  `tools/smoke/protocol_smoke_output.txt`.
- `python experiments/placement_audit/src/pbc_delta_sim.py 1000000`: the random-placement simulation of the batch
  code (supplement C.9), standard library only, about 12 minutes; it reproduces the stored log exactly.
  `python tools/smoke/pbc_placement_simulation.py` is a faster re-implementation with an option to draw the choices
  from the public hash family.
- `third_party/saq/build_saq_onebit_fix.py` with `third_party/saq/saq_onebit_gate.cpp`: shows that SAQ without our
  one-line guard stores no code for a one-bit segment, and that the guard changes nothing for 0, 2 and 3 bits (needs a
  C++20 compiler, Eigen, fmt, glog, gflags and the SAQ sources at the pinned commit; the recorded outcome is
  `third_party/saq/validation.json`).
- One PIR bucket with the measurement driver: runbook (ii) below.

## Tier 2: rerun one experiment on one corpus

Every folder in `experiments/` has a README with the inputs, the commands in the order they ran, and the outputs.
The scripts are the ones that ran, with absolute paths of our server replaced by placeholders under `/encore/`:

| Placeholder | Was |
|---|---|
| `/encore/runs/<name>` | the working directory of one experiment run |
| `/encore/base` | shared base directory: model cache, Python environments, upstream checkouts, prepared corpora |
| `/encore/scratch` | scratch disk of the image workloads |
| `/encore/archive` | archive disk (MIRACL, moved run directories) |
| `/encore/shared` | a job registry shared between runs |
| `/encore/remote` | the working folder on the second machine (the two Tiptoe runs above) |

On our server `/encore/base/runs` and `/encore/runs` were the same directory, and several scripts reach a run
directory through the first, so a new layout needs the one to lead to the other. `tools/relocate.py` writes copies of
the scripts with your own root in place of `/encore` and prints every change it makes (the repository is not modified):

```bash
python tools/relocate.py --root /your/dir --out /your/dir/src_copy                     # every experiment
python tools/relocate.py --root /your/dir --out /your/dir/src_copy --only quality_three_seeds \
    --update-manifests --stage --gpu-map GPU-<our UUID>=GPU-<yours>
```

`--stage` creates that link under your root and places what the quality scripts read from fixed places: the `bench`
package and the release markers; `--update-manifests` rewrites the source hashes in the copies so that the scripts'
self-checks pass on the relocated files; `--gpu-map` replaces the GPU UUIDs that several scripts select or assert (see
the docstring of the tool). Each experiment README names the run directory in which each script ran; put the relocated
copy there. Below, a location such as `/encore/runs/quality_seeds_0930` means that place under your root.

Good starting points:

- **Quality of ENCORE on NQ** (Table 2, first row): `experiments/quality_three_seeds`, runbook (i) below.
- **Cost of one bucket query** (one row of Table S18): `experiments/pir_cost_same_backend` with
  `experiments/inspire_driver`, runbook (ii) below. CPU only; the setup and memory columns of Tables 7 and S18 give
  the measured preprocessing time and peak memory of every shape.
- **A baseline on NQ**: `experiments/baselines_tiptoe` (runbook (iii)), `experiments/baselines_pacmann`,
  `experiments/baselines_pillar`.

Exact numbers depend on hardware for timings; message sizes and bucket counts do not, and quality numbers depend only
on the inputs, the seeds and the library versions in `env/`.

## Fresh-machine runbook

**None of the three reruns below has been run on a fresh machine.** They list, in order, the commands and files of
this repository that a rerun uses, the inputs to fetch, what to compare the outputs with, and the resources our
records show. Where a step needs something the repository does not hold, the step says so.

Common to all three:

- Linux on x86-64. The scripts call `taskset` with fixed core numbers (series A pins the server to cores 24-27 and the
  client to 28-31; some quality drivers use cores up to 127), read `/proc`, and import `fcntl` and `resource`. On a
  machine with fewer cores, change the core lists in the relocated copies.
- `python tools/fetch_inputs.py` lists the datasets and model checkpoints with the revisions our runs used;
  `--run --dest R --only ...` downloads them (models and hub datasets through `huggingface_hub`) to the places under
  `R` where the relocated scripts read them: checkpoints into the Hugging Face cache
  `R/base/hf_cache/hub/models--<org>--<name>/snapshots/<revision>/` (the scripts set `HF_HOME` to `R/base/hf_cache` and
  many name the snapshot folder), BEIR into `R/base/encbench/data/<corpus>/raw/`, MIRACL into `R/archive/miracl/raw/`,
  AToMiC into `R/scratch/atomic/`.
- Relocate the scripts with `tools/relocate.py` (Tier 2) and run the copies.
- **Portability.** The C++ programs were compiled with `-march=native` (the first-stage scan, the SAQ adapters and the
  SAQ gate: `-std=c++20 -O3 -march=native -ffp-contract=off -fopenmp`) and the Rust driver with `-C target-cpu=native`,
  on Xeon Gold 6448H CPUs with AVX-512. Rebuild them on the target machine: a binary built for one CPU can stop with an
  illegal instruction on another, and code built for another instruction set can round differently. The scripts that
  check the sha256 of our binaries (`codec_search.py` checks the scan; the cost harnesses check the driver through its
  build record) reject a rebuilt binary until that check is changed in the relocated copy.

### (i) Quality of ENCORE on NQ (Table 2, NQ row) from the included NQ build inputs

What the repository holds for NQ: per build, the k-means centroids and the capacity-constrained assignment, and the
PCA basis (the `.gz` files in `experiments/quality_three_seeds/results/work/builds/nq/<build>/prepared/`, sha256 in the
builds' `prepared.done.json`); the scripts of every step (`experiments/quality_three_seeds/src/`); the per-query
results to compare with. The section "Running the pipeline from this tree" of `experiments/quality_three_seeds/README.md`
lists every input of earlier run directories that the scripts read; the steps here follow it. With `R` your root:

```bash
python tools/fetch_inputs.py --run --dest $R --only nq lightonai/DenseOn cross-encoder/ettin-reranker-17m-v1
python tools/relocate.py --root $R --out $R/src_copy --only quality_three_seeds --update-manifests --stage \
    --gpu-map GPU-4ed2b07d-8b87-040c-7d41-069f56a7e760=GPU-<yours>
cd $R/base/encbench && python -c "import logging; from bench import data; data.ensure_dataset('nq', logging.getLogger())"
```

1. Inputs: the first command fetches the BEIR NQ archive (it checks the sha256 of `corpus.jsonl` against our run) and
   the two checkpoints into the cache layout above; the third writes `docs_ordered.jsonl`, whose sha256
   must be `source_corpus_sha256` of `experiments/quality_three_seeds/results/inputs/encoder_full_run/nq/COMPLETE.json`.
2. The published build's folder `/encore/runs/campaign_0915/quality/nq/` (query, judgment and document-id files,
   `input_manifest.json`, the first build's centroids `quantizer_raw.npz`) was written by
   `published_build/build_routes.py` from the legacy FP16 chunks of `published_build/sketch_ce_any.py`. Its manifest is
   included (`experiments/quality_three_seeds/results/inputs/published_build/nq/input_manifest.json`, with the sha256 of
   every chunk); with it in that folder, `three_seeds/legacy_encode.py` regenerates the chunks and accepts each only if
   its sha256 matches. **Gap:** `build_routes.py` takes the candidate query identifiers from the routed results of an
   earlier benchmark that is not included (README item 7); the 400 identifiers it selects are
   `data/queries/beir_nq_selected400.json`, drawn from the sorted judged identifiers `data/queries/beir_nq_full.json`,
   and the relocated copy must be changed by hand to read those.
3. FP32 embeddings: `encoder/encode_fp32.py nq /encore/runs/eval_0916/encoder_full_run_1789486361/nq` on one GPU (the
   later steps read this folder).
4. The frozen pipeline: its copy goes to `/encore/runs/eval_0916/quality_source_1789487068/`; compile `search.cpp` there
   (the command of `experiments/quality_three_seeds/results/inputs/quality_source_build/BUILD.json`) and the SAQ
   adapter (`published_build/build_saq_onebit_fix.py`, then `published_build/protocol_aligned/build_aligned.py`, SAQ at
   commit `2163ebcedd0ad9c9f4de326e6ca7a860f9eafe52`), then run `run_study.py nq
   /encore/runs/eval_0916/quality_campaign_1789487160/fresh_nq --encoded /encore/runs/eval_0916/encoder_full_run_1789486361/nq`.
5. The three builds, from the run directory `/encore/runs/quality_seeds_0930`, whose folder src holds the copy of
   `experiments/quality_three_seeds/src/three_seeds/` (`experiments/quality_three_seeds/README.md`, "How it ran",
   step 3):

   ```bash
   python3 src/build_saq_seed.py bin
   python src/make_prepare_plans.py work/plans
   bash src/chain.sh nq pub core pub_s1
   bash src/chain_v2.sh nq leg core leg_s1 leg_s2 leg_s3
   ```

   The k-means of the builds (`three_seeds/kmeans_seed.py`) can be skipped: unpack the included `centroids.npy.gz` of
   `pub_s1`, `leg_s2` and `leg_s3` to `/encore/runs/quality_seeds_0930/work/kmeans/nq__legacy__seed<s>/centroids.npy`,
   where the plans of `make_prepare_plans.py` look for them (seed 1 = the published centroids; the run found the
   retrained ones bit-identical); the build `pub_s1` reads the centroids that step 2 wrote.

Compare: the sha256 of the centroids and of the assignment in your `prepared.done.json` with the included ones (the
assignment depends on the FP32 embeddings, so a different GPU or library version can move a few documents); the entry
sizes in the `.codec.json` files of the builds (140 and 244 bytes); the per-query metrics in your
`/encore/runs/quality_seeds_0930/results/cells/nq/nq__<build>__core.json` with
`experiments/quality_three_seeds/results/cells/nq/`. To compare with the paper, copy your three NQ cell files over
those of a scratch copy of this repository and run `python tools/check_paper_numbers.py --only table_quality` there
(Table 2, NQ row: 57.81, 53.97, 61.28, 60.54, 61.24).

Resources our records show: the FP32 encoding of NQ took 159.8 minutes on one NVIDIA L40S with a peak GPU allocation
of 1.74 GiB (`experiments/quality_three_seeds/results/inputs/encoder_full_run/nq/COMPLETE.json`); k-means 453 s on
four threads (`experiments/quality_three_seeds/results/work/kmeans/nq__legacy__seed1/KMEANS.json`, a shared machine).
The embeddings take 7.7 GiB and their rotated copy as much again. The scripts refuse to start with less than 100 GiB
(`encode_fp32.py`, `run_study.py`) or 80 GiB (`prepare_seed.py`, `codec_search.py`, `score_seed.py`) of free disk. Our
runs took most cross-encoder scores from caches of earlier runs; a fresh run computes them (16,616 pairs for the first
NQ build, `experiments/quality_three_seeds/results/gate/nq__pub_s1__fresh_ce.json`; the time of that rescoring was not
recorded).

### (ii) One PIR bucket with the measurement driver

1. InsPIRe: the folder research/InsPIRe of `https://github.com/google/private-membership` at commit
   `037b451d7bb05e016d444f4fe98e0b3565a7fae1`, built with `cargo build --release` and the Rust toolchain
   `nightly-2024-02-07` (pinned by its `rust-toolchain.toml`).
2. The driver: `rustc` with the command recorded in
   `experiments/inspire_driver/results/build/compile_preflight_v1/BUILD.json` (source
   `experiments/inspire_driver/src/inspire_actor.rs`, `-C opt-level=3 -C target-cpu=native`, `--extern` for the eight
   rlibs of the InsPIRe build), with your paths. `compile_binary` of `experiments/inspire_driver/src/warm_minimal.py`
   assembles that command; it names the native build folder of our build (its name ends in `da9f60cef11153e4`), so
   check the name of yours. `experiments/inspire_driver/src/compile_preflight.py` writes the build record
   (`COMPLETE.json`, with the binary's sha256) that the harnesses check; it pins itself to core 69.
3. One shape: the copy of `experiments/pir_cost_same_backend/src` goes to `/encore/runs/inspire_swap_1119/src` (its run
   directory), the build record to `/encore/runs/followup_0917/client_cost_v2/compile_preflight_v1/COMPLETE.json`, and,
   from the run directory, with the settings of `experiments/pir_cost_same_backend/src/driver.sh`:

   ```bash
   RLIMIT_AS_GB=200 START_TIMEOUT_S=14400 python src/shape_cpu.py src/SHAPES_PLAN.json out <shape>
   ```

   It fills the fullest bucket of the shape with random records of the exact width
   (`numpy.random.default_rng(20261119)`, so no corpus is needed), runs one server and one client process pinned to
   cores 24-27 and 28-31, and checks every response field by field and byte by byte. The quickest shapes take about
   half a minute: for example `nq_pillar_c3_level2` (8,618 records of 136 B; setup 23.8 s, server peak resident
   memory 1.2 GiB). ENCORE's NQ buckets: `nq_ours_text32` (164,995 records of 2,048 B; setup 104.8 s, 8.7 GiB) and
   `nq_ours_cluster` (88 records of 239,612 B; setup 265.2 s, 25.6 GiB). These are the values of our run
   (`experiments/pir_cost_same_backend/results/RESULTS.jsonl`, `server_setup_wall_s`, `server_peak_rss_kb`,
   `case_seconds`).

Compare: `status` PASS and `payload_bytes` of your `VERIFIED.json` (in `out/<shape>/`) with
`experiments/pir_cost_same_backend/results/out/<shape>/VERIFIED.json`. Request and response bytes depend only on the
shape and must be equal (for `nq_ours_cluster`: 311,296 and 774,144 bytes); times depend on the machine (ours:
`server_cpu_s` in `RESULTS.jsonl`, 1.1034 core-s per request for `nq_ours_cluster`).

### (iii) Tiptoe on NQ (the adaptation, first k-means seed)

1. Inputs: Tiptoe at commit `ba7cae43ab8686328897aabd3b7f861622d8ac8a`, underhood
   `f053a81c63855e452fe0129302a6644b2d46d3ed`, SEAL `206648d0e4634e5c61dcf9370676630268290b59` and NGT
   (`experiments/baselines_tiptoe/README.md`, Inputs), and the rotated DenseOn vectors of NQ that step 4 of runbook (i)
   writes (`/encore/runs/eval_0916/quality_campaign_1789487160/fresh_nq/sweep_prepared`, read by
   `prepare_denseon_pca192.py`).
2. Build, as recorded (`experiments/baselines_tiptoe/results/followup_0917/baselines/jobs/build/COMMANDS.json`): SEAL
   and NGT with cmake into the prefix `/encore/runs/followup_0917/baselines/prefix` (SEAL with
   `-DSEAL_THROW_ON_TRANSPARENT_CIPHERTEXT=OFF -DSEAL_USE_INTEL_HEXL=ON -DSEAL_BUILD_TESTS=OFF -DSEAL_BUILD_EXAMPLES=OFF
   -DBUILD_SHARED_LIBS=ON`), hnswgo with `make`, then, in the Tiptoe tree with the `go.mod` and `go.sum` of
   `experiments/baselines_tiptoe/src/tiptoe_go_modules/` (a `replace` directive to a local underhood checkout) and our
   two added files from `experiments/baselines_tiptoe/src/followup_0917/baselines/source_v13/` (`matched_baseline_test.go`
   in the package search/protocol, `matched_binary.go` in search/corpus), `go mod download` with Go 1.22.5 at
   `/encore/base/goroot/go`. The run script below copies that tree from
   `/encore/runs/efficient_followup_0917/baselines_v3/tiptoe`, uses the Go caches under
   `/encore/runs/followup_0917/baselines/`, and compiles `tiptoe.test` itself.
3. Run: the copy of `experiments/baselines_tiptoe/src/tiptoe_pca192_0922/` goes to its run directory
   `/encore/runs/tiptoe_pca192_0922`; there, `bash run_tiptoe_pca192.sh`: build, a smoke run on three queries, the
   preparation (`prepare_denseon_pca192.py`: PCA-192, five-bit slots, 1,280 clusters with k-means seed 1234), the full
   run on cores 24-31 with `GOMAXPROCS=8`, and `collect_pca192.py`, which asserts that the decrypted rankings equal the
   plaintext integer-score oracle.

Compare: your `SUMMARY.json` with `experiments/baselines_tiptoe/results/tiptoe_pca192_0922/SUMMARY.json` (status PASS;
own nDCG@10 24.84 and MRR@10 23.09 over the 400 queries, per query in `per_query`), and the rankings with
`experiments/baselines_tiptoe/results/seeds_pacimg_1103/nq/tiptoe_s1/rankings.txt` and its oracle
`experiments/baselines_tiptoe/results/seeds_pacimg_1103/nq/tiptoe_s1/inputs/tiptoe_plaintext_oracle.json`. Table 3
prints the mean of three k-means seeds (25.57); seeds 2 and 3 ran with
`experiments/baselines_tiptoe/src/seeds_pacimg_1103/run_seeds.sh`.

Resources our records show (`SUMMARY.json` of that run, `tiptoe_results/COMPLETE.json` of
`experiments/baselines_tiptoe/results/seeds_pacimg_1103/nq/tiptoe_s1/`, and the server of
`experiments/baselines_tiptoe/results/followup_0917/baselines/RESOURCES.json`): database setup 745.2 s; per query
0.145 s for the ranking and 3.54 s for the hint-token phase on eight cores; a server hint of 1,098 MiB.

## Tier 3: everything

All folders, all corpora. Every measurement that involves randomness was repeated three times except the single-run
items that `docs/MEASUREMENT.md` and the "Known limits" of each experiment README list. The paper's runs used GPUs for
embeddings, rerankers and index builds, the server's 512 GiB of memory for the largest PIR buckets (the buckets were
processed one at a time; supplement C.7 gives the sums of per-bucket peaks, which are not concurrent memory), and disk
for embeddings and indexes (the ColBERTv2 indexes alone took about 1.5 TiB before they were deleted). We did not record
a total runtime; each experiment README gives the times its logs recorded.

## Inputs

`docs/DATA.md` lists every dataset and model checkpoint with its source, revision and license; `data/queries/` holds
the identifiers of every query set the paper uses; `configs/` holds the operating points, seeds, model revisions and
PIR parameters; `tools/fetch_inputs.py` downloads the public ones.
