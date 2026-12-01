# Third-party code

No third-party source tree is redistributed in this repository. Each component is identified by repository and
commit; our changes are given as patches or as separate source files, each with the evidence of what it changes.
Licenses are those of the LICENSE files in the checkouts we used.

## Pinned components

| Component | Repository | Commit | License | Role in the paper |
|---|---|---|---|---|
| InsPIRe | `github.com/google/private-membership`, folder `research/InsPIRe` | `037b451d7bb05e016d444f4fe98e0b3565a7fae1` | Apache-2.0 | PIR scheme of ENCORE and of the same-backend cost comparison |
| spiral-rs (dependency of InsPIRe) | `github.com/menonsamir/spiral-rs` | `6929441c6551769b7d099d3af3df347cde3bae7b` (pinned in InsPIRe's `Cargo.toml`) | MIT | lattice arithmetic |
| SAQ | `github.com/howarlii/SAQ` | `2163ebcedd0ad9c9f4de326e6ca7a860f9eafe52` | Apache-2.0 | quantization of the first-stage vectors |
| Tiptoe | `github.com/ahenzinger/tiptoe` | `ba7cae43ab8686328897aabd3b7f861622d8ac8a` | MIT | baseline |
| underhood (dependency of Tiptoe) | `github.com/ahenzinger/underhood` | `f053a81c63855e452fe0129302a6644b2d46d3ed` | MIT | |
| Microsoft SEAL 4.1.1 (dependency of Tiptoe) | `github.com/microsoft/SEAL` | `206648d0e4634e5c61dcf9370676630268290b59` | MIT | |
| PACMANN | `github.com/wuwuz/Pacmann` | `ac59599146e24dce6b75ddcff26ea3389bd36798` | MIT-style permission notice | baseline |
| NGT 2.2.2 (dependency of PACMANN) | `github.com/yahoojapan/NGT` | `17d2828dc8b9b161a0fa647ffd6ca516b74281b1` | Apache-2.0 | graph construction |
| Piano | `github.com/wuwuz/Piano-PIR-new` | `f7107cfadc15a0ac3df20f0bc64f126bf359b702` | no license file | PIR of PACMANN and PILLAR as designed |
| RAGtime-PIANO, Piano backend | `github.com/nd-dsp-lab/Piano-PIR-RAG-MODIFIED` | `34a61a4bed5f6303146247ebbb51bdd4dcdc8a0f` | no license file | backend measurements of the supplement |
| RAGtime-PIANO | `github.com/nd-dsp-lab/PIRRAG` | `faa6829a11e06f177a318e6db8ece1db32a695fc` | no license file | read for the layout of the published system |
| PILLAR | `github.com/dkblackley/bins-go` | read on 2026-11-04, not executed; the repository's head that day was `ba8ed78f9e4fa564638c4b7dcd0a2ba78aabb39b` (the reading itself recorded no commit) | MIT | reference for our re-implementation |

Python libraries (PyTorch, sentence-transformers, FAISS, PyLate, fast-plaid and others) are listed with their
versions in `env/`. Model checkpoints and datasets are in `docs/DATA.md`.

## Our changes

### InsPIRe: a measurement driver derived from the library's command-line driver

The InsPIRe library is used unmodified. What we wrote is a separate driver program, `inspire_actor.rs`, derived from
the library's own driver `research/InsPIRe/src/bin/inspire.rs` at the pinned commit and compiled against the
library crates. `experiments/inspire_driver/` holds the driver sources as they ran, the build command and the build
records; `third_party/inspire/inspire_actor_vs_upstream_driver.diff` is the complete diff of the driver that
produced the measurements against the upstream file (349 lines added, 370 removed). In summary the driver

- keeps the cryptographic kernels, the parameter selection and the key generation of the upstream driver;
- replaces the upstream benchmark loop, which runs client and server steps on a random database inside one function,
  by two roles: a server process that loads a database of real fixed-width records and a client process that never
  sees the database, connected by a local Unix socket;
- generates fresh secret and packing keys in every request and serializes them into the request; what is reused
  across requests is only the public packing parameters (`PackParams`), which do not depend on any key;
- adds a 15-bit record encoding with a self-test, exact byte counters for request, key and response, timers around
  each client and server step, and memory snapshots;
- writes the recovered record of every request so that a harness can compare it byte for byte with the database.

The source file carries a header comment naming the sha256 of the upstream file it was derived from,
`be58237d578862d0dc4f97d93d258f94c457f774c7062f5bb51bfc73a293b6bd`. That is the checksum of `src/bin/inspire.rs` at the
pinned commit with CRLF line endings; with the repository's LF endings the same file has sha256
`d4e789befdea98bfd6d4f79599f4df9274a8750cc6aa1691ee568d55778ac675`, the value in our build record. The driver is
therefore derived from the pinned revision.

### SAQ: one-line guard for dimension segments with exactly one bit

`third_party/saq/saq_onebit_guard.diff` changes `if (num_bits_ > 1)` to `if (num_bits_ > 0)` in
`saqlib/quantization/caq/caq_encoder.hpp`. Without it the encoder stores no code for a segment that the bit
allocation gives exactly one bit. `third_party/saq/build_saq_onebit_fix.py` builds the test program
`saq_onebit_gate.cpp` against the original and the patched header; `third_party/saq/validation.json` is its recorded
outcome: with the original header the 1-bit case stops with `missing_code` (required code size 320, present 0), with
the patch it passes, and the records produced for 0, 2 and 3 bits are byte-identical with and without the patch.
Every SAQ index of the paper was built with the patched header (`experiments/quality_three_seeds`).

### PACMANN: batching correction

The released batch-PIR client of PACMANN allots each partition `len(idx) / PartitionNum` sub-queries and silently
returns zeros for the requested records that exceed the allotment. `experiments/baselines_pacmann/patch/` holds the
correction (the allotment becomes `len(idx)`; every partition still issues the same number of sub-queries), the
counters that show how many requested records the released client returns, and the instrumentation we added for CPU
accounting. The experiment README says which rows of the paper use the released client, the corrected client, and
delivery of every requested record.

### Tiptoe: test harness and port offset

Tiptoe's code is unchanged apart from a port offset that lets several instances run side by side. Our harness is a
Go test file added to its `search/protocol` package; `experiments/baselines_tiptoe/` has both. The build replaced the
underhood requirement of Tiptoe's `go.mod`, a pseudo-version that the Go toolchain rejects, by a local checkout of the
same underhood commit; the `go.mod` and `go.sum` that were built are in `experiments/baselines_tiptoe/src/tiptoe_go_modules/`.

### RAGtime-PIANO: transport limit

The public backend sets the gRPC message limit to 12 MiB in its client and its server, which is too small for the
database size of NQ. `experiments/ragtime_piano/patch/` raises both to 96 MiB (two lines). The upstream repository
carries no license, so the patch quotes no more of it than the two changed lines.

### PILLAR: re-implementation

We did not run PILLAR's released code. `experiments/baselines_pillar/` is our own implementation of its Tree C3
configuration and of the cost model used for the "as designed" numbers; its README lists the parameters and where in
the PILLAR paper and code each comes from.
