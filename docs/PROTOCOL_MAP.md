# The protocol of the paper and the code of each step

Written for the artifact release; it is not part of any measured pipeline.

The protocol of the paper (Fig. 3, Section 5) has a setup and two stages. **No program of this repository runs a
whole private search for any number of the paper.** The quality numbers come from a plaintext pipeline that computes
what a search returns when every batch is placed (the correctness argument of Section 5: unless a batching fails, a
search returns what the plaintext pipeline returns). The cost numbers come from measuring one bucket of each public
PIR database shape with the InsPIRe driver and multiplying by the public bucket counts (`docs/MEASUREMENT.md`).

Below, for every step of Fig. 3: the files that implement it in the plaintext quality pipeline of the six BEIR corpora
(a script named without its folder is under `experiments/quality_three_seeds/src/`), the files of the PIR
measurements, and what no program does. Steps marked *(smoke)* are run with the as-run code on a synthetic corpus by
`tools/smoke/protocol_smoke.py` (its recorded output: `tools/smoke/protocol_smoke_output.txt`).

## Setup

1. **Embed**, DB' <- Embed(DB).
   - Quality: `encoder/encode_fp32.py` encodes the documents and the 400 queries with DenseOn in FP32 (CLS pooling,
     normalized, prompts `document: ` and `query: `). `quality_source/prepare_fp32.py` fits the PCA basis on the
     population covariance of all 768 dimensions and writes the rotated vectors, queries and centroids that the later
     steps read.
   - PIR: no step of its own; the stores below are built from these vectors.
2. **L clusters and their centroids.**
   - Quality: k-means in `published_build/build_routes.py` (first build: `faiss.Kmeans` on 400,000 sampled vectors of
     the legacy FP16 encoding written by `published_build/sketch_ce_any.py`) and `three_seeds/kmeans_seed.py` (builds
     2 and 3: the same call with other seeds). The three NQ centroid sets are included
     (`experiments/quality_three_seeds/results/work/builds/nq/<build>/prepared/centroids.npy.gz`).
3. **At most c vectors per cluster**, c = ceil(1.5 N / L).
   - Quality: `quality_source/prepare_fp32.py` (first build, step `strict_cap_assignment`) and the loop of `main()` in
     `three_seeds/prepare_seed.py` (every build): documents in the order `RandomState(perm_seed).permutation(N)`, each
     to the first cluster with room among its 64 nearest centroids by cosine, otherwise to the most similar centroid
     with room (`fallback_count`). MIRACL runs the same rule as the function `strict_cap` of
     `experiments/miracl/src/build.py`. *(smoke: both, on the same input, give the same assignment)*
4. **Quant**, (params, DB'') <- Quant(DB', {c_i}), codes of m bits.
   - Quality: `three_seeds/bin/saq_aligned_seed.cpp`, function `encode`: SAQ at the pinned commit with the one-line
     correction `published_build/saq_onebit_fix/patch.diff` quantizes the residual of each vector to the centroid of
     its cluster and packs a 4-byte document index in front of the code; `three_seeds/codec_search.py` runs it with
     `COURIER_SAQ_SEED`. The published build used `published_build/protocol_aligned/saq_aligned.cpp`. Entry sizes:
     the `<codec>.codec.json` files in `experiments/quality_three_seeds/results/work/builds/<corpus>/<build>/codecs/`.
5. **Concatenate the codes of a cluster and pad to cm bits**, giving the cluster database.
   - Quality: not needed; the scan reads the members of each probed cluster, and padding does not change the result.
   - PIR: a cluster record is a 4-byte member count, the packed entries of the members and zero bytes up to c entries
     (width c x entry + 4 bytes, `configs/pir.json`). The NQ cluster stores were written by the function
     `export_clusters` of `export_courier_stores.py`, **which is not in this repository**;
     `experiments/server_cpu_and_client_time/src/parallel_setup/records.py` imports it, rebuilds the NQ SAQ1 and SAQ2
     stores and finds them identical by sha256 to the measured ones
     (`experiments/server_cpu_and_client_time/results/parallel_setup/step1/records/RECORDS.json`).
     `experiments/pir_buckets_nq/src/client_lowbudget.py` (`prepare_case`) writes the same layout for the timing of the
     client components. Document records: the first 2,048 bytes of the text, zero padded (`records.py`). *(smoke: the
     same layouts)*
6. **BatchPIR.Setup** of the cluster database (batch p) and of the document database (batch R).
   - PIR: the public layout of the batch code: `build_directory` of `experiments/inspire_driver/src/run_inspire_nq_batch.py`
     stores every record in each of its distinct hash buckets among ceil(1.5 B) buckets (the hash family `h3`,
     SplitMix64 of the record id with three fixed seeds, in `experiments/placement_audit/src/pbc_layout_audit.py`);
     every bucket is padded to the size of the fullest one. *(smoke: also reproduces the bucket, size and record ids of
     the three NQ buckets measured for Tables 7 and S19)*. The InsPIRe setup of one bucket is `fn server` of
     `experiments/inspire_driver/src/inspire_actor.rs` (records cut into 15-bit limbs by `encode_record_15`,
     `YServer::new_rgswpir`, `perform_offline_precomputation_simplepir`), started by a harness: `run_case` of
     `ours_cpu.py` (series A), of `warm_minimal.py` (series B) and of `warm_cores.py` (series C), `run_wave` of
     `wave.py` (series D).
   - Not done: no program sets up every bucket of a database. One bucket of each shape, the fullest, was set up; the
     setup cost of a search is that cost times the bucket count (Supplement C.7).
7. **Send pp1, pp2 and params to the client.**
   - Not done: client and server always ran on one machine as two processes connected by a local Unix socket. The
     size of the client's public state is accounted from the stores (`RECORDS.json`, `public_client_state_bytes`).

## Stage 1

8. **q <- Embed(query); I1 = the p centroids nearest to q.**
   - Quality: the query embeddings of `encoder/encode_fp32.py`; `three_seeds/prepare_seed.py` writes `probes.u32`, the
     512 centroids nearest to each query by cosine, of which the scan uses the first p.
   - Client timing: `route` of `experiments/pir_buckets_nq/src/client_lowbudget.py` after a CPU encoding of the query;
     for the three timed queries the probes and the 32 candidates equal those of the quality pipeline
     (`experiments/pir_buckets_nq/results/lowbudget_costs/nq_b2_p128_r32/RESULTS.json`, `cpu_vs_frozen_gpu`). *(smoke)*
9. **BatchPIR.Query(pp1, I1).**
   - PIR, placement: `plan_requests` of `run_inspire_nq_batch.py` matches the p indices to distinct candidate buckets
     by a deterministic maximum matching (`maximum_matching` of `pbc_layout_audit.py`) and gives every bucket without an
     index a dummy position below the public bucket size. *(smoke)* The audit of 2026-09-16
     (`experiments/placement_audit/results/PBC.json`) placed every Stage 1 probe list and Stage 2 candidate batch of
     the NQ and HotpotQA quality runs, at p = 64, 256, 512 and R = 256; these are not the current operating points. The
     September Rust backend whose hash constants that audit checked placed batches by a randomized cuckoo procedure
     with 500 kicks; its source is not in this repository (`experiments/placement_audit/README.md`).
   - PIR, one bucket query: `fn client` of `inspire_actor.rs` (fresh secret key and packing keys, RGSW encryption of
     the column selector, the first-dimension query, `serialize_everything`).
10. **BatchPIR.Answer.** `perform_online_computation_simplepir_and_rgsw` in `fn server` of `inspire_actor.rs`; one
    request per bucket and measurement.
11. **BatchPIR.Recon, and parsing the records into codes.**
    - PIR, one bucket: `recover_how_many`, the decryption and `decode_record_15` in `fn client`; on every request
      `warm_minimal.verify` checks the whole decrypted response (the expected fields from `encode15`) and the
      recovered bytes.
    - A whole batch: `assemble_payload` of `run_inspire_nq_batch.py` returns the records in the requested order and
      drops the dummies. *(smoke)* The measurements produced per-bucket responses only.
12. **Esti(params, q, d_j) for every code, and the R largest.**
    - Quality: `quality_source/search.cpp`, the frozen first-stage scan (binary sha256 in
      `experiments/quality_three_seeds/results/inputs/quality_source_build/BUILD.json`): SAQ's estimator (`compAccurateDist` on the residual of the
      query to each probed centroid) over the members of the first p probes; the 256 best are kept as cosine estimates
      and `three_seeds/score_seed.py` takes the first R = 32.
    - Client timing: `client_lowbudget.py` runs a compiled scorer, `score_returned_saq`, on padded cluster records.
      **Its source is not in this repository.**

## Stage 2

13. **BatchPIR.Query(pp2, I2), Answer, Recon.**
    - PIR: the document database, buckets of 2,048-byte records, measured as in Stage 1 (`text_32` and the K = 10
      `text_10` in `experiments/pir_buckets_nq` and `experiments/pir_cost_same_backend`).
    - Quality: the texts of the candidates are read from the corpus file (`three_seeds/score_seed.py`), not fetched.
14. **Cross(query, doc_j), and the K largest.**
    - Quality: `three_seeds/score_seed.py`: `cross-encoder/ettin-reranker-17m-v1` on the query and the first 2,048 bytes
      of each candidate (on a GPU, with the score caches of earlier runs); final order by descending score, then
      document id; `metrics` on the first 10. *(smoke: `metrics`)* Larger rerankers: `experiments/reranker_ladder`.
    - Client timing: `measure_case` of `client_lowbudget.py` (CPU cross-encoder on the 32 texts, four threads).
15. **A batch that cannot be placed.** Section 3: the client drops the indices it cannot place and queries dummies in
    the buckets that received none.
    - Not done: **no program implements this path.** `plan_requests` stops with an error when the matching leaves an
      index unplaced ("PBC matching failed: stop without dropping targets"); `summarize_requests` of
      `pbc_layout_audit.py` counts dummies and infeasible batches without fetching anything;
      `experiments/placement_audit/src/pbc_delta_sim.py` estimates how often random batches fail (Supplement C.9).
      *(smoke: a constructed batch that cannot be placed, and how the as-run code treats it)*

## What no program of this repository does

- **Run a whole private search.** `run_inspire_nq_batch.py` has a mode (`--execute`) for Stage 1 and Stage 2 over all
  384 buckets of each stage for NQ queries 0, 200 and 399 (SAQ1, p = 256, R = 256), with the compiled scorer of step
  12 and a cross-encoder component (`ce_client_component.py`). Neither of those two is in this repository, and no file
  of the repository records that this mode ran. The per-search costs of the paper are per-bucket measurements times
  bucket counts, and no end-to-end latency was measured (`docs/MEASUREMENT.md`).
- Recover from a failed placement (step 15).
- Set up every bucket of a database, or send the public parameters over a network (steps 6 and 7).

## Other workloads

The same steps, in plaintext, for the other workloads: MIRACL `experiments/miracl/src/build.py` (k-means, `strict_cap`,
SAQ codes and scan through the seeded adapter, exact FP32) and `score.py`; Wiki6M
`experiments/wiki6m_infoseek/src/imgquery/` (`embed_corpus.py`, `embed_queries.py`, `kmeans_img.py`,
`prepare_seed_img.py`, `codec_search_img.py`, `score_img.py`); AToMiC `experiments/atomic/src/` (`embed_images.py`,
`embed_queries.py`, `kmeans_img.py`, `prepare_seed_img.py`, `codec_search_img.py`, `score_atomic.py`); the bit sweep and
the full evaluation splits `experiments/bit_sweep_full_split/src/`; the scan of the downloaded index
`experiments/index_download_and_scaling/src/index_download/index_scan.py`.
