# System variants in the paper

Each row of the paper's tables is one of the variants below. The experiment READMEs give the full parameters; this page
keeps the variants apart, because several of them share a name in the paper's tables.

## ENCORE

| Variant | Where | First stage | Second stage | PIR |
|---|---|---|---|---|
| FP32, SAQ1, SAQ2 (+ CE) | Tables 2, 3, 5, 6; S1-S11 | DenseOn 768-d (text) or jina-clip-v2 768-d (images); L = 4,096 (MIRACL 16,384) k-means centroids; capacity ceil(1.5 N / L); p clusters fetched; first-stage ranking by the full-precision vectors (FP32) or the SAQ estimator at 1 or 2 bits per dimension (0.5 to 4 bits in Table S2) | top R = 32 reranked by the cross-encoder on the first 2 KiB of each text (jina-reranker-m0 on images) | InsPIRe with the batch code of `configs/pir.json` |
| Estimator only | Table 2, S6 | as above, SAQ2 | none: the SAQ estimator's order | |
| Exhaustive | Tables 2, 5 | non-private exact search over all N vectors (no CE in Table 2; with CE where stated) | | none |

Operating points: `configs/corpora.json`. Quality is computed on the plaintext pipeline. The PIR returns exactly the
requested records (every response of the cost runs passed the byte comparison), so unless a batch placement fails
(supplement C.9, `experiments/placement_audit`) the private pipeline returns the same results on the same inputs.

## Baselines

| System | Row label in the paper | Encoder | Dimension | PIR backend | Delivery of the requested records | Folder |
|---|---|---|---|---|---|---|
| Tiptoe | Released | TAS-B (`msmarco-distilbert-base-tas-b`) | PCA-192, 5-bit integer slots | its own (SimplePIR) | all | `baselines_tiptoe` |
| Tiptoe | adaptation (with and without + CE) | DenseOn (text), jina-clip-v2 (images) | PCA-192, 5-bit slots with re-derived scaling | its own; Table 4 adds our K = 10 document round on InsPIRe | all | `baselines_tiptoe` |
| PACMANN | Released | TAS-B | PCA-192 | Piano | released batching: requested records beyond the per-partition allotment are never issued (19.0 to 42.5% lost) | `baselines_pacmann` |
| PACMANN | adaptation in Tables 3 and 5 | DenseOn / jina-clip-v2 | PCA-192 | quality: every requested record delivered (no PIR); cost (Table 4): costed on InsPIRe buckets | all | `baselines_pacmann` |
| PACMANN | 768 (Table S12) | DenseOn | 768 | Piano, corrected client | issued in full; Piano loses 0.07 to 0.72% | `baselines_pacmann` |
| PILLAR | Released (our re-implementation, marked with a dagger) | MiniLM (`msmarco-MiniLM-L-6-v3`) | PCA-192 | quality: every lookup served; cost: Piano with PILLAR's batching | quality: all; cost model: lookups beyond two per partition dropped | `baselines_pillar` |
| PILLAR | adaptation (our re-implementation of Tree C3) | DenseOn / jina-clip-v2 (AToMiC: BM25 over captions) | PCA-192 | quality: every lookup served; cost (Table 4): costed on InsPIRe buckets | all | `baselines_pillar` |
| PILLAR | 768 (Table S12) | DenseOn | 768 | as the adaptation | all | `baselines_pillar` |
| PILLAR | Bin (Section 6.1 only) | DenseOn | PCA-192 | not measured at full scale (two scaled-down buckets of t = 250 in Table S18) | | `baselines_pillar` |
| ColBERTv2 | CB1, CB2 (Table 6) | `colbertv2.0`, 128-d token vectors, 1- and 2-bit residual codecs | | three-stage protocol with 64 KiB pages on InsPIRe (Fig. S1) | all | `colbertv2_private` |
| LateOn | Table S13 | `lightonai/LateOn`, 128-d token vectors | | PyLate PLAID index, shard-wise; its PIR layout costed on InsPIRe | all | `lateon` |
| RAGtime-PIANO | Table S14 | released Piano backend only | | Piano | the released client silently drops requests beyond its epoch budget | `ragtime_piano` |

"+ CE" always means: the same 17M cross-encoder (jina-reranker-m0 on images) reranks the first 32 results of the row
above it, on the first 2 KiB of each text.

## Measurement series of the cost numbers

See `docs/MEASUREMENT.md`: series A (2026-11-19, one PIR backend for every system), B (September, NQ buckets with
real records), C (2026-11-03, communication as designed) and D (September single numbers).
