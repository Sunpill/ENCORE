# mapping A2 primary: s=1 published centroids (pub_s1), s=2,3 regenerated PUBLISHED legacy FP16 input (leg_s2, leg_s3)

| corpus | p | arm | metric | s=1 | s=2 | s=3 | mean | min | max |
|---|---|---|---|---|---|---|---|---|---|
| nq | 128 | estionly | ndcg10 | 54.35 | 53.61 | 53.95 | 53.97 | 53.61 | 54.35 |
| nq | 128 | estionly | mrr10 | 49.54 | 49.10 | 49.33 | 49.32 | 49.10 | 49.54 |
| nq | 128 | estionly | qrels_candidate_recall | 84.50 | 83.38 | 84.25 | 84.04 | 83.38 | 84.50 |
| nq | 128 | estionly | ann_recall_at10 | 92.47 | 92.15 | 92.40 | 92.34 | 92.15 | 92.47 |
| nq | 128 | estionly | ann_top10_agreement | 84.38 | 83.73 | 83.70 | 83.93 | 83.70 | 84.38 |
| nq | 128 | fp32ce | ndcg10 | 61.76 | 61.53 | 60.54 | 61.28 | 60.54 | 61.76 |
| nq | 128 | fp32ce | mrr10 | 58.03 | 58.02 | 56.86 | 57.64 | 56.86 | 58.03 |
| nq | 128 | fp32ce | qrels_candidate_recall | 84.71 | 83.46 | 83.50 | 83.89 | 83.46 | 84.71 |
| nq | 128 | fp32ce | ann_recall_at10 | 92.50 | 92.18 | 92.45 | 92.38 | 92.18 | 92.50 |
| nq | 128 | fp32ce | ann_top10_agreement | 92.50 | 92.18 | 92.45 | 92.38 | 92.18 | 92.50 |
| nq | 128 | saq1ce | ndcg10 | 61.31 | 60.80 | 59.51 | 60.54 | 59.51 | 61.31 |
| nq | 128 | saq1ce | mrr10 | 57.96 | 57.48 | 56.01 | 57.15 | 56.01 | 57.96 |
| nq | 128 | saq1ce | qrels_candidate_recall | 82.12 | 80.83 | 81.08 | 81.35 | 80.83 | 82.12 |
| nq | 128 | saq1ce | ann_recall_at10 | 91.12 | 90.62 | 91.25 | 91.00 | 90.62 | 91.25 |
| nq | 128 | saq1ce | ann_top10_agreement | 74.22 | 73.20 | 72.78 | 73.40 | 72.78 | 74.22 |
| nq | 128 | saq2ce | ndcg10 | 61.65 | 61.34 | 60.71 | 61.24 | 60.71 | 61.65 |
| nq | 128 | saq2ce | mrr10 | 57.92 | 57.80 | 57.06 | 57.60 | 57.06 | 57.92 |
| nq | 128 | saq2ce | qrels_candidate_recall | 84.50 | 83.38 | 84.25 | 84.04 | 83.38 | 84.50 |
| nq | 128 | saq2ce | ann_recall_at10 | 92.47 | 92.15 | 92.40 | 92.34 | 92.15 | 92.47 |
| nq | 128 | saq2ce | ann_top10_agreement | 84.38 | 83.73 | 83.70 | 83.93 | 83.70 | 84.38 |
| nq | 128 | saq2ce_unbounded | ndcg10 | 61.40 | 61.41 | 61.24 | 61.35 | 61.24 | 61.41 |
| nq | 128 | saq2ce_unbounded | mrr10 | 57.66 | 57.77 | 57.59 | 57.67 | 57.59 | 57.77 |
| nq | 128 | saq2ce_unbounded | qrels_candidate_recall | 84.12 | 83.50 | 84.75 | 84.12 | 83.50 | 84.75 |
| nq | 128 | saq2ce_unbounded | ann_recall_at10 | 92.83 | 92.38 | 92.47 | 92.56 | 92.38 | 92.83 |
| nq | 128 | saq2ce_unbounded | ann_top10_agreement | 84.43 | 83.93 | 83.73 | 84.03 | 83.73 | 84.43 |
| nq | 128 | fp32ce_unbounded | ndcg10 | 61.73 | 61.61 | 61.07 | 61.47 | 61.07 | 61.73 |
| nq | 128 | fp32ce_unbounded | mrr10 | 58.01 | 58.00 | 57.39 | 57.80 | 57.39 | 58.01 |
| nq | 128 | fp32ce_unbounded | qrels_candidate_recall | 84.71 | 83.58 | 84.00 | 84.10 | 83.58 | 84.71 |
| nq | 128 | fp32ce_unbounded | ann_recall_at10 | 92.85 | 92.40 | 92.53 | 92.59 | 92.40 | 92.85 |
| nq | 128 | fp32ce_unbounded | ann_top10_agreement | 92.85 | 92.40 | 92.53 | 92.59 | 92.40 | 92.85 |
| nq | 128 | exhaustive | ndcg10 | 57.81 | 57.81 | 57.81 | 57.81 | 57.81 | 57.81 |
| nq | 128 | exhaustive | mrr10 | 52.61 | 52.61 | 52.61 | 52.61 | 52.61 | 52.61 |
| nq | 128 | exhaustive | qrels_candidate_recall | 77.83 | 77.83 | 77.83 | 77.83 | 77.83 | 77.83 |
| nq | 128 | exhaustive | ann_recall_at10 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 |
| nq | 128 | exhaustive | ann_top10_agreement | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 |
| hotpotqa | 128 | estionly | ndcg10 | 69.86 | 69.43 | 70.87 | 70.05 | 69.43 | 70.87 |
| hotpotqa | 128 | estionly | mrr10 | 84.78 | 84.42 | 86.51 | 85.24 | 84.42 | 86.51 |
| hotpotqa | 128 | estionly | qrels_candidate_recall | 76.62 | 75.88 | 77.88 | 76.79 | 75.88 | 77.88 |
| hotpotqa | 128 | estionly | ann_recall_at10 | 90.08 | 90.10 | 90.93 | 90.37 | 90.08 | 90.93 |
| hotpotqa | 128 | estionly | ann_top10_agreement | 78.03 | 78.50 | 78.75 | 78.42 | 78.03 | 78.75 |
| hotpotqa | 128 | fp32ce | ndcg10 | 76.55 | 75.89 | 77.26 | 76.56 | 75.89 | 77.26 |
| hotpotqa | 128 | fp32ce | mrr10 | 91.58 | 90.39 | 92.48 | 91.48 | 90.39 | 92.48 |
| hotpotqa | 128 | fp32ce | qrels_candidate_recall | 76.88 | 76.38 | 77.62 | 76.96 | 76.38 | 77.62 |
| hotpotqa | 128 | fp32ce | ann_recall_at10 | 90.55 | 90.38 | 91.25 | 90.73 | 90.38 | 91.25 |
| hotpotqa | 128 | fp32ce | ann_top10_agreement | 90.55 | 90.38 | 91.25 | 90.73 | 90.38 | 91.25 |
| hotpotqa | 128 | saq1ce | ndcg10 | 75.71 | 75.13 | 76.36 | 75.73 | 75.13 | 76.36 |
| hotpotqa | 128 | saq1ce | mrr10 | 91.36 | 90.62 | 92.03 | 91.33 | 90.62 | 92.03 |
| hotpotqa | 128 | saq1ce | qrels_candidate_recall | 75.38 | 74.75 | 76.38 | 75.50 | 74.75 | 76.38 |
| hotpotqa | 128 | saq1ce | ann_recall_at10 | 84.83 | 84.43 | 85.43 | 84.89 | 84.43 | 85.43 |
| hotpotqa | 128 | saq1ce | ann_top10_agreement | 65.43 | 64.75 | 65.95 | 65.38 | 64.75 | 65.95 |
| hotpotqa | 128 | saq2ce | ndcg10 | 76.25 | 75.40 | 77.29 | 76.31 | 75.40 | 77.29 |
| hotpotqa | 128 | saq2ce | mrr10 | 91.35 | 90.13 | 92.73 | 91.40 | 90.13 | 92.73 |
| hotpotqa | 128 | saq2ce | qrels_candidate_recall | 76.62 | 75.88 | 77.88 | 76.79 | 75.88 | 77.88 |
| hotpotqa | 128 | saq2ce | ann_recall_at10 | 90.08 | 90.10 | 90.93 | 90.37 | 90.08 | 90.93 |
| hotpotqa | 128 | saq2ce | ann_top10_agreement | 78.03 | 78.50 | 78.75 | 78.42 | 78.03 | 78.75 |
| hotpotqa | 128 | saq2ce_unbounded | ndcg10 | 75.83 | 75.66 | 77.35 | 76.28 | 75.66 | 77.35 |
| hotpotqa | 128 | saq2ce_unbounded | mrr10 | 91.00 | 90.09 | 92.48 | 91.19 | 90.09 | 92.48 |
| hotpotqa | 128 | saq2ce_unbounded | qrels_candidate_recall | 76.25 | 76.25 | 78.25 | 76.92 | 76.25 | 78.25 |
| hotpotqa | 128 | saq2ce_unbounded | ann_recall_at10 | 89.85 | 90.15 | 91.08 | 90.36 | 89.85 | 91.08 |
| hotpotqa | 128 | saq2ce_unbounded | ann_top10_agreement | 77.88 | 78.62 | 78.92 | 78.48 | 77.88 | 78.92 |
| hotpotqa | 128 | fp32ce_unbounded | ndcg10 | 76.21 | 75.97 | 77.32 | 76.50 | 75.97 | 77.32 |
| hotpotqa | 128 | fp32ce_unbounded | mrr10 | 91.25 | 90.37 | 92.23 | 91.28 | 90.37 | 92.23 |
| hotpotqa | 128 | fp32ce_unbounded | qrels_candidate_recall | 76.50 | 76.50 | 77.88 | 76.96 | 76.50 | 77.88 |
| hotpotqa | 128 | fp32ce_unbounded | ann_recall_at10 | 90.35 | 90.43 | 91.40 | 90.73 | 90.35 | 91.40 |
| hotpotqa | 128 | fp32ce_unbounded | ann_top10_agreement | 90.35 | 90.43 | 91.40 | 90.73 | 90.35 | 91.40 |
| hotpotqa | 128 | exhaustive | ndcg10 | 75.00 | 75.00 | 75.00 | 75.00 | 75.00 | 75.00 |
| hotpotqa | 128 | exhaustive | mrr10 | 88.96 | 88.96 | 88.96 | 88.96 | 88.96 | 88.96 |
| hotpotqa | 128 | exhaustive | qrels_candidate_recall | 78.00 | 78.00 | 78.00 | 78.00 | 78.00 | 78.00 |
| hotpotqa | 128 | exhaustive | ann_recall_at10 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 |
| hotpotqa | 128 | exhaustive | ann_top10_agreement | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 |
| msmarco | 64 | estionly | ndcg10 | 42.20 | 41.26 | 41.28 | 41.58 | 41.26 | 42.20 |
| msmarco | 64 | estionly | mrr10 | 36.30 | 35.11 | 35.37 | 35.59 | 35.11 | 36.30 |
| msmarco | 64 | estionly | qrels_candidate_recall | 76.25 | 75.75 | 75.25 | 75.75 | 75.25 | 76.25 |
| msmarco | 64 | estionly | ann_recall_at10 | 90.62 | 90.58 | 89.78 | 90.33 | 89.78 | 90.62 |
| msmarco | 64 | estionly | ann_top10_agreement | 83.68 | 83.95 | 82.60 | 83.41 | 82.60 | 83.95 |
| msmarco | 64 | fp32ce | ndcg10 | 41.93 | 41.23 | 41.23 | 41.47 | 41.23 | 41.93 |
| msmarco | 64 | fp32ce | mrr10 | 35.84 | 35.19 | 35.29 | 35.44 | 35.19 | 35.84 |
| msmarco | 64 | fp32ce | qrels_candidate_recall | 76.38 | 75.75 | 75.12 | 75.75 | 75.12 | 76.38 |
| msmarco | 64 | fp32ce | ann_recall_at10 | 90.62 | 90.60 | 89.78 | 90.33 | 89.78 | 90.62 |
| msmarco | 64 | fp32ce | ann_top10_agreement | 90.62 | 90.60 | 89.78 | 90.33 | 89.78 | 90.62 |
| msmarco | 64 | saq1ce | ndcg10 | 40.72 | 39.99 | 39.61 | 40.11 | 39.61 | 40.72 |
| msmarco | 64 | saq1ce | mrr10 | 34.94 | 34.21 | 33.90 | 34.35 | 33.90 | 34.94 |
| msmarco | 64 | saq1ce | qrels_candidate_recall | 73.12 | 73.00 | 71.12 | 72.42 | 71.12 | 73.12 |
| msmarco | 64 | saq1ce | ann_recall_at10 | 85.18 | 85.65 | 84.68 | 85.17 | 84.68 | 85.65 |
| msmarco | 64 | saq1ce | ann_top10_agreement | 67.77 | 68.67 | 68.28 | 68.24 | 67.77 | 68.67 |
| msmarco | 64 | saq2ce | ndcg10 | 41.96 | 41.18 | 41.33 | 41.49 | 41.18 | 41.96 |
| msmarco | 64 | saq2ce | mrr10 | 35.85 | 35.06 | 35.41 | 35.44 | 35.06 | 35.85 |
| msmarco | 64 | saq2ce | qrels_candidate_recall | 76.25 | 75.75 | 75.25 | 75.75 | 75.25 | 76.25 |
| msmarco | 64 | saq2ce | ann_recall_at10 | 90.62 | 90.58 | 89.78 | 90.33 | 89.78 | 90.62 |
| msmarco | 64 | saq2ce | ann_top10_agreement | 83.68 | 83.95 | 82.60 | 83.41 | 82.60 | 83.95 |
| msmarco | 64 | saq2ce_unbounded | ndcg10 | 41.96 | 41.00 | 41.53 | 41.50 | 41.00 | 41.96 |
| msmarco | 64 | saq2ce_unbounded | mrr10 | 35.85 | 34.82 | 35.63 | 35.43 | 34.82 | 35.85 |
| msmarco | 64 | saq2ce_unbounded | qrels_candidate_recall | 76.25 | 75.75 | 75.38 | 75.79 | 75.38 | 76.25 |
| msmarco | 64 | saq2ce_unbounded | ann_recall_at10 | 90.60 | 90.33 | 89.62 | 90.18 | 89.62 | 90.60 |
| msmarco | 64 | saq2ce_unbounded | ann_top10_agreement | 83.80 | 83.58 | 82.50 | 83.29 | 82.50 | 83.80 |
| msmarco | 64 | fp32ce_unbounded | ndcg10 | 41.90 | 41.09 | 41.37 | 41.45 | 41.09 | 41.90 |
| msmarco | 64 | fp32ce_unbounded | mrr10 | 35.86 | 34.99 | 35.47 | 35.44 | 34.99 | 35.86 |
| msmarco | 64 | fp32ce_unbounded | qrels_candidate_recall | 76.12 | 75.75 | 75.12 | 75.67 | 75.12 | 76.12 |
| msmarco | 64 | fp32ce_unbounded | ann_recall_at10 | 90.67 | 90.35 | 89.65 | 90.22 | 89.65 | 90.67 |
| msmarco | 64 | fp32ce_unbounded | ann_top10_agreement | 90.67 | 90.35 | 89.65 | 90.22 | 89.65 | 90.67 |
| msmarco | 64 | exhaustive | ndcg10 | 44.21 | 44.21 | 44.21 | 44.21 | 44.21 | 44.21 |
| msmarco | 64 | exhaustive | mrr10 | 37.45 | 37.45 | 37.45 | 37.45 | 37.45 | 37.45 |
| msmarco | 64 | exhaustive | qrels_candidate_recall | 66.88 | 66.88 | 66.88 | 66.88 | 66.88 | 66.88 |
| msmarco | 64 | exhaustive | ann_recall_at10 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 |
| msmarco | 64 | exhaustive | ann_top10_agreement | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 |
| fever | 128 | estionly | ndcg10 | 86.75 | 88.04 | 87.86 | 87.55 | 86.75 | 88.04 |
| fever | 128 | estionly | mrr10 | 88.30 | 89.61 | 89.41 | 89.11 | 88.30 | 89.61 |
| fever | 128 | estionly | qrels_candidate_recall | 92.56 | 93.46 | 93.19 | 93.07 | 92.56 | 93.46 |
| fever | 128 | estionly | ann_recall_at10 | 85.75 | 86.10 | 85.75 | 85.87 | 85.75 | 86.10 |
| fever | 128 | estionly | ann_top10_agreement | 78.55 | 78.65 | 78.57 | 78.59 | 78.55 | 78.65 |
| fever | 128 | fp32ce | ndcg10 | 89.04 | 89.51 | 89.66 | 89.41 | 89.04 | 89.66 |
| fever | 128 | fp32ce | mrr10 | 90.39 | 90.81 | 91.21 | 90.80 | 90.39 | 91.21 |
| fever | 128 | fp32ce | qrels_candidate_recall | 92.60 | 93.56 | 93.44 | 93.20 | 92.60 | 93.56 |
| fever | 128 | fp32ce | ann_recall_at10 | 85.78 | 86.15 | 85.83 | 85.92 | 85.78 | 86.15 |
| fever | 128 | fp32ce | ann_top10_agreement | 85.78 | 86.15 | 85.83 | 85.92 | 85.78 | 86.15 |
| fever | 128 | saq1ce | ndcg10 | 88.88 | 89.57 | 89.54 | 89.33 | 88.88 | 89.57 |
| fever | 128 | saq1ce | mrr10 | 90.42 | 90.97 | 91.31 | 90.90 | 90.42 | 91.31 |
| fever | 128 | saq1ce | qrels_candidate_recall | 92.29 | 93.40 | 93.06 | 92.92 | 92.29 | 93.40 |
| fever | 128 | saq1ce | ann_recall_at10 | 83.77 | 84.03 | 84.05 | 83.95 | 83.77 | 84.05 |
| fever | 128 | saq1ce | ann_top10_agreement | 67.97 | 68.30 | 68.67 | 68.32 | 67.97 | 68.67 |
| fever | 128 | saq2ce | ndcg10 | 88.96 | 89.41 | 89.63 | 89.33 | 88.96 | 89.63 |
| fever | 128 | saq2ce | mrr10 | 90.51 | 90.91 | 91.34 | 90.92 | 90.51 | 91.34 |
| fever | 128 | saq2ce | qrels_candidate_recall | 92.56 | 93.46 | 93.19 | 93.07 | 92.56 | 93.46 |
| fever | 128 | saq2ce | ann_recall_at10 | 85.75 | 86.10 | 85.75 | 85.87 | 85.75 | 86.10 |
| fever | 128 | saq2ce | ann_top10_agreement | 78.55 | 78.65 | 78.57 | 78.59 | 78.55 | 78.65 |
| fever | 128 | saq2ce_unbounded | ndcg10 | 89.21 | 89.67 | 89.88 | 89.58 | 89.21 | 89.88 |
| fever | 128 | saq2ce_unbounded | mrr10 | 90.76 | 91.16 | 91.59 | 91.17 | 90.76 | 91.59 |
| fever | 128 | saq2ce_unbounded | qrels_candidate_recall | 92.81 | 93.71 | 93.44 | 93.32 | 92.81 | 93.71 |
| fever | 128 | saq2ce_unbounded | ann_recall_at10 | 85.80 | 86.12 | 85.97 | 85.97 | 85.80 | 86.12 |
| fever | 128 | saq2ce_unbounded | ann_top10_agreement | 78.55 | 78.68 | 78.88 | 78.70 | 78.55 | 78.88 |
| fever | 128 | fp32ce_unbounded | ndcg10 | 89.29 | 89.76 | 89.91 | 89.66 | 89.29 | 89.91 |
| fever | 128 | fp32ce_unbounded | mrr10 | 90.64 | 91.06 | 91.45 | 91.05 | 90.64 | 91.45 |
| fever | 128 | fp32ce_unbounded | qrels_candidate_recall | 92.85 | 93.81 | 93.69 | 93.45 | 92.85 | 93.81 |
| fever | 128 | fp32ce_unbounded | ann_recall_at10 | 85.85 | 86.17 | 86.05 | 86.02 | 85.85 | 86.17 |
| fever | 128 | fp32ce_unbounded | ann_top10_agreement | 85.85 | 86.17 | 86.05 | 86.02 | 85.85 | 86.17 |
| fever | 128 | exhaustive | ndcg10 | 90.94 | 90.94 | 90.94 | 90.94 | 90.94 | 90.94 |
| fever | 128 | exhaustive | mrr10 | 92.31 | 92.31 | 92.31 | 92.31 | 92.31 | 92.31 |
| fever | 128 | exhaustive | qrels_candidate_recall | 95.92 | 95.92 | 95.92 | 95.92 | 95.92 | 95.92 |
| fever | 128 | exhaustive | ann_recall_at10 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 |
| fever | 128 | exhaustive | ann_top10_agreement | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 |
| climate-fever | 64 | estionly | ndcg10 | 36.29 | 36.05 | 37.59 | 36.65 | 36.05 | 37.59 |
| climate-fever | 64 | estionly | mrr10 | 48.07 | 48.46 | 50.63 | 49.06 | 48.07 | 50.63 |
| climate-fever | 64 | estionly | qrels_candidate_recall | 52.71 | 51.78 | 53.73 | 52.74 | 51.78 | 53.73 |
| climate-fever | 64 | estionly | ann_recall_at10 | 92.78 | 91.53 | 93.82 | 92.71 | 91.53 | 93.82 |
| climate-fever | 64 | estionly | ann_top10_agreement | 81.95 | 80.30 | 82.45 | 81.57 | 80.30 | 82.45 |
| climate-fever | 64 | fp32ce | ndcg10 | 40.80 | 40.18 | 40.63 | 40.53 | 40.18 | 40.80 |
| climate-fever | 64 | fp32ce | mrr10 | 53.96 | 53.11 | 52.93 | 53.33 | 52.93 | 53.96 |
| climate-fever | 64 | fp32ce | qrels_candidate_recall | 54.05 | 52.89 | 54.25 | 53.73 | 52.89 | 54.25 |
| climate-fever | 64 | fp32ce | ann_recall_at10 | 92.93 | 91.70 | 93.97 | 92.87 | 91.70 | 93.97 |
| climate-fever | 64 | fp32ce | ann_top10_agreement | 92.93 | 91.70 | 93.97 | 92.87 | 91.70 | 93.97 |
| climate-fever | 64 | saq1ce | ndcg10 | 40.19 | 39.41 | 41.19 | 40.26 | 39.41 | 41.19 |
| climate-fever | 64 | saq1ce | mrr10 | 53.76 | 53.00 | 53.63 | 53.46 | 53.00 | 53.76 |
| climate-fever | 64 | saq1ce | qrels_candidate_recall | 50.89 | 50.35 | 53.19 | 51.48 | 50.35 | 53.19 |
| climate-fever | 64 | saq1ce | ann_recall_at10 | 89.28 | 87.88 | 91.18 | 89.44 | 87.88 | 91.18 |
| climate-fever | 64 | saq1ce | ann_top10_agreement | 68.62 | 67.10 | 70.92 | 68.88 | 67.10 | 70.92 |
| climate-fever | 64 | saq2ce | ndcg10 | 40.33 | 39.68 | 40.57 | 40.20 | 39.68 | 40.57 |
| climate-fever | 64 | saq2ce | mrr10 | 53.34 | 52.61 | 52.91 | 52.95 | 52.61 | 53.34 |
| climate-fever | 64 | saq2ce | qrels_candidate_recall | 52.71 | 51.78 | 53.73 | 52.74 | 51.78 | 53.73 |
| climate-fever | 64 | saq2ce | ann_recall_at10 | 92.78 | 91.53 | 93.82 | 92.71 | 91.53 | 93.82 |
| climate-fever | 64 | saq2ce | ann_top10_agreement | 81.95 | 80.30 | 82.45 | 81.57 | 80.30 | 82.45 |
| climate-fever | 64 | saq2ce_unbounded | ndcg10 | 40.51 | 39.65 | 40.57 | 40.25 | 39.65 | 40.57 |
| climate-fever | 64 | saq2ce_unbounded | mrr10 | 53.60 | 52.57 | 52.95 | 53.04 | 52.57 | 53.60 |
| climate-fever | 64 | saq2ce_unbounded | qrels_candidate_recall | 52.90 | 51.78 | 53.78 | 52.82 | 51.78 | 53.78 |
| climate-fever | 64 | saq2ce_unbounded | ann_recall_at10 | 92.78 | 91.40 | 93.78 | 92.65 | 91.40 | 93.78 |
| climate-fever | 64 | saq2ce_unbounded | ann_top10_agreement | 82.03 | 80.28 | 82.50 | 81.60 | 80.28 | 82.50 |
| climate-fever | 64 | fp32ce_unbounded | ndcg10 | 40.93 | 40.14 | 40.64 | 40.57 | 40.14 | 40.93 |
| climate-fever | 64 | fp32ce_unbounded | mrr10 | 54.09 | 53.09 | 52.97 | 53.38 | 52.97 | 54.09 |
| climate-fever | 64 | fp32ce_unbounded | qrels_candidate_recall | 54.26 | 53.03 | 54.22 | 53.84 | 53.03 | 54.26 |
| climate-fever | 64 | fp32ce_unbounded | ann_recall_at10 | 92.93 | 91.58 | 93.93 | 92.81 | 91.58 | 93.93 |
| climate-fever | 64 | fp32ce_unbounded | ann_top10_agreement | 92.93 | 91.58 | 93.93 | 92.81 | 91.58 | 93.93 |
| climate-fever | 64 | exhaustive | ndcg10 | 36.78 | 36.78 | 36.78 | 36.78 | 36.78 | 36.78 |
| climate-fever | 64 | exhaustive | mrr10 | 48.72 | 48.72 | 48.72 | 48.72 | 48.72 | 48.72 |
| climate-fever | 64 | exhaustive | qrels_candidate_recall | 42.38 | 42.38 | 42.38 | 42.38 | 42.38 | 42.38 |
| climate-fever | 64 | exhaustive | ann_recall_at10 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 |
| climate-fever | 64 | exhaustive | ann_top10_agreement | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 |
| dbpedia | 128 | estionly | ndcg10 | 39.96 | 41.14 | 40.85 | 40.65 | 39.96 | 41.14 |
| dbpedia | 128 | estionly | mrr10 | 72.03 | 73.50 | 73.77 | 73.10 | 72.03 | 73.77 |
| dbpedia | 128 | estionly | qrels_candidate_recall | 34.43 | 35.63 | 34.86 | 34.97 | 34.43 | 35.63 |
| dbpedia | 128 | estionly | ann_recall_at10 | 84.22 | 84.50 | 84.25 | 84.33 | 84.22 | 84.50 |
| dbpedia | 128 | estionly | ann_top10_agreement | 75.38 | 75.60 | 75.35 | 75.44 | 75.35 | 75.60 |
| dbpedia | 128 | fp32ce | ndcg10 | 42.03 | 43.60 | 42.75 | 42.79 | 42.03 | 43.60 |
| dbpedia | 128 | fp32ce | mrr10 | 74.51 | 77.04 | 76.12 | 75.89 | 74.51 | 77.04 |
| dbpedia | 128 | fp32ce | qrels_candidate_recall | 34.79 | 36.15 | 35.24 | 35.40 | 34.79 | 36.15 |
| dbpedia | 128 | fp32ce | ann_recall_at10 | 84.40 | 84.68 | 84.40 | 84.49 | 84.40 | 84.68 |
| dbpedia | 128 | fp32ce | ann_top10_agreement | 84.40 | 84.68 | 84.40 | 84.49 | 84.40 | 84.68 |
| dbpedia | 128 | saq1ce | ndcg10 | 41.97 | 43.56 | 42.87 | 42.80 | 41.97 | 43.56 |
| dbpedia | 128 | saq1ce | mrr10 | 74.73 | 75.88 | 76.37 | 75.66 | 74.73 | 76.37 |
| dbpedia | 128 | saq1ce | qrels_candidate_recall | 33.44 | 34.75 | 34.11 | 34.10 | 33.44 | 34.75 |
| dbpedia | 128 | saq1ce | ann_recall_at10 | 82.10 | 82.73 | 82.38 | 82.40 | 82.10 | 82.73 |
| dbpedia | 128 | saq1ce | ann_top10_agreement | 66.17 | 65.83 | 66.12 | 66.04 | 65.83 | 66.17 |
| dbpedia | 128 | saq2ce | ndcg10 | 42.13 | 43.59 | 42.72 | 42.81 | 42.13 | 43.59 |
| dbpedia | 128 | saq2ce | mrr10 | 73.68 | 76.21 | 75.92 | 75.27 | 73.68 | 76.21 |
| dbpedia | 128 | saq2ce | qrels_candidate_recall | 34.43 | 35.63 | 34.86 | 34.97 | 34.43 | 35.63 |
| dbpedia | 128 | saq2ce | ann_recall_at10 | 84.22 | 84.50 | 84.25 | 84.33 | 84.22 | 84.50 |
| dbpedia | 128 | saq2ce | ann_top10_agreement | 75.38 | 75.60 | 75.35 | 75.44 | 75.35 | 75.60 |
| dbpedia | 128 | saq2ce_unbounded | ndcg10 | 42.26 | 43.61 | 42.93 | 42.93 | 42.26 | 43.61 |
| dbpedia | 128 | saq2ce_unbounded | mrr10 | 74.07 | 76.25 | 76.12 | 75.48 | 74.07 | 76.25 |
| dbpedia | 128 | saq2ce_unbounded | qrels_candidate_recall | 34.35 | 35.68 | 35.00 | 35.01 | 34.35 | 35.68 |
| dbpedia | 128 | saq2ce_unbounded | ann_recall_at10 | 84.08 | 84.45 | 84.53 | 84.35 | 84.08 | 84.53 |
| dbpedia | 128 | saq2ce_unbounded | ann_top10_agreement | 75.33 | 75.40 | 75.40 | 75.38 | 75.33 | 75.40 |
| dbpedia | 128 | fp32ce_unbounded | ndcg10 | 42.22 | 43.57 | 42.96 | 42.92 | 42.22 | 43.57 |
| dbpedia | 128 | fp32ce_unbounded | mrr10 | 74.92 | 77.04 | 76.21 | 76.05 | 74.92 | 77.04 |
| dbpedia | 128 | fp32ce_unbounded | qrels_candidate_recall | 34.78 | 36.00 | 35.61 | 35.46 | 34.78 | 36.00 |
| dbpedia | 128 | fp32ce_unbounded | ann_recall_at10 | 84.25 | 84.60 | 84.65 | 84.50 | 84.25 | 84.65 |
| dbpedia | 128 | fp32ce_unbounded | ann_top10_agreement | 84.25 | 84.60 | 84.65 | 84.50 | 84.25 | 84.65 |
| dbpedia | 128 | exhaustive | ndcg10 | 44.55 | 44.55 | 44.55 | 44.55 | 44.55 | 44.55 |
| dbpedia | 128 | exhaustive | mrr10 | 76.18 | 76.18 | 76.18 | 76.18 | 76.18 | 76.18 |
| dbpedia | 128 | exhaustive | qrels_candidate_recall | 27.35 | 27.35 | 27.35 | 27.35 | 27.35 | 27.35 |
| dbpedia | 128 | exhaustive | ann_recall_at10 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 |
| dbpedia | 128 | exhaustive | ann_top10_agreement | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 |

| corpus | contrast | metric | delta (3-seed mean) | 95% CI | per-seed delta |
|---|---|---|---|---|---|
| nq | saq2ce_minus_fp32ce | ndcg10 | -0.04 | [-0.54, +0.48] | -0.11, -0.19, +0.17 |
| nq | saq2ce_minus_fp32ce | mrr10 | -0.04 | [-0.53, +0.46] | -0.11, -0.21, +0.20 |
| nq | saq1ce_minus_fp32ce | ndcg10 | -0.74 | [-1.57, -0.02] | -0.46, -0.73, -1.03 |
| nq | saq1ce_minus_fp32ce | mrr10 | -0.49 | [-1.26, +0.16] | -0.08, -0.54, -0.85 |
| nq | saq2ce_minus_saq1ce | ndcg10 | +0.70 | [+0.07, +1.40] | +0.35, +0.54, +1.20 |
| nq | saq2ce_minus_saq1ce | mrr10 | +0.45 | [-0.14, +1.11] | -0.03, +0.33, +1.05 |
| nq | saq2ce_minus_estionly | ndcg10 | +7.27 | [+4.55, +10.05] | +7.31, +7.73, +6.77 |
| nq | saq2ce_minus_estionly | mrr10 | +8.27 | [+4.94, +11.61] | +8.38, +8.71, +7.73 |
| nq | saq2ce_minus_exhaustive | ndcg10 | +3.43 | [+0.27, +6.63] | +3.84, +3.53, +2.90 |
| nq | saq2ce_minus_exhaustive | mrr10 | +4.99 | [+1.26, +8.70] | +5.31, +5.20, +4.45 |
| nq | saq2ce_minus_saq2ce_unbounded | ndcg10 | -0.11 | [-0.50, +0.26] | +0.26, -0.07, -0.53 |
| nq | saq2ce_minus_saq2ce_unbounded | mrr10 | -0.08 | [-0.47, +0.28] | +0.26, +0.04, -0.53 |
| nq | fp32ce_minus_fp32ce_unbounded | ndcg10 | -0.19 | [-0.54, +0.11] | +0.03, -0.08, -0.53 |
| nq | fp32ce_minus_fp32ce_unbounded | mrr10 | -0.16 | [-0.50, +0.16] | +0.02, +0.02, -0.53 |
| hotpotqa | saq2ce_minus_fp32ce | ndcg10 | -0.25 | [-0.78, +0.23] | -0.30, -0.49, +0.03 |
| hotpotqa | saq2ce_minus_fp32ce | mrr10 | -0.08 | [-0.56, +0.33] | -0.23, -0.26, +0.25 |
| hotpotqa | saq1ce_minus_fp32ce | ndcg10 | -0.83 | [-1.63, -0.06] | -0.84, -0.75, -0.90 |
| hotpotqa | saq1ce_minus_fp32ce | mrr10 | -0.15 | [-0.85, +0.52] | -0.22, +0.22, -0.45 |
| hotpotqa | saq2ce_minus_saq1ce | ndcg10 | +0.58 | [-0.02, +1.20] | +0.54, +0.26, +0.93 |
| hotpotqa | saq2ce_minus_saq1ce | mrr10 | +0.07 | [-0.33, +0.50] | -0.01, -0.49, +0.71 |
| hotpotqa | saq2ce_minus_estionly | ndcg10 | +6.26 | [+4.83, +7.74] | +6.39, +5.97, +6.42 |
| hotpotqa | saq2ce_minus_estionly | mrr10 | +6.17 | [+4.02, +8.41] | +6.57, +5.71, +6.22 |
| hotpotqa | saq2ce_minus_exhaustive | ndcg10 | +1.31 | [-0.65, +3.24] | +1.25, +0.40, +2.29 |
| hotpotqa | saq2ce_minus_exhaustive | mrr10 | +2.44 | [-0.06, +4.95] | +2.39, +1.17, +3.77 |
| hotpotqa | saq2ce_minus_saq2ce_unbounded | ndcg10 | +0.03 | [-0.19, +0.26] | +0.43, -0.27, -0.06 |
| hotpotqa | saq2ce_minus_saq2ce_unbounded | mrr10 | +0.21 | [+0.01, +0.48] | +0.35, +0.04, +0.25 |
| hotpotqa | fp32ce_minus_fp32ce_unbounded | ndcg10 | +0.07 | [-0.13, +0.27] | +0.34, -0.09, -0.06 |
| hotpotqa | fp32ce_minus_fp32ce_unbounded | mrr10 | +0.20 | [+0.01, +0.47] | +0.33, +0.02, +0.25 |
| msmarco | saq2ce_minus_fp32ce | ndcg10 | +0.02 | [-0.28, +0.30] | +0.03, -0.06, +0.10 |
| msmarco | saq2ce_minus_fp32ce | mrr10 | +0.00 | [-0.24, +0.21] | +0.01, -0.13, +0.12 |
| msmarco | saq1ce_minus_fp32ce | ndcg10 | -1.36 | [-2.46, -0.41] | -1.21, -1.24, -1.63 |
| msmarco | saq1ce_minus_fp32ce | mrr10 | -1.09 | [-2.06, -0.27] | -0.89, -0.98, -1.39 |
| msmarco | saq2ce_minus_saq1ce | ndcg10 | +1.38 | [+0.46, +2.46] | +1.24, +1.19, +1.73 |
| msmarco | saq2ce_minus_saq1ce | mrr10 | +1.09 | [+0.28, +2.05] | +0.91, +0.85, +1.51 |
| msmarco | saq2ce_minus_estionly | ndcg10 | -0.09 | [-2.60, +2.48] | -0.24, -0.08, +0.05 |
| msmarco | saq2ce_minus_estionly | mrr10 | -0.15 | [-3.02, +2.80] | -0.46, -0.05, +0.04 |
| msmarco | saq2ce_minus_exhaustive | ndcg10 | -2.72 | [-5.57, +0.21] | -2.25, -3.03, -2.87 |
| msmarco | saq2ce_minus_exhaustive | mrr10 | -2.01 | [-5.28, +1.25] | -1.60, -2.39, -2.04 |
| msmarco | saq2ce_minus_saq2ce_unbounded | ndcg10 | -0.01 | [-0.28, +0.23] | +0.00, +0.17, -0.20 |
| msmarco | saq2ce_minus_saq2ce_unbounded | mrr10 | +0.01 | [-0.22, +0.19] | -0.00, +0.24, -0.22 |
| msmarco | fp32ce_minus_fp32ce_unbounded | ndcg10 | +0.01 | [-0.27, +0.28] | +0.03, +0.14, -0.14 |
| msmarco | fp32ce_minus_fp32ce_unbounded | mrr10 | -0.00 | [-0.24, +0.19] | -0.03, +0.20, -0.18 |
| fever | saq2ce_minus_fp32ce | ndcg10 | -0.07 | [-0.30, +0.14] | -0.09, -0.10, -0.03 |
| fever | saq2ce_minus_fp32ce | mrr10 | +0.12 | [-0.03, +0.39] | +0.12, +0.10, +0.14 |
| fever | saq1ce_minus_fp32ce | ndcg10 | -0.08 | [-0.35, +0.16] | -0.17, +0.05, -0.12 |
| fever | saq1ce_minus_fp32ce | mrr10 | +0.10 | [-0.17, +0.37] | +0.03, +0.17, +0.10 |
| fever | saq2ce_minus_saq1ce | ndcg10 | +0.01 | [-0.22, +0.25] | +0.08, -0.15, +0.09 |
| fever | saq2ce_minus_saq1ce | mrr10 | +0.02 | [-0.17, +0.26] | +0.09, -0.06, +0.03 |
| fever | saq2ce_minus_estionly | ndcg10 | +1.79 | [+0.47, +3.11] | +2.21, +1.38, +1.78 |
| fever | saq2ce_minus_estionly | mrr10 | +1.81 | [+0.18, +3.46] | +2.21, +1.30, +1.93 |
| fever | saq2ce_minus_exhaustive | ndcg10 | -1.60 | [-3.71, +0.47] | -1.98, -1.52, -1.30 |
| fever | saq2ce_minus_exhaustive | mrr10 | -1.39 | [-3.79, +0.94] | -1.81, -1.40, -0.97 |
| fever | saq2ce_minus_saq2ce_unbounded | ndcg10 | -0.25 | [-0.66, +0.08] | -0.25, -0.25, -0.25 |
| fever | saq2ce_minus_saq2ce_unbounded | mrr10 | -0.25 | [-0.66, +0.08] | -0.25, -0.25, -0.25 |
| fever | fp32ce_minus_fp32ce_unbounded | ndcg10 | -0.25 | [-0.66, +0.08] | -0.25, -0.25, -0.25 |
| fever | fp32ce_minus_fp32ce_unbounded | mrr10 | -0.25 | [-0.66, +0.08] | -0.25, -0.25, -0.25 |
| climate-fever | saq2ce_minus_fp32ce | ndcg10 | -0.34 | [-0.77, +0.09] | -0.46, -0.50, -0.06 |
| climate-fever | saq2ce_minus_fp32ce | mrr10 | -0.38 | [-1.06, +0.27] | -0.62, -0.51, -0.02 |
| climate-fever | saq1ce_minus_fp32ce | ndcg10 | -0.27 | [-0.82, +0.27] | -0.60, -0.77, +0.56 |
| climate-fever | saq1ce_minus_fp32ce | mrr10 | +0.13 | [-0.59, +0.86] | -0.19, -0.12, +0.70 |
| climate-fever | saq2ce_minus_saq1ce | ndcg10 | -0.07 | [-0.52, +0.38] | +0.14, +0.27, -0.61 |
| climate-fever | saq2ce_minus_saq1ce | mrr10 | -0.51 | [-1.16, +0.12] | -0.43, -0.39, -0.72 |
| climate-fever | saq2ce_minus_estionly | ndcg10 | +3.55 | [+1.75, +5.32] | +4.05, +3.63, +2.98 |
| climate-fever | saq2ce_minus_estionly | mrr10 | +3.90 | [+0.64, +7.18] | +5.27, +4.15, +2.28 |
| climate-fever | saq2ce_minus_exhaustive | ndcg10 | +3.42 | [+1.54, +5.35] | +3.56, +2.91, +3.80 |
| climate-fever | saq2ce_minus_exhaustive | mrr10 | +4.23 | [+0.91, +7.59] | +4.62, +3.88, +4.19 |
| climate-fever | saq2ce_minus_saq2ce_unbounded | ndcg10 | -0.05 | [-0.17, +0.05] | -0.18, +0.03, +0.00 |
| climate-fever | saq2ce_minus_saq2ce_unbounded | mrr10 | -0.09 | [-0.31, +0.09] | -0.26, +0.04, -0.04 |
| climate-fever | fp32ce_minus_fp32ce_unbounded | ndcg10 | -0.04 | [-0.12, +0.02] | -0.14, +0.04, -0.01 |
| climate-fever | fp32ce_minus_fp32ce_unbounded | mrr10 | -0.05 | [-0.15, +0.01] | -0.13, +0.02, -0.04 |
| dbpedia | saq2ce_minus_fp32ce | ndcg10 | +0.02 | [-0.44, +0.52] | +0.10, -0.00, -0.03 |
| dbpedia | saq2ce_minus_fp32ce | mrr10 | -0.62 | [-1.68, +0.30] | -0.84, -0.83, -0.20 |
| dbpedia | saq1ce_minus_fp32ce | ndcg10 | +0.01 | [-0.47, +0.47] | -0.06, -0.03, +0.13 |
| dbpedia | saq1ce_minus_fp32ce | mrr10 | -0.23 | [-1.41, +0.80] | +0.22, -1.16, +0.25 |
| dbpedia | saq2ce_minus_saq1ce | ndcg10 | +0.01 | [-0.38, +0.46] | +0.16, +0.03, -0.15 |
| dbpedia | saq2ce_minus_saq1ce | mrr10 | -0.39 | [-1.10, +0.32] | -1.06, +0.33, -0.45 |
| dbpedia | saq2ce_minus_estionly | ndcg10 | +2.16 | [+1.06, +3.28] | +2.17, +2.45, +1.87 |
| dbpedia | saq2ce_minus_estionly | mrr10 | +2.17 | [-0.36, +4.66] | +1.65, +2.71, +2.15 |
| dbpedia | saq2ce_minus_exhaustive | ndcg10 | -1.74 | [-3.61, +0.06] | -2.42, -0.96, -1.84 |
| dbpedia | saq2ce_minus_exhaustive | mrr10 | -0.91 | [-3.93, +2.12] | -2.50, +0.03, -0.26 |
| dbpedia | saq2ce_minus_saq2ce_unbounded | ndcg10 | -0.12 | [-0.41, +0.15] | -0.13, -0.01, -0.21 |
| dbpedia | saq2ce_minus_saq2ce_unbounded | mrr10 | -0.21 | [-0.53, +0.06] | -0.39, -0.04, -0.20 |
| dbpedia | fp32ce_minus_fp32ce_unbounded | ndcg10 | -0.13 | [-0.40, +0.12] | -0.19, +0.03, -0.22 |
| dbpedia | fp32ce_minus_fp32ce_unbounded | mrr10 | -0.16 | [-0.45, +0.08] | -0.40, -0.00, -0.09 |

| corpus | spill % s=1 | s=2 | s=3 | fallback | raw max/mean |
|---|---|---|---|---|---|
| nq | 5.0824 | 5.3361 | 4.7052 | [0, 0, 0] | 4.04, 4.16, 3.91 |
| hotpotqa | 9.2550 | 8.5245 | 8.3966 | [0, 0, 0] | 7.73, 6.11, 4.95 |
| msmarco | 5.3684 | 5.6775 | 4.9426 | [0, 0, 0] | 4.67, 3.48, 3.87 |
| fever | 8.0124 | 7.7876 | 7.8673 | [0, 0, 0] | 5.16, 5.20, 4.83 |
| climate-fever | 8.1690 | 7.9885 | 8.1686 | [0, 0, 0] | 6.71, 6.89, 7.98 |
| dbpedia | 8.7927 | 8.3387 | 8.2058 | [0, 0, 0] | 5.81, 4.87, 6.17 |

| baseline | metric | baseline | COURIER 3-seed | delta | 95% CI | per-seed delta |
|---|---|---|---|---|---|---|
| Pacmann 192 own | ndcg10 | 43.75 | 61.24 | +17.49 | [+13.92, +21.11] | +17.90, +17.59, +16.96 |
| Pacmann 192 own | mrr10 | 39.85 | 57.60 | +17.75 | [+13.72, +21.85] | +18.07, +17.96, +17.21 |
| Pacmann 192 +CE | ndcg10 | 54.19 | 61.24 | +7.05 | [+4.55, +9.65] | +7.47, +7.15, +6.52 |
| Pacmann 192 +CE | mrr10 | 51.19 | 57.60 | +6.40 | [+3.93, +8.99] | +6.73, +6.61, +5.87 |
| Pacmann 768 own | ndcg10 | 50.41 | 61.24 | +10.83 | [+7.49, +14.24] | +11.25, +10.94, +10.31 |
| Pacmann 768 own | mrr10 | 46.04 | 57.60 | +11.56 | [+7.79, +15.36] | +11.89, +11.77, +11.02 |
| Pacmann 768 +CE | ndcg10 | 55.75 | 61.24 | +5.49 | [+3.13, +7.93] | +5.91, +5.60, +4.97 |
| Pacmann 768 +CE | mrr10 | 52.26 | 57.60 | +5.34 | [+2.99, +7.75] | +5.67, +5.55, +4.80 |
| Tiptoe own | ndcg10 | 24.84 | 61.24 | +36.39 | [+31.94, +40.75] | +36.81, +36.50, +35.87 |
| Tiptoe own | mrr10 | 23.09 | 57.60 | +34.50 | [+29.70, +39.13] | +34.83, +34.71, +33.97 |
| Tiptoe +CE | ndcg10 | 30.75 | 61.24 | +30.48 | [+26.24, +34.79] | +30.90, +30.59, +29.96 |
| Tiptoe +CE | mrr10 | 29.62 | 57.60 | +27.98 | [+23.54, +32.37] | +28.30, +28.19, +27.44 |
