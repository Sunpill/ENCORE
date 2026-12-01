# Full evaluation splits, three builds

Derived by `tools/derive_fullsplit_summary.py` from the per-query result files; not written by any measured pipeline.
Values are 100 x mean over queries; s1, s2, s3 are the three builds, mean is their mean.

Queries over the six corpora: 26438.

## nq

p = 128, R = 32. Queries: 3452; selection queries among them: 400; queries without selection: 3052.

| arm | metric | s1 | s2 | s3 | mean |
|---|---|---|---|---|---|
| fp32_ce | ndcg10 | 60.61 | 61.08 | 60.83 | 60.84 |
| fp32_ce | ndcg10_without_selection | 60.46 | 61.02 | 60.87 | 60.78 |
| fp32_ce | mrr10 | 56.33 | 56.86 | 56.61 | 56.60 |
| fp32_ce | mrr10_without_selection | 56.11 | 56.70 | 56.57 | 56.46 |
| saq2_ce | ndcg10 | 60.49 | 60.94 | 60.79 | 60.74 |
| saq2_ce | ndcg10_without_selection | 60.34 | 60.88 | 60.80 | 60.68 |
| saq2_ce | mrr10 | 56.30 | 56.74 | 56.58 | 56.54 |
| saq2_ce | mrr10_without_selection | 56.09 | 56.60 | 56.52 | 56.40 |
| estimator_only | ndcg10 | 56.10 | 56.47 | 56.66 | 56.41 |
| estimator_only | ndcg10_without_selection | 56.33 | 56.84 | 57.01 | 56.73 |
| estimator_only | mrr10 | 51.69 | 51.91 | 52.24 | 51.95 |
| estimator_only | mrr10_without_selection | 51.97 | 52.28 | 52.63 | 52.29 |
| exhaustive_fp32 | ndcg10 | 59.23 | 59.23 | 59.22 | 59.23 |
| exhaustive_fp32 | ndcg10_without_selection | 59.42 | 59.42 | 59.41 | 59.42 |
| exhaustive_fp32 | mrr10 | 54.23 | 54.23 | 54.22 | 54.23 |
| exhaustive_fp32 | mrr10_without_selection | 54.45 | 54.45 | 54.43 | 54.44 |

## hotpotqa

p = 128, R = 32. Queries: 7405; selection queries among them: 400; queries without selection: 7005.

| arm | metric | s1 | s2 | s3 | mean |
|---|---|---|---|---|---|
| fp32_ce | ndcg10 | 75.50 | 75.42 | 75.34 | 75.42 |
| fp32_ce | ndcg10_without_selection | 75.44 | 75.39 | 75.23 | 75.35 |
| fp32_ce | mrr10 | 89.98 | 89.80 | 89.88 | 89.88 |
| fp32_ce | mrr10_without_selection | 89.89 | 89.76 | 89.73 | 89.79 |
| saq2_ce | ndcg10 | 75.20 | 75.03 | 74.99 | 75.07 |
| saq2_ce | ndcg10_without_selection | 75.14 | 75.01 | 74.86 | 75.00 |
| saq2_ce | mrr10 | 89.83 | 89.61 | 89.70 | 89.71 |
| saq2_ce | mrr10_without_selection | 89.74 | 89.58 | 89.52 | 89.61 |
| estimator_only | ndcg10 | 68.97 | 68.91 | 68.80 | 68.90 |
| estimator_only | ndcg10_without_selection | 68.92 | 68.88 | 68.69 | 68.83 |
| estimator_only | mrr10 | 84.63 | 84.50 | 84.65 | 84.59 |
| estimator_only | mrr10_without_selection | 84.62 | 84.50 | 84.54 | 84.55 |
| exhaustive_fp32 | ndcg10 | 74.50 | 74.50 | 74.50 | 74.50 |
| exhaustive_fp32 | ndcg10_without_selection | 74.48 | 74.48 | 74.48 | 74.48 |
| exhaustive_fp32 | mrr10 | 89.69 | 89.69 | 89.69 | 89.69 |
| exhaustive_fp32 | mrr10_without_selection | 89.73 | 89.73 | 89.73 | 89.73 |

## msmarco

p = 64, R = 32. Queries: 6980; selection queries among them: 400; queries without selection: 6580.

| arm | metric | s1 | s2 | s3 | mean |
|---|---|---|---|---|---|
| fp32_ce | ndcg10 | 41.94 | 42.40 | 42.33 | 42.23 |
| fp32_ce | ndcg10_without_selection | 41.94 | 42.47 | 42.40 | 42.27 |
| fp32_ce | mrr10 | 35.99 | 36.39 | 36.35 | 36.24 |
| fp32_ce | mrr10_without_selection | 36.00 | 36.46 | 36.41 | 36.29 |
| saq2_ce | ndcg10 | 41.92 | 42.32 | 42.25 | 42.17 |
| saq2_ce | ndcg10_without_selection | 41.92 | 42.39 | 42.31 | 42.21 |
| saq2_ce | mrr10 | 35.99 | 36.32 | 36.29 | 36.20 |
| saq2_ce | mrr10_without_selection | 36.00 | 36.39 | 36.34 | 36.24 |
| estimator_only | ndcg10 | 40.36 | 40.64 | 40.60 | 40.54 |
| estimator_only | ndcg10_without_selection | 40.25 | 40.61 | 40.56 | 40.47 |
| estimator_only | mrr10 | 34.28 | 34.53 | 34.54 | 34.45 |
| estimator_only | mrr10_without_selection | 34.16 | 34.49 | 34.49 | 34.38 |
| exhaustive_fp32 | ndcg10 | 43.60 | 43.60 | 43.60 | 43.60 |
| exhaustive_fp32 | ndcg10_without_selection | 43.56 | 43.56 | 43.56 | 43.56 |
| exhaustive_fp32 | mrr10 | 36.83 | 36.83 | 36.83 | 36.83 |
| exhaustive_fp32 | mrr10_without_selection | 36.79 | 36.79 | 36.79 | 36.79 |

## fever

p = 128, R = 32. Queries: 6666; selection queries among them: 400; queries without selection: 6266.

| arm | metric | s1 | s2 | s3 | mean |
|---|---|---|---|---|---|
| fp32_ce | ndcg10 | 88.88 | 88.70 | 88.56 | 88.71 |
| fp32_ce | ndcg10_without_selection | 88.87 | 88.64 | 88.49 | 88.67 |
| fp32_ce | mrr10 | 90.66 | 90.47 | 90.35 | 90.49 |
| fp32_ce | mrr10_without_selection | 90.68 | 90.45 | 90.29 | 90.47 |
| saq2_ce | ndcg10 | 88.92 | 88.74 | 88.56 | 88.74 |
| saq2_ce | ndcg10_without_selection | 88.92 | 88.70 | 88.49 | 88.70 |
| saq2_ce | mrr10 | 90.75 | 90.54 | 90.39 | 90.56 |
| saq2_ce | mrr10_without_selection | 90.77 | 90.52 | 90.33 | 90.54 |
| estimator_only | ndcg10 | 86.71 | 86.59 | 86.45 | 86.58 |
| estimator_only | ndcg10_without_selection | 86.70 | 86.49 | 86.36 | 86.52 |
| estimator_only | mrr10 | 88.38 | 88.37 | 88.17 | 88.31 |
| estimator_only | mrr10_without_selection | 88.38 | 88.29 | 88.09 | 88.25 |
| exhaustive_fp32 | ndcg10 | 90.68 | 90.68 | 90.68 | 90.68 |
| exhaustive_fp32 | ndcg10_without_selection | 90.66 | 90.66 | 90.66 | 90.66 |
| exhaustive_fp32 | mrr10 | 92.31 | 92.31 | 92.31 | 92.31 |
| exhaustive_fp32 | mrr10_without_selection | 92.31 | 92.31 | 92.31 | 92.31 |

## climate-fever

p = 64, R = 32. Queries: 1535; selection queries among them: 400; queries without selection: 1135.

| arm | metric | s1 | s2 | s3 | mean |
|---|---|---|---|---|---|
| fp32_ce | ndcg10 | 42.45 | 42.31 | 42.49 | 42.42 |
| fp32_ce | ndcg10_without_selection | 43.03 | 43.07 | 43.15 | 43.08 |
| fp32_ce | mrr10 | 55.67 | 55.81 | 55.55 | 55.67 |
| fp32_ce | mrr10_without_selection | 56.28 | 56.75 | 56.47 | 56.50 |
| saq2_ce | ndcg10 | 42.29 | 42.42 | 42.68 | 42.46 |
| saq2_ce | ndcg10_without_selection | 42.98 | 43.39 | 43.42 | 43.26 |
| saq2_ce | mrr10 | 55.49 | 55.80 | 55.88 | 55.72 |
| saq2_ce | mrr10_without_selection | 56.25 | 56.93 | 56.92 | 56.70 |
| estimator_only | ndcg10 | 36.95 | 37.20 | 37.73 | 37.30 |
| estimator_only | ndcg10_without_selection | 37.18 | 37.61 | 37.78 | 37.53 |
| estimator_only | mrr10 | 48.38 | 49.25 | 49.82 | 49.15 |
| estimator_only | mrr10_without_selection | 48.49 | 49.53 | 49.53 | 49.18 |
| exhaustive_fp32 | ndcg10 | 37.50 | 37.50 | 37.50 | 37.50 |
| exhaustive_fp32 | ndcg10_without_selection | 37.76 | 37.76 | 37.76 | 37.76 |
| exhaustive_fp32 | mrr10 | 49.13 | 49.13 | 49.13 | 49.13 |
| exhaustive_fp32 | mrr10_without_selection | 49.27 | 49.27 | 49.27 | 49.27 |

## dbpedia

p = 128, R = 32. Queries: 400; selection queries among them: 400; queries without selection: 0.

| arm | metric | s1 | s2 | s3 | mean |
|---|---|---|---|---|---|
| fp32_ce | ndcg10 | 42.03 | 43.60 | 42.75 | 42.79 |
| fp32_ce | mrr10 | 74.51 | 77.04 | 76.12 | 75.89 |
| saq2_ce | ndcg10 | 42.13 | 43.59 | 42.72 | 42.81 |
| saq2_ce | mrr10 | 73.68 | 76.21 | 75.92 | 75.27 |
| estimator_only | ndcg10 | 39.96 | 41.14 | 40.85 | 40.65 |
| estimator_only | mrr10 | 72.03 | 73.50 | 73.77 | 73.10 |
| exhaustive_fp32 | ndcg10 | 44.55 | 44.55 | 44.55 | 44.55 |
| exhaustive_fp32 | mrr10 | 76.18 | 76.18 | 76.18 | 76.18 |

