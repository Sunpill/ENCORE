p selected on dev (seed 1, FP32+CE rule): 64

| arm (test 400, 3-seed mean) | nDCG@10 | MRR@10 | Hit@10 | Crecall@32 | ANN top-10 |
|---|---|---|---|---|---|
| Exhaustive bi-encoder | 14.79 | 12.32 | 22.75 | - | - |
| Exhaustive top-32 + CE | 21.68 | 18.76 | 30.75 | 33.50 | - |
| COURIER SAQ2 p=64 est-only | 14.92 | 12.56 | 22.58 | 34.42 | 74.85 |
| COURIER SAQ2 p=64 + CE | 22.11 | 19.06 | 31.58 | 34.42 | - |
| IVF FP32 p=64 + CE | 21.96 | 18.84 | 31.67 | 34.50 | - |
| COURIER SAQ2 p=128 est-only | 14.82 | 12.39 | 22.67 | 34.17 | 76.58 |
| COURIER SAQ2 p=128 + CE | 21.89 | 18.85 | 31.33 | 34.17 | - |
| IVF FP32 p=128 + CE | 21.54 | 18.47 | 31.08 | 33.75 | - |
