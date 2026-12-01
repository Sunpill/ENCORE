
### nq

| system | nDCG@10 +150M | online | Pre. | epoch | MiB/search | client state GiB |
|---|---|---|---|---|---|---|
| COURIER SAQ2 | 65.73 | 196.31 | 22.50 | 0.00 | 218.81 | 0.04 |
| Download 2-bit index | 69.16 | 15.56 | 4.50 | 0.00 | 20.06 | 0.61 |
| PACMANN 768 + CE | 60.32 | 128.53 | 4.50 | 199.43 | 332.46 | 1.85 |
| PACMANN PCA-192 + CE | 58.07 | 61.03 | 4.50 | 55.84 | 121.37 | 0.52 |
| Tiptoe + CE | 33.56 | 16.18 | 44.66 | 0.00 | 60.85 | 0.00 |
| PILLAR-Bin 1-round t=250 DenseOn (beta3 | all terms) | 21.43 / 45.00 | 25.84 | 4.50 | 326.96 | 357.30 | 245.45 |
| PILLAR-Bin 2-round t=250 DenseOn (beta3 | all terms) | 21.43 / 45.00 | 17.87 | 4.50 | 21.53 | 43.90 | 9.96 |
| PILLAR-Bin 1-round t=2500 DenseOn (beta3 | all terms) | 40.26 / 63.98 | 118.24 | 4.50 | 3269.62 | 3392.36 | 2454.52 |
| PILLAR-Bin 2-round t=2500 DenseOn (beta3 | all terms) | 40.26 / 63.98 | 33.74 | 4.50 | 105.27 | 143.52 | 20.52 |
| PILLAR-Tree C1 DenseOn (q* | all terms) | 6.36 / 46.97 | 22.31 | 4.50 | 41.31 | 68.12 | 15.22 |
| PILLAR-Tree C2 DenseOn (q* | all terms) | 32.06 / 49.90 | 22.95 | 4.50 | 42.97 | 70.43 | 15.22 |
| PILLAR-Tree C3 DenseOn (q* | all terms) | 60.88 / 60.93 | 41.56 | 4.50 | 103.34 | 149.40 | 13.42 |
| PILLAR-Tree C4 DenseOn (q* | all terms) | 61.57 / 62.02 | 33.61 | 4.50 | 73.70 | 111.80 | 9.86 |
| PILLAR-Tree C5 DenseOn (q* | all terms) | 61.95 / 62.19 | 60.71 | 4.50 | 105.00 | 170.20 | 15.03 |
| PILLAR-Bin 1-round t=250 MiniLM (beta3 | all terms) | 20.66 / 43.21 | 18.15 | 4.50 | 82.06 | 104.71 | 61.61 |
| PILLAR-Bin 2-round t=250 MiniLM (beta3 | all terms) | 20.66 / 43.21 | 16.22 | 4.50 | 5.82 | 26.54 | 2.82 |
| PILLAR-Bin 1-round t=2500 MiniLM (beta3 | all terms) | 37.40 / 57.71 | 41.34 | 4.50 | 820.59 | 866.43 | 616.03 |
| PILLAR-Bin 2-round t=2500 MiniLM (beta3 | all terms) | 37.40 / 57.71 | 20.56 | 4.50 | 30.69 | 55.75 | 8.16 |
| PILLAR-Tree C1 MiniLM (q* | all terms) | 6.11 / 42.97 | 17.74 | 4.50 | 12.06 | 34.31 | 4.80 |
| PILLAR-Tree C2 MiniLM (q* | all terms) | 30.29 / 45.48 | 18.32 | 4.50 | 13.79 | 36.61 | 4.80 |
| PILLAR-Tree C3 MiniLM (q* | all terms) | 57.13 / 57.20 | 38.56 | 4.50 | 67.28 | 110.34 | 4.55 |
| PILLAR-Tree C4 MiniLM (q* | all terms) | 56.94 / 57.22 | 30.17 | 4.50 | 50.36 | 85.03 | 3.53 |
| PILLAR-Tree C5 MiniLM (q* | all terms) | 55.95 / 56.01 | 52.21 | 4.50 | 47.44 | 104.14 | 4.53 |

### hotpotqa

| system | nDCG@10 +150M | online | Pre. | epoch | MiB/search | client state GiB |
|---|---|---|---|---|---|---|
| COURIER SAQ2 | 77.27 | 335.06 | 22.50 | 0.00 | 357.56 | 0.07 |
| Download 2-bit index | 81.82 | 21.56 | 4.50 | 0.00 | 26.06 | 1.19 |
| PACMANN 768 + CE | 55.00 | 134.06 | 4.50 | 263.91 | 402.47 | 2.77 |
| PACMANN PCA-192 + CE | 49.91 | 66.56 | 4.50 | 73.89 | 144.96 | 0.78 |
| Tiptoe + CE | 27.92 | 22.27 | 44.66 | 0.00 | 66.93 | 0.00 |
| PILLAR-Bin 1-round t=250 DenseOn (beta3 | all terms) | 18.87 / 57.59 | 31.84 | 4.50 | 326.96 | 363.30 | 245.45 |
| PILLAR-Bin 2-round t=250 DenseOn (beta3 | all terms) | 18.87 / 57.59 | 23.95 | 4.50 | 27.82 | 56.27 | 11.77 |
| PILLAR-Bin 1-round t=2500 DenseOn (beta3 | all terms) | 34.03 / 78.85 | 124.24 | 4.50 | 3269.62 | 3398.36 | 2454.52 |
| PILLAR-Bin 2-round t=2500 DenseOn (beta3 | all terms) | 34.03 / 78.85 | 40.02 | 4.50 | 133.60 | 178.12 | 26.71 |
| PILLAR-Tree C1 DenseOn (q* | all terms) | 16.10 / 60.16 | 28.38 | 4.50 | 53.16 | 86.03 | 23.47 |
| PILLAR-Tree C2 DenseOn (q* | all terms) | 30.16 / 61.49 | 29.03 | 4.50 | 55.19 | 88.72 | 23.47 |
| PILLAR-Tree C3 DenseOn (q* | all terms) | 69.27 / 77.01 | 50.68 | 4.50 | 126.99 | 182.17 | 18.08 |
| PILLAR-Tree C4 DenseOn (q* | all terms) | 68.28 / 76.67 | 41.16 | 4.50 | 99.46 | 145.12 | 14.42 |
| PILLAR-Tree C5 DenseOn (q* | all terms) | 69.22 / 75.15 | 72.34 | 4.50 | 131.20 | 208.04 | 23.00 |
| PILLAR-Bin 1-round t=250 MiniLM (beta3 | all terms) | 17.82 / 47.83 | 24.15 | 4.50 | 82.06 | 110.71 | 61.61 |
| PILLAR-Bin 2-round t=250 MiniLM (beta3 | all terms) | 17.82 / 47.83 | 22.30 | 4.50 | 7.39 | 34.19 | 3.27 |
| PILLAR-Bin 1-round t=2500 MiniLM (beta3 | all terms) | 29.64 / 58.04 | 47.34 | 4.50 | 820.59 | 872.43 | 616.03 |
| PILLAR-Bin 2-round t=2500 MiniLM (beta3 | all terms) | 29.64 / 58.04 | 26.83 | 4.50 | 37.77 | 69.11 | 9.72 |
| PILLAR-Tree C1 MiniLM (q* | all terms) | 16.65 / 47.61 | 24.02 | 4.50 | 15.63 | 44.15 | 7.21 |
| PILLAR-Tree C2 MiniLM (q* | all terms) | 26.81 / 47.21 | 24.82 | 4.50 | 17.84 | 47.16 | 7.21 |
| PILLAR-Tree C3 MiniLM (q* | all terms) | 53.28 / 57.68 | 50.88 | 4.50 | 83.32 | 138.71 | 6.16 |
| PILLAR-Tree C4 MiniLM (q* | all terms) | 53.67 / 58.71 | 42.52 | 4.50 | 71.71 | 118.73 | 5.02 |
| PILLAR-Tree C5 MiniLM (q* | all terms) | 52.22 / 55.86 | 71.33 | 4.50 | 58.64 | 134.47 | 6.76 |

### msmarco

| system | nDCG@10 +150M | online | Pre. | epoch | MiB/search | client state GiB |
|---|---|---|---|---|---|---|
| COURIER SAQ2 | 44.57 | 272.81 | 13.50 | 0.00 | 286.31 | 0.11 |
| Download 2-bit index | 48.00 | 21.56 | 4.50 | 0.00 | 26.06 | 2.01 |
| PACMANN 768 + CE | 41.88 | 147.19 | 4.50 | 329.46 | 481.15 | 3.60 |
| PACMANN PCA-192 + CE | 36.79 | 79.69 | 4.50 | 92.25 | 176.44 | 1.02 |
| Tiptoe + CE | 24.81 | 22.38 | 44.66 | 0.00 | 67.04 | 0.00 |
| PILLAR-Bin 1-round t=250 DenseOn (beta3 | all terms) | 17.95 / 24.62 | 31.84 | 4.50 | 326.96 | 363.30 | 245.45 |
| PILLAR-Bin 2-round t=250 DenseOn (beta3 | all terms) | 17.95 / 24.62 | 23.93 | 4.50 | 34.09 | 62.52 | 21.08 |
| PILLAR-Bin 1-round t=2500 DenseOn (beta3 | all terms) | 32.40 / 42.35 | 124.24 | 4.50 | 3269.62 | 3398.36 | 2454.52 |
| PILLAR-Bin 2-round t=2500 DenseOn (beta3 | all terms) | 32.40 / 42.35 | 39.93 | 4.50 | 161.41 | 205.84 | 39.13 |
| PILLAR-Tree C1 DenseOn (q* | all terms) | 12.32 / 37.75 | 28.71 | 4.50 | 64.49 | 97.70 | 31.93 |
| PILLAR-Tree C2 DenseOn (q* | all terms) | 33.98 / 40.08 | 29.73 | 4.50 | 66.70 | 100.93 | 31.93 |
| PILLAR-Tree C3 DenseOn (q* | all terms) | 44.88 / 44.87 | 52.43 | 4.50 | 151.99 | 208.93 | 25.97 |
| PILLAR-Tree C4 DenseOn (q* | all terms) | 44.79 / 44.83 | 50.29 | 4.50 | 115.64 | 170.44 | 16.41 |
| PILLAR-Tree C5 DenseOn (q* | all terms) | 45.32 / 45.33 | 76.87 | 4.50 | 161.09 | 242.46 | 31.75 |
| PILLAR-Bin 1-round t=250 MiniLM (beta3 | all terms) | 17.94 / 23.98 | 24.15 | 4.50 | 82.06 | 110.71 | 61.61 |
| PILLAR-Bin 2-round t=250 MiniLM (beta3 | all terms) | 17.94 / 23.98 | 22.28 | 4.50 | 8.96 | 35.74 | 5.63 |
| PILLAR-Bin 1-round t=2500 MiniLM (beta3 | all terms) | 31.65 / 41.69 | 47.34 | 4.50 | 820.59 | 872.43 | 616.03 |
| PILLAR-Bin 2-round t=2500 MiniLM (beta3 | all terms) | 31.65 / 41.69 | 26.74 | 4.50 | 44.73 | 75.97 | 12.86 |
| PILLAR-Tree C1 MiniLM (q* | all terms) | 12.35 / 35.94 | 24.30 | 4.50 | 18.43 | 47.23 | 9.33 |
| PILLAR-Tree C2 MiniLM (q* | all terms) | 30.29 / 37.74 | 25.40 | 4.50 | 20.73 | 50.64 | 9.33 |
| PILLAR-Tree C3 MiniLM (q* | all terms) | 44.13 / 44.15 | 49.92 | 4.50 | 94.08 | 148.49 | 8.07 |
| PILLAR-Tree C4 MiniLM (q* | all terms) | 43.90 / 43.93 | 50.19 | 4.50 | 78.00 | 132.70 | 5.55 |
| PILLAR-Tree C5 MiniLM (q* | all terms) | 44.30 / 44.29 | 71.53 | 4.50 | 70.20 | 146.23 | 9.14 |

### fever

| system | nDCG@10 +150M | online | Pre. | epoch | MiB/search | client state GiB |
|---|---|---|---|---|---|---|
| COURIER SAQ2 | 90.27 | 346.31 | 22.50 | 0.00 | 368.81 | 0.07 |
| Download 2-bit index | 93.97 | 21.56 | 4.50 | 0.00 | 26.06 | 1.23 |
| PACMANN 768 + CE | 75.84 | 135.00 | 4.50 | 267.77 | 407.27 | 2.87 |
| PACMANN PCA-192 + CE | 69.19 | 67.50 | 4.50 | 74.97 | 146.97 | 0.81 |
| Tiptoe + CE | 38.73 | 22.27 | 44.66 | 0.00 | 66.93 | 0.00 |
| PILLAR-Bin 1-round t=250 DenseOn (beta3 | all terms) | 61.96 / 68.99 | 31.84 | 4.50 | 326.96 | 363.30 | 245.45 |
| PILLAR-Bin 2-round t=250 DenseOn (beta3 | all terms) | 61.96 / 68.99 | 23.96 | 4.50 | 28.18 | 56.64 | 12.29 |
| PILLAR-Bin 1-round t=2500 DenseOn (beta3 | all terms) | 83.07 / 89.72 | 124.24 | 4.50 | 3269.62 | 3398.36 | 2454.52 |
| PILLAR-Bin 2-round t=2500 DenseOn (beta3 | all terms) | 83.07 / 89.72 | 40.11 | 4.50 | 134.85 | 179.46 | 28.78 |
| PILLAR-Tree C1 DenseOn (q* | all terms) | 59.17 / 68.77 | 28.73 | 4.50 | 54.37 | 87.60 | 25.93 |
| PILLAR-Tree C2 DenseOn (q* | all terms) | 67.77 / 70.46 | 29.75 | 4.50 | 56.76 | 91.01 | 25.93 |
| PILLAR-Tree C3 DenseOn (q* | all terms) | 87.21 / 87.94 | 52.31 | 4.50 | 139.60 | 196.41 | 19.51 |
| PILLAR-Tree C4 DenseOn (q* | all terms) | 86.36 / 87.01 | 50.14 | 4.50 | 110.05 | 164.69 | 15.50 |
| PILLAR-Tree C5 DenseOn (q* | all terms) | 84.95 / 85.43 | 75.31 | 4.50 | 139.60 | 219.41 | 25.49 |
| PILLAR-Bin 1-round t=250 MiniLM (beta3 | all terms) | 60.94 / 67.41 | 24.15 | 4.50 | 82.06 | 110.71 | 61.61 |
| PILLAR-Bin 2-round t=250 MiniLM (beta3 | all terms) | 60.94 / 67.41 | 22.31 | 4.50 | 7.48 | 34.30 | 3.40 |
| PILLAR-Bin 1-round t=2500 MiniLM (beta3 | all terms) | 78.17 / 82.14 | 47.34 | 4.50 | 820.59 | 872.43 | 616.03 |
| PILLAR-Bin 2-round t=2500 MiniLM (beta3 | all terms) | 78.17 / 82.14 | 26.93 | 4.50 | 38.09 | 69.51 | 10.24 |
| PILLAR-Tree C1 MiniLM (q* | all terms) | 65.68 / 68.55 | 24.45 | 4.50 | 16.31 | 45.26 | 8.12 |
| PILLAR-Tree C2 MiniLM (q* | all terms) | 69.40 / 69.21 | 25.67 | 4.50 | 18.90 | 49.07 | 8.12 |
| PILLAR-Tree C3 MiniLM (q* | all terms) | 82.45 / 82.74 | 45.89 | 4.50 | 96.09 | 146.47 | 7.10 |
| PILLAR-Tree C4 MiniLM (q* | all terms) | 81.61 / 82.19 | 53.17 | 4.50 | 82.69 | 140.35 | 5.61 |
| PILLAR-Tree C5 MiniLM (q* | all terms) | 81.30 / 81.75 | 75.15 | 4.50 | 66.25 | 145.90 | 7.69 |

### climate-fever

| system | nDCG@10 +150M | online | Pre. | epoch | MiB/search | client state GiB |
|---|---|---|---|---|---|---|
| COURIER SAQ2 | 43.79 | 183.94 | 13.50 | 0.00 | 197.44 | 0.07 |
| Download 2-bit index | 44.63 | 21.56 | 4.50 | 0.00 | 26.06 | 1.23 |
| PACMANN 768 + CE | 42.27 | 135.00 | 4.50 | 267.77 | 407.27 | 2.87 |
| PACMANN PCA-192 + CE | 38.42 | 67.50 | 4.50 | 74.97 | 146.97 | 0.81 |
| Tiptoe + CE | 21.03 | 22.27 | 44.66 | 0.00 | 66.93 | 0.00 |
| PILLAR-Bin 1-round t=250 DenseOn (beta3 | all terms) | 16.57 / 38.52 | 31.84 | 4.50 | 326.96 | 363.30 | 245.45 |
| PILLAR-Bin 2-round t=250 DenseOn (beta3 | all terms) | 16.57 / 38.52 | 23.96 | 4.50 | 28.18 | 56.64 | 12.29 |
| PILLAR-Bin 1-round t=2500 DenseOn (beta3 | all terms) | 23.51 / 44.54 | 124.24 | 4.50 | 3269.62 | 3398.36 | 2454.52 |
| PILLAR-Bin 2-round t=2500 DenseOn (beta3 | all terms) | 23.51 / 44.54 | 40.11 | 4.50 | 134.85 | 179.46 | 28.78 |
| PILLAR-Tree C1 DenseOn (q* | all terms) | 12.97 / 29.02 | 28.73 | 4.50 | 54.37 | 87.61 | 25.86 |
| PILLAR-Tree C2 DenseOn (q* | all terms) | 20.55 / 31.27 | 29.75 | 4.50 | 56.76 | 91.01 | 25.86 |
| PILLAR-Tree C3 DenseOn (q* | all terms) | 34.84 / 40.02 | 52.31 | 4.50 | 139.61 | 196.43 | 19.51 |
| PILLAR-Tree C4 DenseOn (q* | all terms) | 34.77 / 39.67 | 50.14 | 4.50 | 110.06 | 164.71 | 15.43 |
| PILLAR-Tree C5 DenseOn (q* | all terms) | 35.89 / 40.16 | 75.31 | 4.50 | 139.61 | 219.42 | 25.49 |
| PILLAR-Bin 1-round t=250 MiniLM (beta3 | all terms) | 15.63 / 30.85 | 24.15 | 4.50 | 82.06 | 110.71 | 61.61 |
| PILLAR-Bin 2-round t=250 MiniLM (beta3 | all terms) | 15.63 / 30.85 | 22.31 | 4.50 | 7.48 | 34.30 | 3.40 |
| PILLAR-Bin 1-round t=2500 MiniLM (beta3 | all terms) | 19.48 / 30.21 | 47.34 | 4.50 | 820.59 | 872.43 | 616.03 |
| PILLAR-Bin 2-round t=2500 MiniLM (beta3 | all terms) | 19.48 / 30.21 | 26.93 | 4.50 | 38.09 | 69.51 | 10.24 |
| PILLAR-Tree C1 MiniLM (q* | all terms) | 11.69 / 22.81 | 24.45 | 4.50 | 16.31 | 45.26 | 8.12 |
| PILLAR-Tree C2 MiniLM (q* | all terms) | 17.19 / 24.88 | 25.67 | 4.50 | 18.90 | 49.08 | 8.12 |
| PILLAR-Tree C3 MiniLM (q* | all terms) | 28.83 / 32.55 | 45.89 | 4.50 | 96.08 | 146.47 | 7.10 |
| PILLAR-Tree C4 MiniLM (q* | all terms) | 28.34 / 32.49 | 53.17 | 4.50 | 82.71 | 140.37 | 5.61 |
| PILLAR-Tree C5 MiniLM (q* | all terms) | 28.54 / 30.94 | 75.15 | 4.50 | 66.25 | 145.90 | 7.69 |

### dbpedia

| system | nDCG@10 +150M | online | Pre. | epoch | MiB/search | client state GiB |
|---|---|---|---|---|---|---|
| COURIER SAQ2 | 45.65 | 296.81 | 22.50 | 0.00 | 319.31 | 0.06 |
| Download 2-bit index | 49.24 | 21.56 | 4.50 | 0.00 | 26.06 | 1.02 |
| PACMANN 768 + CE | 43.01 | 132.19 | 4.50 | 250.85 | 387.53 | 2.67 |
| PACMANN PCA-192 + CE | 38.13 | 64.69 | 4.50 | 70.24 | 139.42 | 0.75 |
| Tiptoe + CE | 25.31 | 22.25 | 44.66 | 0.00 | 66.91 | 0.00 |
| PILLAR-Bin 1-round t=250 DenseOn (beta3 | all terms) | 26.32 / 35.19 | 31.84 | 4.50 | 326.96 | 363.30 | 245.45 |
| PILLAR-Bin 2-round t=250 DenseOn (beta3 | all terms) | 26.32 / 35.19 | 23.94 | 4.50 | 26.55 | 54.99 | 11.26 |
| PILLAR-Bin 1-round t=2500 DenseOn (beta3 | all terms) | 37.97 / 47.33 | 124.24 | 4.50 | 3269.62 | 3398.36 | 2454.52 |
| PILLAR-Bin 2-round t=2500 DenseOn (beta3 | all terms) | 37.97 / 47.33 | 40.02 | 4.50 | 127.64 | 172.16 | 26.71 |
| PILLAR-Tree C1 DenseOn (q* | all terms) | 22.84 / 38.90 | 28.36 | 4.50 | 50.85 | 83.70 | 23.44 |
| PILLAR-Tree C2 DenseOn (q* | all terms) | 34.32 / 40.07 | 28.99 | 4.50 | 52.84 | 86.33 | 23.44 |
| PILLAR-Tree C3 DenseOn (q* | all terms) | 48.22 / 48.25 | 49.88 | 4.50 | 122.91 | 177.30 | 16.98 |
| PILLAR-Tree C4 DenseOn (q* | all terms) | 47.91 / 47.93 | 40.66 | 4.50 | 96.41 | 141.57 | 13.69 |
| PILLAR-Tree C5 DenseOn (q* | all terms) | 47.44 / 47.39 | 70.89 | 4.50 | 126.09 | 201.48 | 22.97 |
| PILLAR-Bin 1-round t=250 MiniLM (beta3 | all terms) | 24.27 / 31.44 | 24.15 | 4.50 | 82.06 | 110.71 | 61.61 |
| PILLAR-Bin 2-round t=250 MiniLM (beta3 | all terms) | 24.27 / 31.44 | 22.29 | 4.50 | 7.08 | 33.87 | 3.14 |
| PILLAR-Bin 1-round t=2500 MiniLM (beta3 | all terms) | 32.04 / 38.30 | 47.34 | 4.50 | 820.59 | 872.43 | 616.03 |
| PILLAR-Bin 2-round t=2500 MiniLM (beta3 | all terms) | 32.04 / 38.30 | 26.83 | 4.50 | 36.29 | 67.62 | 9.72 |
| PILLAR-Tree C1 MiniLM (q* | all terms) | 20.07 / 32.40 | 23.99 | 4.50 | 15.02 | 43.51 | 7.22 |
| PILLAR-Tree C2 MiniLM (q* | all terms) | 28.98 / 32.93 | 24.75 | 4.50 | 17.18 | 46.43 | 7.22 |
| PILLAR-Tree C3 MiniLM (q* | all terms) | 39.12 / 39.17 | 49.80 | 4.50 | 81.20 | 135.50 | 5.85 |
| PILLAR-Tree C4 MiniLM (q* | all terms) | 39.30 / 39.36 | 41.64 | 4.50 | 69.94 | 116.08 | 4.87 |
| PILLAR-Tree C5 MiniLM (q* | all terms) | 38.28 / 38.28 | 69.17 | 4.50 | 56.75 | 130.43 | 6.73 |
