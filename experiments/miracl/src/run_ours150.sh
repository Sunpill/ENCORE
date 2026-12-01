#!/bin/bash
# COURIER MIRACL rows reranked by ettin-reranker-150m (src/score.py with CE=150m), on the baseline RAM ledger.
set -uo pipefail
source /encore/archive/miracl/base/src/lib.sh
cd $ROOT
job ours_score_150m 30 env CUDA_VISIBLE_DEVICES=$(uuid 0) CE=150m OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false \
  taskset -c 40-43 $CE -u src/score.py $ROOT 16384
