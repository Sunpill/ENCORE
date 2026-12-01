#!/bin/bash
set -euo pipefail
R=/encore/runs/pacmann_recovery_0924
PAC=/encore/runs/pacmann_pca192_0923
OLD=/encore/runs/followup_0917/baselines
export LD_LIBRARY_PATH="$OLD/prefix/lib:$OLD/prefix/lib64" CUDA_VISIBLE_DEVICES=
O="$R/fixed/smoke192"; rm -rf "$O"; mkdir -p "$O"
env GOMAXPROCS=8 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 \
  PACMANN_DIAG_REPORT="$O/diag.json" \
  taskset -c 24-31 "$R/pacmann_fixed" -n 2681468 -d 192 -m 32 -k 100 -q 40 \
  -input "$PAC/inputs/pacmann_documents.fvecs" -query "$PAC/inputs/pacmann_queries.fvecs" \
  -output "$O/rankings.txt" -report "$O/cost_report.txt" \
  -step 20 -parallel 3 -rtt 0 > "$O/run.log" 2>&1
echo SMOKE_DONE
