#!/bin/bash
# Re-measure Pacmann with the record-delivery fix: 400 NQ queries, PCA-192 and full-768,
# same search parameters and same core allocation as the published run.
set -euo pipefail
R=/encore/runs/pacmann_recovery_0924
PAC192=/encore/runs/pacmann_pca192_0923/inputs
PAC768=/encore/runs/efficient_followup_0917/baselines_v3/inputs
OLD=/encore/runs/followup_0917/baselines
export LD_LIBRARY_PATH="$OLD/prefix/lib:$OLD/prefix/lib64" CUDA_VISIBLE_DEVICES=
TIMED="GOMAXPROCS=8 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8"

run() { # tag dim inputs binary extra...
  local tag=$1 dim=$2 inputs=$3 bin=$4; shift 4
  local o="$R/results/$tag"; rm -rf "$o"; mkdir -p "$o"
  echo "[$(date '+%F %T')] START $tag"
  /usr/bin/time -v -o "$o/time_v.txt" \
    env $TIMED PACMANN_DIAG_REPORT="$o/diag.json" \
    taskset -c 24-31 "$bin" -n 2681468 -d "$dim" -m 32 -k 100 -q 400 \
    -input "$inputs/pacmann_documents.fvecs" -query "$inputs/pacmann_queries.fvecs" \
    -output "$o/rankings.txt" -report "$o/cost_report.txt" \
    -step 20 -parallel 3 -rtt 0 "$@" > "$o/run.log" 2>&1
  echo "[$(date '+%F %T')] DONE $tag"
}

run fixed192 192 "$PAC192" "$R/pacmann_fixed"
run fixed768 768 "$PAC768" "$R/pacmann_fixed"
run nonpriv192 192 "$PAC192" "$R/pacmann_fixed" -nonprivate
run nonpriv768 768 "$PAC768" "$R/pacmann_fixed" -nonprivate
echo "[$(date '+%F %T')] ALL_DONE"
