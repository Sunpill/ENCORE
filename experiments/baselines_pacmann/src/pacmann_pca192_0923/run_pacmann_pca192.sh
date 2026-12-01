#!/bin/bash
# Pacmann on the common DenseOn embeddings under its own PCA-192 transform and its own search
# parameters (-m 32 -k 100 -step 20 -parallel 3), on the same 400 NQ queries.
set -euo pipefail
RUN=/encore/runs/pacmann_pca192_0923
OLD=/encore/runs/followup_0917/baselines
GO=/encore/base/goroot/go/bin/go
PY=/encore/base/micromamba/envs/encbench/bin/python
mkdir -p "$RUN"
cd "$RUN"
export PATH="$(dirname $GO):$PATH"
export GOPATH="$OLD/gopath" GOMODCACHE="$OLD/gomodcache" GOCACHE="$OLD/gocache"
export GOMAXPROCS=16 GOFLAGS=-p=4 CGO_ENABLED=1
export CGO_CXXFLAGS="-std=c++20 -I$OLD/prefix/include -I$OLD/prefix/include/SEAL-4.1"
export CGO_CFLAGS="-I$OLD/prefix/include"
export CGO_LDFLAGS="-L$OLD/prefix/lib -L$OLD/prefix/lib64 -lstdc++"
export LD_LIBRARY_PATH="$OLD/prefix/lib:$OLD/prefix/lib64"
export OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 MKL_NUM_THREADS=16 PACMANN_GRAPH_THREADS=16
export CUDA_VISIBLE_DEVICES=

log() { echo "[$(date '+%F %T')] $*" | tee -a "$RUN/driver.log"; }

log "copy pristine pacmann sources (unpatched: 192 dimensions)"
[ -d "$RUN/pacmann" ] || cp -r "$OLD/work/pacmann" "$RUN/pacmann"
grep -q ",192,32," "$RUN/pacmann/graph_build.go" && log "graph_build.go builds at 192 dimensions"

log "build graph binary"
[ -x "$RUN/pacmann_graph" ] || (cd "$RUN/pacmann" && "$GO" build -o "$RUN/pacmann_graph" graph_build.go) 2>&1 | tee -a "$RUN/build.log"

log "prepare PCA-192 inputs"
[ -f "$RUN/inputs/COMPLETE.json" ] || "$PY" -u "$RUN/prepare_pacmann_pca192.py" "$RUN/inputs" 2>&1 | tee -a "$RUN/prepare.log"

log "build the degree-32 graph (16 threads)"
[ -f "$RUN/inputs/pacmann_documents_2681468_192_32_graph.npy" ] || \
  "$RUN/pacmann_graph" -input "$RUN/inputs/pacmann_documents.fvecs" -n 2681468 2>&1 | tee -a "$RUN/graph.log"

log "private search: 400 queries, -m 32 -k 100 -step 20 -parallel 3"
mkdir -p "$RUN/pacmann_results"
OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 GOMAXPROCS=8 \
  taskset -c 24-31 "$OLD/bin/pacmann" -n 2681468 -d 192 -m 32 -k 100 -q 400 \
  -input "$RUN/inputs/pacmann_documents.fvecs" -query "$RUN/inputs/pacmann_queries.fvecs" \
  -output "$RUN/pacmann_results/rankings.txt" -report "$RUN/pacmann_results/cost_report.txt" \
  -step 20 -parallel 3 -rtt 0 2>&1 | tee -a "$RUN/search.log"

log "DONE"
cat "$RUN/pacmann_results/cost_report.txt" | tee -a "$RUN/driver.log"
