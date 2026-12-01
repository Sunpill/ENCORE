#!/bin/bash
# Tiptoe with the DenseOn768 encoder under its own PCA-192 / five-bit transform.
# Same build environment, binary layout, CPU pinning (cores 24-31) and thread limits as the
# 768/4-bit run in runs/efficient_followup_0917/baseline_campaign.py.
set -euo pipefail
T=/encore/runs/tiptoe_pca192_0922
E=/encore/runs/efficient_followup_0917
OLD=/encore/runs/followup_0917/baselines
GO=/encore/base/goroot/go/bin/go
PY=/encore/base/micromamba/envs/encbench/bin/python
cd "$T"
export PATH="$(dirname $GO):$PATH" GOPATH=$OLD/gopath GOMODCACHE=$OLD/gomodcache GOCACHE=$OLD/gocache
export GOMAXPROCS=16 GOFLAGS=-p=4 CGO_ENABLED=1
export CGO_CXXFLAGS="-std=c++20 -I$OLD/prefix/include -I$OLD/prefix/include/SEAL-4.1"
export CGO_CFLAGS="-I$OLD/prefix/include" CGO_LDFLAGS="-L$OLD/prefix/lib -L$OLD/prefix/lib64 -lstdc++"
export LD_LIBRARY_PATH=$OLD/prefix/lib:$OLD/prefix/lib64
export OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 MKL_NUM_THREADS=16 CUDA_VISIBLE_DEVICES=
TIMED=(GOMAXPROCS=8 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8)

echo "[$(date '+%F %T')] build"
if [ ! -x "$T/tiptoe.test" ]; then
  rm -rf "$T/tiptoe"
  cp -r "$E/baselines_v3/tiptoe" "$T/tiptoe"
  cp "$OLD/source_v13/matched_baseline_test.go" "$T/tiptoe/search/protocol/matched_baseline_test.go"
  grep -q '192, 5)' "$T/tiptoe/search/protocol/matched_baseline_test.go"
  (cd "$T/tiptoe" && "$GO" test -c -o "$T/tiptoe.test" ./search/protocol) > "$T/build.log" 2>&1
fi

echo "[$(date '+%F %T')] prepare smoke"
"$PY" "$T/prepare_denseon_pca192.py" "$T/smoke" --smoke > "$T/prepare_smoke.log" 2>&1
echo "[$(date '+%F %T')] tiptoe smoke"
env "${TIMED[@]}" MATCHED_INPUT="$T/smoke" MATCHED_OUTPUT="$T/smoke_result" MATCHED_QUERY_LIMIT=3 \
  taskset -c 24-31 "$T/tiptoe.test" -test.run '^TestMatchedBaseline$' -test.v -test.timeout 20m > "$T/tiptoe_smoke.log" 2>&1
test -f "$T/smoke_result/COMPLETE.json"

echo "[$(date '+%F %T')] prepare full"
"$PY" "$T/prepare_denseon_pca192.py" "$T/inputs" > "$T/prepare_full.log" 2>&1
echo "[$(date '+%F %T')] tiptoe full"
env "${TIMED[@]}" MATCHED_INPUT="$T/inputs" MATCHED_OUTPUT="$T/tiptoe_results" \
  taskset -c 24-31 "$T/tiptoe.test" -test.run '^TestMatchedBaseline$' -test.v -test.timeout 4h > "$T/tiptoe.log" 2>&1
test -f "$T/tiptoe_results/COMPLETE.json"

echo "[$(date '+%F %T')] collect"
"$PY" "$T/collect_pca192.py" "$T" > "$T/collect.log" 2>&1
echo "[$(date '+%F %T')] DONE"
