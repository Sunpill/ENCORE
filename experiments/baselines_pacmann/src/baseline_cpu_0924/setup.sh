#!/bin/bash
# Build the instrumented Tiptoe test binary and the instrumented Pacmann binary.
# Building is not a measurement; it may use any cores.
set -euo pipefail
R=/encore/runs/baseline_cpu_0924
TIP=/encore/runs/tiptoe_pca192_0922
PAC=/encore/runs/pacmann_pca192_0923
FU=/encore/runs/efficient_followup_0917
OLD=/encore/runs/followup_0917/baselines
GO=/encore/base/goroot/go/bin/go

export PATH="$(dirname $GO):$PATH"
export GOPATH="$OLD/gopath" GOMODCACHE="$OLD/gomodcache" GOCACHE="$OLD/gocache"
export GOMAXPROCS=16 GOFLAGS=-p=4 CGO_ENABLED=1
export CGO_CXXFLAGS="-std=c++20 -I$OLD/prefix/include -I$OLD/prefix/include/SEAL-4.1"
export CGO_CFLAGS="-I$OLD/prefix/include"
export CGO_LDFLAGS="-L$OLD/prefix/lib -L$OLD/prefix/lib64 -lstdc++"
export LD_LIBRARY_PATH="$OLD/prefix/lib:$OLD/prefix/lib64"
export CUDA_VISIBLE_DEVICES=

mkdir -p "$R/results" "$R/logs"
cd "$R"

echo "[setup] copy tiptoe source (read-only source tree is not modified)"
[ -d "$R/tiptoe" ] || cp -r "$TIP/tiptoe" "$R/tiptoe"
cp "$R/src/matched_baseline_test.go" "$R/tiptoe/search/protocol/matched_baseline_test.go"
echo "[setup] build tiptoe test binary"
( cd "$R/tiptoe" && "$GO" test -c -o "$R/tiptoe.test" ./search/protocol ) > "$R/logs/build_tiptoe.log" 2>&1
ls -l "$R/tiptoe.test"

echo "[setup] copy pacmann source and apply CPU accounting patch"
rm -rf "$R/pacmann" && cp -r "$PAC/pacmann" "$R/pacmann"
cp "$R/src/cpuacct.go" "$R/pacmann/pianopir/cpuacct.go"
/usr/bin/python3 "$R/src/patch_pacmann.py" "$R/pacmann"
echo "[setup] build pacmann binary"
( cd "$R/pacmann" && "$GO" build -o "$R/pacmann_cpu" private-search.go ) > "$R/logs/build_pacmann.log" 2>&1
ls -l "$R/pacmann_cpu"

echo "[setup] copy the published warm harness helpers for ours (originals untouched)"
cp "$FU/warm_minimal.py" "$R/ours/warm_minimal.py"
cp "$FU/memory_monitor.py" "$R/ours/memory_monitor.py"
cp "$R/src/ours_cpu.py" "$R/ours/ours_cpu.py"

echo "[setup] record hashes"
sha256sum "$R/tiptoe.test" "$R/pacmann_cpu" "$R/src/"* "$R/pacmann/private-search.go" \
  "$R/pacmann/pianopir/pir.go" "$R/tiptoe/search/protocol/matched_baseline_test.go" \
  > "$R/HASHES.txt"
echo SETUP_DONE
