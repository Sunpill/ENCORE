#!/bin/bash
set -euo pipefail
R=/encore/runs/pacmann_recovery_0924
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
TREE=$1; OUT=$2
cd "$TREE" && "$GO" build -o "$OUT" private-search.go
ls -l "$OUT"
