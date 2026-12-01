#!/bin/bash
# 2-bit chain: reclaim the 1-bit stores, export, gate, measure.
# The 1-bit stores are only deleted after the 1-bit measurement has actually completed, and only
# files this job created are removed.
set -eu
ROOT=/encore/runs/lateon_pir_b_0924
DS=${1:-nq}
PY=/encore/base/micromamba/envs/encbench/bin/python
cd "$ROOT/scripts"

test -f "$ROOT/results/bench_b1/COMPLETE.json"
$PY -c "import json,sys; d=json.load(open(sys.argv[1])); assert d['status']=='PASS', d; print('b1 measurement PASS, %d cases' % len(d['cases']))" \
    "$ROOT/results/bench_b1/COMPLETE.json"

for f in cluster_pages.bin document.bin; do
  p="$ROOT/work/pages_${DS}_b1/$f"
  if [ -f "$p" ]; then echo "[b2] reclaiming $(du -h "$p" | cut -f1) $p"; rm -f "$p"; fi
done
df -h /encore | tail -1

bash driver_stage.sh "$DS" 2 nowait withdoc
bash driver_bench.sh "$DS" b2 "$ROOT/work/pages_${DS}_b2" "cluster document" "1 2 4 8" "8192 256 32"
echo "[b2] done"
