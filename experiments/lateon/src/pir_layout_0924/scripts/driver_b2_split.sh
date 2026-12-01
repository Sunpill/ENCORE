#!/bin/bash
# 2-bit chain, split so only one store is resident at a time.
# At 2 bits the page store is 15.4 GiB and the document store 27.0 GiB; the filesystem is shared,
# was at 100% earlier today, and a Climate-FEVER encode is writing to it concurrently, so they are
# built, gated, measured and deleted one after the other rather than together.
set -eu
ROOT=/encore/runs/lateon_pir_b_0924
DS=nq
PY=/encore/base/micromamba/envs/encbench/bin/python
cd "$ROOT/scripts"

$PY -c "import json,sys; d=json.load(open(sys.argv[1])); assert d['status']=='PASS'; print('b1 PASS, %d cases' % len(d['cases']))" \
    "$ROOT/results/bench_b1/COMPLETE.json"

# reclaim the 1-bit stores (files this job created, and only after they were measured)
for f in cluster_pages.bin document.bin; do
  p="$ROOT/work/pages_${DS}_b1/$f"
  if [ -f "$p" ]; then echo "[b2] reclaiming $(du -h "$p" | cut -f1) $p"; rm -f "$p"; fi
done
df -h /encore | tail -1

# ---- pass 1: page store only -> Stage-1 -------------------------------------------------------
if [ ! -f "$ROOT/work/pages_${DS}_b2/EXPORT_COMPLETE.json" ]; then
  echo "[b2] export pages (cluster only)"
  taskset -c 0-47 "$PY" -u export_pages.py --index "$ROOT/work/index_$DS" \
      --out "$ROOT/work/pages_${DS}_b2" --nbits 2 --page-bytes 65536 --min-free-gib 25 \
      --codec "$ROOT/work/codec/codec.npz" > "$ROOT/logs/$DS/export_b2.log" 2>&1
fi
bash driver_bench.sh "$DS" b2c "$ROOT/work/pages_${DS}_b2" "cluster" "1 2 4 8" "8192"
echo "[b2] stage-1 measured; reclaiming page store"
rm -f "$ROOT/work/pages_${DS}_b2/cluster_pages.bin"
df -h /encore | tail -1

# ---- pass 2: document store only -> Stage-2 ---------------------------------------------------
if [ ! -f "$ROOT/work/docs_${DS}_b2/EXPORT_COMPLETE.json" ]; then
  echo "[b2] export document store only"
  taskset -c 0-47 "$PY" -u export_pages.py --index "$ROOT/work/index_$DS" \
      --out "$ROOT/work/docs_${DS}_b2" --nbits 2 --page-bytes 65536 --min-free-gib 25 \
      --codec "$ROOT/work/codec/codec.npz" --document-only > "$ROOT/logs/$DS/export_b2doc.log" 2>&1
fi
bash driver_bench.sh "$DS" b2d "$ROOT/work/docs_${DS}_b2" "document" "2" "8192 256 32"
echo "[b2] stage-2 measured; reclaiming document store"
rm -f "$ROOT/work/docs_${DS}_b2/document.bin"
df -h /encore | tail -1
echo "[b2] COMPLETE"
