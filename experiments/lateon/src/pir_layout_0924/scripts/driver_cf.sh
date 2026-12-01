#!/bin/bash
# Climate-FEVER chain: wait for the encoders, assemble, then build/gate/measure the page store for
# one nbits. Only the page store is built: Stage-2/Stage-3 for this corpus would need a 32.5 GiB
# document store and an 11.1 GiB text store that do not exist, and Stage-1 is the only stage whose
# geometry depends on the model at all.
set -eu
ROOT=/encore/runs/lateon_pir_b_0924
DS=climate-fever
NB=${1:-1}
WAIT=${2:-wait}
PY=/encore/base/micromamba/envs/encbench/bin/python
INDEX=$ROOT/work/index_$DS
LOG=$ROOT/logs/$DS
mkdir -p "$LOG"
cd "$ROOT/scripts"

if [ "$WAIT" = wait ]; then
  echo "[cf] waiting for 5 shard done files"
  until [ "$(ls "$INDEX"/shard_logs/shard_*.done 2>/dev/null | wc -l)" -eq 5 ]; do sleep 30; done
  echo "[cf] encoders done"
fi

if [ ! -f "$INDEX/ENCODE_COMPLETE.json" ]; then
  echo "[cf] assembling manifest"
  taskset -c 64-95 "$PY" -u assemble_manifest.py --dataset "$DS" --index "$INDEX" \
      --codec "$ROOT/work/codec_cf/codec.npz" --chunk-docs 8192 > "$LOG/assemble.log" 2>&1
  echo "[cf] assemble ok (control asserted)"
fi

OUT=$ROOT/work/pages_${DS}_b$NB
if [ ! -f "$OUT/EXPORT_COMPLETE.json" ]; then
  echo "[cf] export pages nbits=$NB"
  taskset -c 64-95 "$PY" -u export_pages.py --index "$INDEX" --out "$OUT" --nbits "$NB" \
      --page-bytes 65536 --min-free-gib 25 --codec "$ROOT/work/codec_cf/codec.npz" --no-text \
      > "$LOG/export_b$NB.log" 2>&1
  echo "[cf] export ok"
fi

bash driver_bench.sh "$DS" "cf_b$NB" "$OUT" "cluster" "1 2 4 8" "8192" "lateoncf"
echo "[cf] stage-1 measured for nbits=$NB; reclaiming page store"
rm -f "$OUT/cluster_pages.bin"
df -h /encore | tail -1
echo "[cf] COMPLETE nbits=$NB"
