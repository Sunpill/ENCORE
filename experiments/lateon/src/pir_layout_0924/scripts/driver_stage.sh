#!/bin/bash
# Wait for the shard encoders, assemble the manifest, then export + gate one nbits.
# Usage: driver_stage.sh <dataset> <nbits> [wait|nowait] [withdoc|nodoc]
set -eu
ROOT=/encore/runs/lateon_pir_b_0924
DS=${1:-nq}
NB=${2:-1}
WAIT=${3:-wait}
DOC=${4:-withdoc}
PY=/encore/base/micromamba/envs/encbench/bin/python
INDEX=$ROOT/work/index_$DS
LOG=$ROOT/logs/$DS
mkdir -p "$LOG"
cd "$ROOT/scripts"

if [ "$WAIT" = wait ]; then
  echo "[driver] waiting for 5 shard done files"
  until [ "$(ls "$INDEX"/shard_logs/shard_*.done 2>/dev/null | wc -l)" -eq 5 ]; do sleep 30; done
  echo "[driver] shards done"
fi

if [ ! -f "$INDEX/ENCODE_COMPLETE.json" ]; then
  echo "[driver] assembling manifest"
  taskset -c 64-95 "$PY" -u assemble_manifest.py --dataset "$DS" --index "$INDEX" \
      --codec "$ROOT/work/codec/codec.npz" --chunk-docs 8192 > "$LOG/assemble.log" 2>&1
  echo "[driver] assemble ok"
fi

OUT=$ROOT/work/pages_${DS}_b$NB
if [ ! -f "$OUT/EXPORT_COMPLETE.json" ]; then
  echo "[driver] exporting pages nbits=$NB ($DOC)"
  EXTRA=""
  if [ "$DOC" = withdoc ]; then EXTRA="--with-document"; fi
  taskset -c 64-95 "$PY" -u export_pages.py --index "$INDEX" --out "$OUT" --nbits "$NB" \
      --page-bytes 65536 --min-free-gib 25 --codec "$ROOT/work/codec/codec.npz" $EXTRA \
      > "$LOG/export_b$NB.log" 2>&1
  echo "[driver] export ok"
fi

echo "[driver] layout gate nbits=$NB"
taskset -c 64-95 "$PY" -u layout_gate.py --export "$OUT/EXPORT_COMPLETE.json" \
    --out "$ROOT/results/gate_b$NB" --sample-cells 256 --rehash-store \
    > "$LOG/gate_b$NB.log" 2>&1
echo "[driver] gate PASS nbits=$NB"
