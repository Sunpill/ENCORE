#!/bin/bash
# B2 layout chain for one corpus, run after every token has been assigned under the three codecs.
# Per codec seed: assemble the manifest (token control asserted), then for nbits 1 and 2:
# export the 64 KiB padded page store, run the layout gate on the real store, derive the public
# Stage-1 geometry, delete the store. The seed's codes and residuals are deleted after both bit
# widths passed. assemble_manifest.py, export_pages.py and layout_gate.py are the published files.
# CPU only (64-95). One store on disk at a time.
#
# Variant "quality": chunks of 25,000 documents written by b2_assign.py from the quality
#   pipeline's fp16 chunks (control: the published codec on the same embeddings).
# Variant "grid": chunks of 8192 documents written by grid_assign.py, the published encode grid
#   (control: seed 20260915 against the published cell counts, page directory and store hash).
set -u
DS=$1
VARIANT=${2:-quality}
BASE=/encore/runs/lateon_x3_0930
S=$BASE/scripts
P=/encore/base/micromamba/envs/encbench/bin/python
export CUDA_VISIBLE_DEVICES=
if [ "$VARIANT" = grid ]; then
  ROOT=$BASE/work/b2grid/$DS; RES=$BASE/results/b2grid/$DS; LOG=$BASE/logs/b2grid_$DS; CHUNK_DOCS=8192
else
  ROOT=$BASE/work/b2/$DS; RES=$BASE/results/b2/$DS; LOG=$BASE/logs/b2_$DS; CHUNK_DOCS=25000
fi
CPUS=64-95
mkdir -p "$RES" "$LOG"
cd "$S"

note () { echo "[$(date '+%F %H:%M:%S')] $* | free=$(df -B1 --output=avail /encore | tail -1 | awk '{printf "%.2f", $1/1073741824}') GiB" | tee -a "$LOG/chain.log"; }

note "B2 CHAIN START $DS ($VARIANT)"
if [ "$VARIANT" = grid ]; then
  [ -f "$ROOT/ALL_CHUNKS_DONE" ] || { note "grid assignment not complete; refusing to start"; exit 1; }
else
  for i in 0 1; do
    [ -f "$ROOT/assign_worker_$i.done" ] || { note "assigner $i has not finished; refusing to start"; exit 1; }
  done
  # Control of the assignment path: the PUBLISHED codec on this job's embeddings.
  if [ ! -f "$RES/pub_control.json" ]; then
    taskset -c $CPUS "$P" -u pub_control.py --dataset "$DS" --root "$ROOT" --out "$RES/pub_control.json" \
      > "$LOG/pub_control.log" 2>&1 || { note "PUB CONTROL FAILED"; exit 1; }
    note "published-codec control written"
  fi
  rm -rf "$ROOT/pub/codes"
fi

for SEED in 20260915 20260916 20260917; do
  INDEX=$ROOT/s$SEED
  CODEC=$BASE/work/b2/$DS/codec_s$SEED/codec.npz
  if [ -f "$RES/SEED_DONE_s$SEED" ]; then continue; fi
  if [ ! -f "$INDEX/ENCODE_COMPLETE.json" ]; then
    taskset -c $CPUS "$P" -u assemble_manifest.py --dataset "$DS" --index "$INDEX" \
      --codec "$CODEC" --chunk-docs "$CHUNK_DOCS" > "$LOG/assemble_s$SEED.log" 2>&1 \
      || { note "ASSEMBLE FAILED seed $SEED"; exit 1; }
    note "seed $SEED manifest assembled (token control asserted)"
  fi
  cp "$INDEX/CONTROL.json" "$RES/control_s$SEED.json"
  cp "$INDEX/cell_token_counts.npy" "$RES/cell_token_counts_s$SEED.npy"
  for NB in 1 2; do
    OUT=$ROOT/pages_s${SEED}_b$NB
    GATE=$RES/gate_s${SEED}_b$NB
    if [ -f "$RES/geometry_s${SEED}_b$NB.json" ] && [ -f "$GATE/LAYOUT_GATE.json" ]; then continue; fi
    rm -rf "$OUT" "$GATE"
    taskset -c $CPUS "$P" -u export_pages.py --index "$INDEX" --out "$OUT" --nbits "$NB" \
      --page-bytes 65536 --min-free-gib 80 --codec "$CODEC" --no-text \
      > "$LOG/export_s${SEED}_b$NB.log" 2>&1 || { note "EXPORT FAILED seed $SEED b$NB"; exit 1; }
    note "seed $SEED b$NB page store exported"
    taskset -c $CPUS "$P" -u layout_gate.py --export "$OUT/EXPORT_COMPLETE.json" --out "$GATE" \
      --sample-cells 256 --rehash-store > "$LOG/gate_s${SEED}_b$NB.log" 2>&1 \
      || { note "LAYOUT GATE FAILED seed $SEED b$NB"; exit 1; }
    note "seed $SEED b$NB layout gate PASS"
    taskset -c $CPUS "$P" -u geometry.py --directory "$OUT/page_directory.npz" --nbits "$NB" \
      --export "$OUT/EXPORT_COMPLETE.json" --label "${DS}_${VARIANT}_s${SEED}_b$NB" \
      --out "$RES/geometry_s${SEED}_b$NB.json" > "$LOG/geometry_s${SEED}_b$NB.log" 2>&1 \
      || { note "GEOMETRY FAILED seed $SEED b$NB"; exit 1; }
    cp "$OUT/page_directory.npz" "$RES/page_directory_s${SEED}_b$NB.npz"
    cp "$OUT/EXPORT_COMPLETE.json" "$RES/EXPORT_COMPLETE_s${SEED}_b$NB.json"
    rm -f "$OUT/cluster_pages.bin"
    note "seed $SEED b$NB geometry written, page store deleted"
  done
  rm -rf "$INDEX/chunks"
  touch "$RES/SEED_DONE_s$SEED"
  note "seed $SEED complete, codes and residuals deleted"
done
if [ "$VARIANT" = grid ]; then
  taskset -c $CPUS "$P" -u grid_control.py --dataset "$DS" --res "$RES" --out "$RES/grid_control.json" \
    > "$LOG/grid_control.log" 2>&1 || { note "GRID CONTROL FAILED"; exit 1; }
  note "grid control (seed 20260915 against the published run) written"
fi
touch "$RES/CHAIN_DONE"
note "B2 CHAIN DONE $DS ($VARIANT)"
