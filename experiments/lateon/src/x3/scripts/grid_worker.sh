#!/bin/bash
# One published-grid B2 worker (grid_assign.py): NQ then Climate-FEVER, dynamic chunk claims.
# Usage: grid_worker.sh <name> <gpu uuid> <cpus> [yield pattern]
set -u
NAME=$1
UUID=$2
CPUS=$3
YIELD=${4:-}
BASE=/encore/runs/lateon_x3_0930
S=$BASE/scripts
P=/encore/base/micromamba/envs/encbench/bin/python
export HF_HOME=/encore/base/hf_cache
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
LOG=$BASE/logs/b2grid
mkdir -p "$LOG"
for DS in nq climate-fever; do
  ROOT=$BASE/work/b2grid/$DS
  mkdir -p "$ROOT"
  if [ -f "$ROOT/ALL_CHUNKS_DONE" ]; then continue; fi
  CUDA_VISIBLE_DEVICES=$UUID OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 NUMEXPR_NUM_THREADS=8 \
    taskset -c "$CPUS" "$P" -u "$S/grid_assign.py" --dataset "$DS" --out "$ROOT" --worker "$NAME" \
    --yield-while "$YIELD" \
    --codec "s20260915=$BASE/work/b2/$DS/codec_s20260915/codec.npz" \
    --codec "s20260916=$BASE/work/b2/$DS/codec_s20260916/codec.npz" \
    --codec "s20260917=$BASE/work/b2/$DS/codec_s20260917/codec.npz" \
    >> "$LOG/worker_${NAME}_$DS.log" 2>&1 \
    || { echo "[$(date '+%F %H:%M:%S')] worker $NAME FAILED on $DS" >> "$LOG/chain.log"; exit 1; }
  echo "[$(date '+%F %H:%M:%S')] worker $NAME finished its pass over $DS" >> "$LOG/chain.log"
done
