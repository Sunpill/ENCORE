#!/bin/bash
# MIRACL-en corpus-size scaling (src/mscale.py): the three runs in parallel, one GPU and four cores each, then the 17M and
# 150M cross-encoders. Ahead of the baseline queue: every reservation goes through lib.sh's mem_prio.
# usage: setsid nohup bash src/run_mscale.sh > /dev/null 2>&1 < /dev/null &   (restart-safe)
set -uo pipefail
source /encore/archive/miracl/base/src/lib.sh
M=$ROOT/mscale
mkdir -p $M

seed() {  # seed gpu cores subsample_dir
  PRIO=1 job mscale_s$1 8 env CUDA_VISIBLE_DEVICES=$(uuid $2) BUILD_CPUS=$3 SUBDIR=$4 $PY -u $ROOT/src/mscale.py $M $1
}

log "mscale launch pid $$"
seed 1 5 40-43 $M & seed 2 6 36-39 /encore/scratch/miracl_mscale & seed 3 0 32-35 $M &
wait
PRIO=1 job mscale_score 30 env CUDA_VISIBLE_DEVICES=$(uuid 1) $CE -u $ROOT/src/mscale.py $M score
log "mscale ALL DONE"
