#!/bin/bash
# AToMiC COURIER SAQ1 after the main run (results/ALL_DONE): 1-bit encode + search on the three builds, jina-reranker-m0 on
# the new top-32 pairs (GPU 0 only; the other GPUs are busy), metrics and condensed nDCG with every arm. Same logs/<step>.ok
# convention as run_atomic.sh, so a rerun resumes; writes $D/SAQ1_DONE at the end.
set -uo pipefail
D=${ATOMIC_DIR:-/encore/scratch/atomic_run}
SRC=$D/src
PY=/encore/runs/imgquery_infoseek_1103/venv/bin/python
export HF_HOME=/encore/base/hf_cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
export OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 ATOMIC_DIR=$D
GPU=GPU-c31444b5-df45-f5d6-341c-a3a2ba21c625   # GPU 0
L=$D/logs/driver_saq1.log
log() { echo "[$(date '+%F %T')] $*" >> $L; }
step() {
  local name=$1; shift
  [ -f $D/logs/$name.ok ] && return 0
  rm -f $D/logs/$name.fail; log "start $name"
  "$@" > $D/logs/$name.log 2>&1 || { log "FAIL $name"; touch $D/logs/$name.fail; return 1; }
  touch $D/logs/$name.ok; log "ok $name"
}
log "launch pid $$"
[ -f $D/results/RESULTS_main.json ] || cp $D/results/RESULTS.json $D/results/RESULTS_main.json
[ -f $D/results/CONDENSED_main.json ] || cp $D/results/CONDENSED.json $D/results/CONDENSED_main.json
for s in 1 2 3; do step codec_b1_s$s taskset -c $((56 + 4 * s))-$((59 + 4 * s)) $PY -u $SRC/codec_search_img.py $s 1 & done; wait
for s in 1 2 3; do [ -f $D/logs/codec_b1_s$s.ok ] || exit 1; done
ARMS=""
for s in 1 2 3; do ARMS="$ARMS tiptoe_s$s=$D/tiptoe/s$s/rankings.txt pacmann192_s$s=$D/pacmann/runs/pac192_s$s/rankings.txt pillar_c3_s$s=$D/pillar/rankings_c3_qstar_s$s.txt"; done
step todo_saq1 $PY -u $SRC/score_atomic.py todo $ARMS || exit 1
step ce_saq1 env CUDA_VISIBLE_DEVICES=$GPU $PY -u $SRC/score_atomic.py ce 0 1 || exit 1
step metrics_saq1 $PY -u $SRC/score_atomic.py metrics $ARMS || exit 1
step condensed_saq1 $PY -u $SRC/condensed.py $ARMS || exit 1
touch $D/SAQ1_DONE && log "SAQ1 DONE"
