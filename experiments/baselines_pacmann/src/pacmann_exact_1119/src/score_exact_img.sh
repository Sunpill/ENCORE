#!/bin/bash
# Image workloads: score the exact-delivery PACMANN rankings with the Wiki6M and AToMiC scorers, in new folders that
# reuse the earlier cross-encoder caches read-only (symlinks). The private rankings are scored again as a control.
# Runs after the text scoring, on the same GPU, one worker.
R=/encore/runs
J=$R/pacmann_exact_1119
C=$R/seeds_pacimg_1103
IMG=$R/imgquery_infoseek_1103
D=/encore/scratch/atomic_run
A=/encore/scratch/pacmann_exact/atomic_view
L=$J/logs
GPU=GPU-044b7ef2-7bca-5f9f-f195-1fe391e7c57b
IPY=$IMG/venv/bin/python
export CUDA_DEVICE_ORDER=PCI_BUS_ID HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=/encore/base/hf_cache
log() { echo "[$(date '+%F %T')] $*" >> $L/score.log; }
log "image scoring: launch pid $$"
until [ -f $J/quality/TEXT_DONE ]; do sleep 30; done

if [ ! -f $J/quality/wiki6m.ok ] && [ -f $J/out/wiki6m.ok ]; then
  O=$J/quality/wiki6m
  mkdir -p $O
  for f in $C/imgquery/quality/ce_*.json; do ln -sfn $f $O/ce_seeds_$(basename $f | sed 's/^ce_//'); done
  arms=""
  for s in 1 2 3; do arms="$arms exact_s$s=$J/out/wiki6m/s$s/rankings.txt priv_s$s=$C/imgquery/pacmann_runs/pac192_s$s/rankings.txt"; done
  log "start wiki6m"
  if $IPY -u $C/src/score_rank_img.py todo $O $arms > $L/score_wiki6m_todo.log 2>&1 < /dev/null \
     && CUDA_VISIBLE_DEVICES=$GPU $IPY -u $C/src/score_rank_img.py ce $O 0 1 > $L/score_wiki6m_ce.log 2>&1 < /dev/null \
     && $IPY -u $C/src/score_rank_img.py metrics $O $arms > $L/score_wiki6m.log 2>&1 < /dev/null; then
    touch $J/quality/wiki6m.ok; log "ok wiki6m"
  else
    log "FAIL wiki6m"
  fi
fi

if [ ! -f $J/quality/atomic.ok ] && [ -f $J/out/atomic.ok ]; then
  rm -rf $A
  mkdir -p $A/ce $A/results $A/logs
  for x in corpus qsets builds emb; do ln -sfn $D/$x $A/$x; done
  for f in $D/ce/ce_*.json; do ln -sfn $f $A/ce/ce_prev_$(basename $f | sed 's/^ce_//'); done
  arms=""
  for s in 1 2 3; do arms="$arms exact_s$s=$J/out/atomic/s$s/rankings.txt priv_s$s=$D/pacmann/runs/pac192_s$s/rankings.txt"; done
  log "start atomic"
  if ATOMIC_DIR=$A $IPY -u $D/src/score_atomic.py todo $arms > $L/score_atomic_todo.log 2>&1 < /dev/null \
     && ATOMIC_DIR=$A CUDA_VISIBLE_DEVICES=$GPU $IPY -u $D/src/score_atomic.py ce 0 1 > $L/score_atomic_ce.log 2>&1 < /dev/null \
     && ATOMIC_DIR=$A $IPY -u $D/src/score_atomic.py metrics $arms > $L/score_atomic.log 2>&1 < /dev/null; then
    mkdir -p $J/quality/atomic
    cp $A/results/* $J/quality/atomic/ 2>/dev/null
    touch $J/quality/atomic.ok; log "ok atomic"
  else
    log "FAIL atomic"
  fi
fi
touch $J/quality/IMG_DONE
log "IMG_DONE"
