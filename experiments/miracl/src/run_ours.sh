#!/bin/bash
# MIRACL-en COURIER rows after stage 1: the 400 train queries that choose p, three builds at L, then the cross-encoder and
# the metrics. Each step skips when done, so a restart resumes. usage: L=16384 GPU=0 setsid nohup bash src/run_ours.sh &
set -eu
ROOT=/encore/archive/miracl
PY=/encore/base/micromamba/envs/encbench/bin/python
CE=/encore/base/micromamba/envs/ce_eval/bin/python
L=${L:-16384}
G=${GPU:-0}
cd $ROOT
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export CUDA_VISIBLE_DEVICES=$(nvidia-smi --query-gpu=index,uuid --format=csv,noheader | awk -F', ' -v i=$G '$1 == i {print $2}')
log() { echo "[$(date '+%F %T')] $*" >> logs/ours_driver.log; }

while [ ! -e STAGE1_DONE ]; do sleep 60; done
log "start L=$L GPU=$G ($CUDA_VISIBLE_DEVICES)"
[ -e prepared/train/TRAIN.json ] || taskset -c 40-43 $PY -u src/train_queries.py $ROOT > logs/train_queries.log 2>&1
for s in 1 2 3; do
  [ -e builds/L$L/s$s/BUILD.json ] && continue
  log "build L$L s$s"
  BUILD_CPUS=40-43 taskset -c 40-43 $PY -u src/build.py $ROOT $L $s >> logs/build_L${L}_s$s.log 2>&1
done
log "score L$L"
taskset -c 40-43 $CE -u src/score.py $ROOT $L > logs/score_L$L.log 2>&1
log "done"
date > OURS_L${L}_DONE
