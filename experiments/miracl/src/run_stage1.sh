#!/bin/bash
# MIRACL-en stage 1: convert -> FP32 DenseOn encode (one worker per GPU in GPUS) -> PCA prepare. Each step skips when its
# marker exists, so a restart (start.sh) resumes; encode resumes per 25,000-row chunk, and add_worker.sh can add a GPU.
set -eu
ROOT=/encore/archive/miracl
PY=/encore/base/micromamba/envs/encbench/bin/python
GPUS="${GPUS:-0}"
cd $ROOT
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

while [ ! -e DOWNLOAD_DONE ]; do sleep 30; done
[ -e data/CONVERT.json ] || taskset -c 40-43 python3 -u src/convert.py $ROOT > logs/convert.log 2>&1

# GPUs are named by nvidia-smi index and passed to CUDA by UUID, since the dead GPU 4 can shift CUDA's own numbering
uuid() { nvidia-smi --query-gpu=index,uuid --format=csv,noheader | awk -F', ' -v i="$1" '$1 == i {print $2}'; }
done_chunks() { ls emb | grep -c '^emb_.*\.ok$' || true; }
if [ "$(done_chunks)" -lt 1316 ]; then
  pids=()
  for g in $GPUS; do
    u=$(uuid $g)
    CUDA_VISIBLE_DEVICES=$u EXPECT_GPU_UUID=$u taskset -c $((40 + 4 * g))-$((43 + 4 * g)) $PY -u src/encode.py $ROOT gpu$g >> logs/encode_gpu$g.log 2>&1 &
    pids+=($!)
  done
  for p in "${pids[@]}"; do wait $p; done
  # workers added later by add_worker.sh may still hold chunks
  while [ "$(done_chunks)" -lt 1316 ] && pgrep -u "$USER" -f "src/encode.py $ROOT" > /dev/null; do sleep 60; done
  [ "$(done_chunks)" -eq 1316 ] || { echo "encode incomplete: $(done_chunks)/1316, restart with start.sh"; exit 1; }
fi

[ -e prepared/PREPARED.json ] || CUDA_VISIBLE_DEVICES=$(uuid ${GPUS%% *}) taskset -c 40-43 $PY -u src/prepare.py $ROOT > logs/prepare.log 2>&1
date > STAGE1_DONE
