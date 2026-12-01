#!/bin/bash
# Add one encode worker on GPU G to a running stage 1 (it takes chunks nobody holds); SUFFIX names a second worker on
# the same GPU. usage: src/add_worker.sh G [SUFFIX]
set -eu
ROOT=/encore/archive/miracl
PY=/encore/base/micromamba/envs/encbench/bin/python
g=$1
w=gpu$g${2:-}
cd $ROOT
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
u=$(nvidia-smi --query-gpu=index,uuid --format=csv,noheader | awk -F', ' -v i="$g" '$1 == i {print $2}')
CUDA_VISIBLE_DEVICES=$u EXPECT_GPU_UUID=$u setsid nohup taskset -c $((40 + 4 * g))-$((43 + 4 * g)) $PY -u src/encode.py $ROOT $w >> logs/encode_$w.log 2>&1 < /dev/null &
echo "worker $w pid $!"
