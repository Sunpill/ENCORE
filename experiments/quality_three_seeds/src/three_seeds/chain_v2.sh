#!/bin/bash
# One corpus, one plan: prepare (GPU 7) -> SAQ encode + search per build -> CE scoring (GPU 7) -> gate.
# usage: chain.sh DATASET PLAN SCOPE TAG [TAG ...]      e.g. chain.sh dbpedia pub core pub_s1
# Runs inside the CPU slot given by the caller (taskset). GPU is selected by UUID only.
set -u
R=/encore/runs/quality_seeds_0930
PY=/encore/base/micromamba/envs/encbench/bin/python
CE=/encore/base/micromamba/envs/ce_eval/bin/python
GPU=GPU-4ed2b07d-8b87-040c-7d41-069f56a7e760
ds=$1; plan=$2; scope=$3; shift 3
export PYTHONDONTWRITEBYTECODE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
cd "$R" || exit 10
mkdir -p work/chains work/locks results/cells results/gate
free_kb=$(df -k --output=avail /encore | tail -1)
if [ "$free_kb" -lt $((80*1024*1024)) ]; then echo "free space below the 80 GiB floor: $free_kb kB"; exit 20; fi
echo "chain $ds $plan $scope $* start $(date +%FT%T)"
CUDA_VISIBLE_DEVICES=$GPU "$PY" -u src/prepare_seed.py "work/plans/${ds}__${plan}.json" || exit 11
for tag in "$@"; do
  s=${tag##*_s}
  CUDA_VISIBLE_DEVICES= "$PY" -u src/codec_search.py "work/builds/$ds/$tag" "$s" || exit 12
done
CUDA_VISIBLE_DEVICES=$GPU flock "work/locks/score_${ds}.lock" "$CE" -u src/score_seed.py "$ds" "$scope" results/cells "$@" || exit 13
for tag in "$@"; do
  if [ "$tag" = pub_s1 ] || [ "$tag" = leg_s1 ]; then
    CUDA_VISIBLE_DEVICES= "$PY" src/gate_s1.py "$ds" "$tag" "results/cells/$ds/${ds}__${tag}__${scope}.json" "results/gate/${ds}__${tag}.json" || exit 14
  fi
done
echo "chain $ds $plan $scope $* done $(date +%FT%T)"
touch "work/chains/${ds}__${plan}__${scope}.done"
