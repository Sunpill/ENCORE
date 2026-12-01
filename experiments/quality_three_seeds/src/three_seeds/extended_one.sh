#!/bin/bash
# Extended-scope cross-encoder scoring for one corpus, after its core chains are done.
# usage: extended_one.sh DATASET MARKER[,MARKER...] TAG [TAG ...]
set -u
R=/encore/runs/quality_seeds_0930
CE=/encore/base/micromamba/envs/ce_eval/bin/python
GPU=GPU-4ed2b07d-8b87-040c-7d41-069f56a7e760
ds=$1; markers=$2; shift 2
export PYTHONDONTWRITEBYTECODE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=4
cd "$R" || exit 10
for m in ${markers//,/ }; do
  while [ ! -e "$m" ]; do sleep 15; done
done
echo "extended $ds $* start $(date +%FT%T)"
CUDA_VISIBLE_DEVICES=$GPU flock "work/locks/score_${ds}.lock" "$CE" -u src/score_seed.py "$ds" extended results/cells "$@" || exit 13
echo "extended $ds done $(date +%FT%T)"
touch "work/chains/${ds}__extended.done"
