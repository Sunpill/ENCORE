#!/bin/bash
# Sharded build. Growing one PLAID index past ~1.35M documents runs out of GPU memory even with
# low_memory=True, because the update path brings the existing index back onto the device.
# Six independent shards of 450k documents, each built by its own create call in its own process,
# on its own GPU. Retrieval later queries all six and merges by MaxSim score.
set -u
BASE=/encore/runs/misc_0923
P=/encore/base/micromamba/envs/encbench/bin/python
export HF_HOME=/encore/base/hf_cache
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$BASE"

rm -rf lateon/nq_b2_sharded lateon/nq_b2_shards
mkdir -p lateon/nq_b2_shards

GPUS=(1 2 3 5 6 7)
for s in 0 1 2 3 4 5; do
  CUDA_VISIBLE_DEVICES=${GPUS[$s]} nohup "$P" -u lateon_index_shards.py build nq lateon/nq_chunks \
    lateon/nq_b2_shards --chunk-count 108 --shards 6 --shard "$s" --nbits 2 \
    > "lateon/shard_$s.log" 2>&1 &
  echo "shard $s on gpu ${GPUS[$s]} pid $!"
done
