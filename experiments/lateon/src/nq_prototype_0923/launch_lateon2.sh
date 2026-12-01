#!/bin/bash
# Regenerate the four chunks the incremental indexer deleted, then build the index in one pass.
set -u
BASE=/encore/runs/misc_0923
P=/encore/base/micromamba/envs/encbench/bin/python
export HF_HOME=/encore/base/hf_cache
export CUDA_DEVICE_ORDER=PCI_BUS_ID
cd "$BASE"

rm -rf lateon/nq_b2_sharded
CUDA_VISIBLE_DEVICES=5 nohup "$P" -u lateon_encode_shard.py nq lateon/nq_chunks \
  --shard 0 --shards 1 --limit 100000 > lateon/enc_refill.log 2>&1 &
echo "refill pid $!"

CUDA_VISIBLE_DEVICES=0 nohup "$P" -u lateon_index_once.py nq lateon/nq_chunks lateon/nq_b2_sharded \
  --chunk-count 108 --batches 3 --nbits 2 > lateon/index_once.log 2>&1 &
echo "indexer pid $!"
