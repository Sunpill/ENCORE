#!/bin/bash
# Rebuild the LateOn index in six smaller add passes. The three-pass run put 900k documents'
# token embeddings on the GPU at once (41.9 GiB) and ran out of memory on the second pass,
# once the index itself was holding a few GiB. All 108 chunks are already on disk.
set -u
BASE=/encore/runs/misc_0923
P=/encore/base/micromamba/envs/encbench/bin/python
export HF_HOME=/encore/base/hf_cache
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$BASE"

rm -rf lateon/nq_b2_sharded
CUDA_VISIBLE_DEVICES=1 nohup "$P" -u lateon_index_once.py nq lateon/nq_chunks lateon/nq_b2_sharded \
  --chunk-count 108 --batches 6 --nbits 2 > lateon/index_once6.log 2>&1 &
echo "indexer pid $!"
