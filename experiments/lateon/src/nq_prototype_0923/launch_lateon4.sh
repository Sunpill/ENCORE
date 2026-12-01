#!/bin/bash
# Third indexing attempt. Six passes was not the problem: pylate keeps the growing index on the
# GPU between adds, so by 1.35M documents the process held 40.6 GiB and the next batch had no room.
# low_memory=True keeps index tensors on CPU and moves them to the GPU only when needed.
set -u
BASE=/encore/runs/misc_0923
P=/encore/base/micromamba/envs/encbench/bin/python
export HF_HOME=/encore/base/hf_cache
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$BASE"

rm -rf lateon/nq_b2_sharded
CUDA_VISIBLE_DEVICES=1 nohup "$P" -u lateon_index_once.py nq lateon/nq_chunks lateon/nq_b2_sharded \
  --chunk-count 108 --batches 6 --nbits 2 --low-memory > lateon/index_lowmem.log 2>&1 &
echo "indexer pid $!"
