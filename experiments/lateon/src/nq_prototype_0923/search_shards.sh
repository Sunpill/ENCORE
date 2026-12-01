#!/bin/bash
set -u
cd /encore/runs/misc_0923
export HF_HOME=/encore/base/hf_cache
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
P=/encore/base/micromamba/envs/encbench/bin/python
CUDA_VISIBLE_DEVICES=1 nohup "$P" -u lateon_index_shards.py search nq lateon/nq_chunks lateon/nq_b2_shards --chunk-count 108 --shards 6 --nbits 2 --k-shard 100 > lateon/search_shards.log 2>&1 &
echo "search pid $!"
