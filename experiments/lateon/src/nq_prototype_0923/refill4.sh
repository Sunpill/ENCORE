#!/bin/bash
set -u
cd /encore/runs/misc_0923
export HF_HOME=/encore/base/hf_cache
export CUDA_DEVICE_ORDER=PCI_BUS_ID
P=/encore/base/micromamba/envs/encbench/bin/python
CUDA_VISIBLE_DEVICES=1 nohup "$P" -u lateon_encode_shard.py nq lateon/nq_chunks --shard 0 --shards 1 --limit 125000 > lateon/enc_refill4.log 2>&1 &
echo "refill4 pid $!"
