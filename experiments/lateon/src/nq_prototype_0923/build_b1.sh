#!/bin/bash
# One-bit LateOn index, six shards built one at a time. Running six at once made each spawn 192
# threads on 128 cores and one of them stalled for 35 minutes; alone, a shard takes about 75 s.
set -u
cd /encore/runs/misc_0923
export HF_HOME=/encore/base/hf_cache
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
P=/encore/base/micromamba/envs/encbench/bin/python
rm -rf lateon/nq_b1_shards
for s in 0 1 2 3 4 5; do
  CUDA_VISIBLE_DEVICES=1 "$P" -u lateon_index_shards.py build nq lateon/nq_chunks \
    lateon/nq_b1_shards --chunk-count 108 --shards 6 --shard "$s" --nbits 1 >> lateon/b1_build.log 2>&1
  echo "shard $s done: $(df -h /encore | tail -1 | awk "{print \$4}") free"
done
CUDA_VISIBLE_DEVICES=1 "$P" -u lateon_index_shards.py search nq lateon/nq_chunks \
  lateon/nq_b1_shards --chunk-count 108 --shards 6 --nbits 1 --k-shard 100 >> lateon/b1_search.log 2>&1
echo "search done"
