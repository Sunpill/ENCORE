#!/bin/bash
# Full NQ LateOn: five encoder shards on GPUs 1,2,3,5,6 feeding one PLAID indexer on GPU 7.
set -u
BASE=/encore/runs/misc_0923
P=/encore/base/micromamba/envs/encbench/bin/python
export HF_HOME=/encore/base/hf_cache
cd "$BASE"

pkill -f "lateon_index.py nq lateon/nq_b2" || true
sleep 3
rm -rf lateon/nq_b2 lateon/nq_b2.log lateon/nq_probe20k lateon/probe_shard lateon/probe_index
rm -rf lateon/nq_chunks lateon/nq_b2_sharded
mkdir -p lateon/nq_chunks

GPUS=(1 2 3 5 6)
for i in 0 1 2 3 4; do
  CUDA_VISIBLE_DEVICES=${GPUS[$i]} nohup "$P" -u lateon_encode_shard.py nq lateon/nq_chunks \
    --shard "$i" --shards 5 > "lateon/enc_s$i.log" 2>&1 &
  echo "shard $i on gpu ${GPUS[$i]} pid $!"
done
sleep 5
CUDA_VISIBLE_DEVICES=7 nohup "$P" -u lateon_build_index.py nq lateon/nq_chunks lateon/nq_b2_sharded \
  --chunk-count 108 --shards 5 --nbits 2 > lateon/index_b2.log 2>&1 &
echo "indexer pid $!"
