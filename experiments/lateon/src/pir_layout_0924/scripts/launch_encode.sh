#!/bin/bash
# Launch the LateOn shard encoders. Cards are named by UUID, never by index: GPU 4 is unhealthy and
# CUDA omits it when enumerating, so CUDA device N != nvidia-smi index N for N >= 4.
# nvidia-smi index -> UUID (verified 2026-09-24 12:28 KST):
#   1 GPU-044b7ef2-7bca-5f9f-f195-1fe391e7c57b
#   2 GPU-83e09a0c-9f4d-4c2c-e224-c56893d4796e
#   3 GPU-2e66e161-cfbb-9bba-06d6-f272f37dbc68
#   5 GPU-5f7b28a5-501a-06c6-f0c2-8deef48d2abe
#   6 GPU-224a38c7-fbb9-b46a-e2a0-1ecc8926c528
#   7 GPU-4ed2b07d-8b87-040c-7d41-069f56a7e760   <- deliberately left for the other agent
set -eu
ROOT=/encore/runs/lateon_pir_b_0924
DATASET=${1:-nq}
CODEC=${2:-$ROOT/work/codec/codec.npz}
INDEX=$ROOT/work/index_$DATASET
PY=/encore/base/micromamba/envs/encbench/bin/python
UUIDS=(GPU-044b7ef2-7bca-5f9f-f195-1fe391e7c57b \
       GPU-83e09a0c-9f4d-4c2c-e224-c56893d4796e \
       GPU-2e66e161-cfbb-9bba-06d6-f272f37dbc68 \
       GPU-5f7b28a5-501a-06c6-f0c2-8deef48d2abe \
       GPU-224a38c7-fbb9-b46a-e2a0-1ecc8926c528)
CPUS=(64-75 76-87 88-99 100-111 112-123)
SHARDS=${#UUIDS[@]}
mkdir -p "$INDEX" "$ROOT/logs/$DATASET"
cd "$ROOT/scripts"
: > "$ROOT/logs/$DATASET/LAUNCH.txt"
for s in $(seq 0 $((SHARDS-1))); do
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=${UUIDS[$s]} \
  OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 NUMEXPR_NUM_THREADS=8 \
  TOKENIZERS_PARALLELISM=false \
  setsid nohup taskset -c "${CPUS[$s]}" "$PY" -u encode_shard.py \
      --dataset "$DATASET" --index "$INDEX" --codec "$CODEC" \
      --shard "$s" --shards "$SHARDS" --chunk-docs 8192 --min-free-gib 30 \
      > "$ROOT/logs/$DATASET/enc_$s.log" 2>&1 < /dev/null &
  echo "shard $s pid $! gpu ${UUIDS[$s]} cpus ${CPUS[$s]}" >> "$ROOT/logs/$DATASET/LAUNCH.txt"
done
sleep 1
cat "$ROOT/logs/$DATASET/LAUNCH.txt"
