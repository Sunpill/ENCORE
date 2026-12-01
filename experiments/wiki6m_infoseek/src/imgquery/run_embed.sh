#!/bin/bash
D=/encore/runs/imgquery_infoseek_1103
cd $D
export HF_HOME=/encore/base/hf_cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=4 CUDA_DEVICE_ORDER=PCI_BUS_ID
G=(GPU-044b7ef2-7bca-5f9f-f195-1fe391e7c57b GPU-83e09a0c-9f4d-4c2c-e224-c56893d4796e GPU-2e66e161-cfbb-9bba-06d6-f272f37dbc68 GPU-5f7b28a5-501a-06c6-f0c2-8deef48d2abe GPU-224a38c7-fbb9-b46a-e2a0-1ecc8926c528 GPU-4ed2b07d-8b87-040c-7d41-069f56a7e760)
for k in 0 1 2 3 4 5; do
  c0=$((100 + 4*k)); CUDA_VISIBLE_DEVICES=${G[$k]} taskset -c $c0-$((c0+3)) venv/bin/python -u src/embed_corpus.py raw/Wiki6M_ver_1_0.jsonl.gz $k 6 emb > logs/embed_$k.log 2>&1 &
done
wait
echo EMBED_ALL_EXITED
