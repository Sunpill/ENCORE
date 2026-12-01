#!/bin/bash
cd /encore/runs/index_download_1104
cpus=$1; shift
G=GPU-4ed2b07d-8b87-040c-7d41-069f56a7e760
for ds in "$@"; do
  CUDA_VISIBLE_DEVICES=$G SCAN_CPUS=$cpus /encore/base/micromamba/envs/ce_eval/bin/python -u src/index_scan.py $ds /encore/runs/index_download_1104/results > logs/${ds}_scan.log 2>&1 || { echo "$ds scan FAILED" >> logs/STATUS; continue; }
  CUDA_VISIBLE_DEVICES=$G /encore/base/micromamba/envs/encbench/bin/python -u src/li_rerank.py $ds /encore/runs/index_download_1104/results > logs/${ds}_li.log 2>&1 || { echo "$ds li FAILED" >> logs/STATUS; continue; }
  echo "$ds done $(date)" >> logs/STATUS
done
