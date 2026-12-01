#!/bin/bash
cd /encore/runs/index_download_1104
for ds in "$@"; do
  CUDA_VISIBLE_DEVICES=7 SCAN_CPUS=24-27 /encore/base/micromamba/envs/ce_eval/bin/python -u src/index_scan.py $ds /encore/runs/index_download_1104/results > logs/${ds}_scan.log 2>&1 || { echo "$ds scan FAILED" >> logs/STATUS; continue; }
  CUDA_VISIBLE_DEVICES=7 /encore/base/micromamba/envs/encbench/bin/python -u src/li_rerank.py $ds /encore/runs/index_download_1104/results > logs/${ds}_li.log 2>&1 || { echo "$ds li FAILED" >> logs/STATUS; continue; }
  echo "$ds done $(date)" >> logs/STATUS
done
