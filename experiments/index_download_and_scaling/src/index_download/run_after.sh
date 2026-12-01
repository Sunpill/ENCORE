#!/bin/bash
cd /encore/runs/index_download_1104
G=GPU-4ed2b07d-8b87-040c-7d41-069f56a7e760
for ds in nq hotpotqa msmarco fever climate-fever dbpedia; do
  while [ ! -f results/$ds/INDEX_SCAN.json ]; do grep -q "$ds scan FAILED" logs/STATUS && break; sleep 30; done
  [ -f results/$ds/INDEX_SCAN.json ] || continue
  SCAN_CPUS=36-39 /encore/base/micromamba/envs/ce_eval/bin/python -u src/courier_cands.py $ds /encore/runs/index_download_1104/results > logs/${ds}_courier.log 2>&1 || { echo "$ds courier FAILED" >> logs/STATUS2; continue; }
  CUDA_VISIBLE_DEVICES=$G /encore/base/micromamba/envs/encbench/bin/python -u src/li_rerank.py $ds /encore/runs/index_download_1104/results > logs/${ds}_li.log 2>&1 || { echo "$ds li FAILED" >> logs/STATUS2; continue; }
  echo "$ds li done $(date)" >> logs/STATUS2
done
