#!/bin/bash
# Ettin 400M over every system's top 32 (same arms, inputs and checks as the 150M pass).
C=/encore/runs/index_download_1104
cd $C
G=GPU-4ed2b07d-8b87-040c-7d41-069f56a7e760
PY=/encore/base/micromamba/envs/ce_eval/bin/python
for ds in nq hotpotqa msmarco fever climate-fever dbpedia; do
  CUDA_VISIBLE_DEVICES=$G $PY -u src/ce_bigger.py $ds $C/results 400m > logs/${ds}_ce400.log 2>&1
  echo "$ds ce400 exit $?" >> logs/CE400
done
echo ALLDONE >> logs/CE400
