#!/bin/bash
# Larger cross-encoder over every system's top 32, one corpus at a time as its candidate files appear.
C=/encore/runs/index_download_1104
cd $C
G=GPU-4ed2b07d-8b87-040c-7d41-069f56a7e760
PY=/encore/base/micromamba/envs/ce_eval/bin/python
for ds in nq hotpotqa msmarco fever climate-fever dbpedia; do
  while [ ! -f results/$ds/COURIER_CANDS.json ] || [ ! -f results/$ds/INDEX_SCAN.json ]; do
    grep -q ALLDONE logs/FINAL 2>/dev/null && break
    sleep 30
  done
  if [ -f results/$ds/COURIER_CANDS.json ] && [ -f results/$ds/INDEX_SCAN.json ]; then
    CUDA_VISIBLE_DEVICES=$G $PY -u src/ce_bigger.py $ds $C/results 150m > logs/${ds}_ce150.log 2>&1
    echo "$ds ce150 exit $?" >> logs/CE150
  else
    echo "$ds ce150 SKIPPED (inputs missing)" >> logs/CE150
  fi
done
echo ALLDONE >> logs/CE150
