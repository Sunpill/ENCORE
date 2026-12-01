#!/bin/bash
# BM25 tf index for every text corpus, one at a time (96 analyzer workers each).
C=/encore/runs/pillar_cmp_1104
cd $C
PY=/encore/base/micromamba/envs/ce_eval/bin/python
for ds in nq hotpotqa msmarco fever climate-fever dbpedia; do
  [ -f index/$ds/INDEX.json ] || $PY -u src/pl_index.py $ds $C/index/$ds 96 > logs/index_$ds.log 2>&1
  echo "$ds index exit $? $(date +%T)" >> logs/STATUS
done
echo INDEX_DONE >> logs/STATUS
