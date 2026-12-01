#!/bin/bash
# PILLAR candidate pools for every text corpus, six processes in parallel (8 BLAS threads each).
C=/encore/runs/pillar_cmp_1104
cd $C
PY=/encore/base/micromamba/envs/ce_eval/bin/python
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
for ds in nq hotpotqa msmarco fever climate-fever dbpedia; do
  ( [ -f work/$ds/CANDIDATES.json ] || $PY -u src/pl_run.py $ds $C/index/$ds $C/work/$ds > logs/cands_$ds.log 2>&1; echo "$ds cands exit $? $(date +%T)" >> logs/STATUS ) &
done
wait
echo CANDS_DONE >> logs/STATUS
