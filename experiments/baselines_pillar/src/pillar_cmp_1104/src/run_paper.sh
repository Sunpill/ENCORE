#!/bin/bash
# PILLAR at its paper settings with our encoder, on all six corpora: DenseOn PCA-192, Bin over the bluge-analyzed index,
# Tree over our Lucene-analyzed index (same clustered orders as denseon), then own and CE scores per part.
C=/encore/runs/pillar_cmp_1104
cd $C
PY=/encore/base/micromamba/envs/ce_eval/bin/python
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
declare -A GPU=( [nq]=GPU-c31444b5-df45-f5d6-341c-a3a2ba21c625 [hotpotqa]=GPU-83e09a0c-9f4d-4c2c-e224-c56893d4796e
                 [msmarco]=GPU-5f7b28a5-501a-06c6-f0c2-8deef48d2abe [fever]=GPU-224a38c7-fbb9-b46a-e2a0-1ecc8926c528
                 [climate-fever]=GPU-4ed2b07d-8b87-040c-7d41-069f56a7e760 [dbpedia]=GPU-c31444b5-df45-f5d6-341c-a3a2ba21c625 )
step() {  # $1 = label, rest = command; logs and records its exit status
  label=$1; shift
  "$@" > logs/paper_$label.log 2>&1
  rc=$?
  echo "$label exit $rc $(date +%T)" >> logs/STATUS
  return $rc
}
paper() {
  ds=$1; g=${GPU[$ds]}
  step ${ds}_pca192 $PY -u src/pl_pca192.py $ds $C/work/$ds/denseon192 || return
  step ${ds}_index_bluge $PY -u src/pl_index.py $ds $C/index_bluge/$ds 12 bluge || return
  step ${ds}_cands_bin $PY -u src/pl_run.py $ds $C/index_bluge/$ds $C/work/$ds denseon192 bin &
  step ${ds}_cands_tree $PY -u src/pl_run.py $ds $C/index/$ds $C/work/$ds denseon192 tree &
  wait
  for part in bin tree; do
    [ -f work/$ds/CANDIDATES_denseon192_$part.json ] && \
      CUDA_VISIBLE_DEVICES=$g step ${ds}_score_$part $PY -u src/pl_score.py $ds $C/work $C/results denseon192 $part
  done
}
for ds in nq hotpotqa msmarco fever climate-fever dbpedia; do paper $ds & done
wait
echo PAPER_DONE >> logs/STATUS
