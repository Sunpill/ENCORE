#!/bin/bash
# Score each corpus as soon as its candidates exist, on its GPU (0, 2, 5, 6, 7; 1 and 3 belong to others), alongside
# the MiniLM pass on that GPU (48 GB each, both fit).
C=/encore/runs/pillar_cmp_1104
cd $C
PY=/encore/base/micromamba/envs/ce_eval/bin/python
declare -A GPU=( [nq]=GPU-c31444b5-df45-f5d6-341c-a3a2ba21c625 [hotpotqa]=GPU-83e09a0c-9f4d-4c2c-e224-c56893d4796e
                 [msmarco]=GPU-5f7b28a5-501a-06c6-f0c2-8deef48d2abe [fever]=GPU-224a38c7-fbb9-b46a-e2a0-1ecc8926c528
                 [climate-fever]=GPU-4ed2b07d-8b87-040c-7d41-069f56a7e760 [dbpedia]=GPU-c31444b5-df45-f5d6-341c-a3a2ba21c625 )
score() {
  ds=$1; g=${GPU[$ds]}
  [ -f results/${ds}_PILLAR_QUALITY.json ] && return
  until [ -f work/$ds/CANDIDATES.json ]; do grep -q "$ds cands exit [^0]" logs/STATUS && return; sleep 30; done
  CUDA_VISIBLE_DEVICES=$g $PY -u src/pl_score.py $ds $C/work $C/results > logs/score_$ds.log 2>&1
  echo "$ds score exit $? $(date +%T)" >> logs/STATUS
}
( score nq; score dbpedia ) &
score hotpotqa & score msmarco & score fever & score climate-fever &
wait
echo SCORE_DONE >> logs/STATUS
