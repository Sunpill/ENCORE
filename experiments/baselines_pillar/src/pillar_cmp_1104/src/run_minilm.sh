#!/bin/bash
# Released-PILLAR path per corpus: MiniLM-L6-v3 PCA-192 vectors and k-means (GPU), then candidate pools (CPU, after the
# DenseOn pass of that corpus), then CE scoring on the same GPU.
C=/encore/runs/pillar_cmp_1104
cd $C
PY=/encore/base/micromamba/envs/ce_eval/bin/python
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 BUILD_CPUS=64-67
declare -A GPU=( [nq]=GPU-c31444b5-df45-f5d6-341c-a3a2ba21c625 [hotpotqa]=GPU-83e09a0c-9f4d-4c2c-e224-c56893d4796e
                 [msmarco]=GPU-5f7b28a5-501a-06c6-f0c2-8deef48d2abe [fever]=GPU-224a38c7-fbb9-b46a-e2a0-1ecc8926c528
                 [climate-fever]=GPU-4ed2b07d-8b87-040c-7d41-069f56a7e760 [dbpedia]=GPU-c31444b5-df45-f5d6-341c-a3a2ba21c625 )
one() {
  ds=$1; g=${GPU[$ds]}
  if [ ! -f work/$ds/minilm/MINILM.json ]; then
    CUDA_VISIBLE_DEVICES=$g $PY -u src/pl_minilm.py $ds $C/work/$ds/minilm > logs/minilm_$ds.log 2>&1
    echo "$ds minilm exit $? $(date +%T)" >> logs/STATUS
  fi
  until [ -f work/$ds/CANDIDATES.json ]; do grep -q "$ds cands exit [^0]" logs/STATUS && break; sleep 30; done
  [ -f work/$ds/CANDIDATES_minilm.json ] || $PY -u src/pl_run.py $ds $C/index/$ds $C/work/$ds minilm > logs/cands_minilm_$ds.log 2>&1
  echo "$ds cands_minilm exit $? $(date +%T)" >> logs/STATUS
  CUDA_VISIBLE_DEVICES=$g $PY -u src/pl_score.py $ds $C/work $C/results minilm > logs/score_minilm_$ds.log 2>&1
  echo "$ds score_minilm exit $? $(date +%T)" >> logs/STATUS
}
( one nq; one dbpedia ) &
one hotpotqa & one msmarco & one fever & one climate-fever &
wait
echo MINILM_DONE >> logs/STATUS
