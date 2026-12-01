#!/bin/bash
# Tree database row counts per corpus: DenseOn orders first, then the MiniLM orders once that corpus's MiniLM pass is done.
C=/encore/runs/pillar_cmp_1104
cd $C
PY=/encore/base/micromamba/envs/ce_eval/bin/python
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
counts() {
  ds=$1
  $PY -u src/pl_cost_counts.py $ds $C/index/$ds $C/work/$ds > logs/counts_$ds.log 2>&1
  echo "$ds counts exit $? $(date +%T)" >> logs/STATUS
  until [ -f work/$ds/minilm/MINILM.json ]; do grep -q "$ds minilm exit [^0]" logs/STATUS && return; sleep 30; done
  $PY -u src/pl_cost_counts.py $ds $C/index/$ds $C/work/$ds minilm > logs/counts_minilm_$ds.log 2>&1
  echo "$ds counts_minilm exit $? $(date +%T)" >> logs/STATUS
}
for ds in nq hotpotqa msmarco fever climate-fever dbpedia; do counts $ds & done
wait
echo COUNTS_DONE >> logs/STATUS
