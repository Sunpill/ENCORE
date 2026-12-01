#!/bin/bash
# One corpus's Tree candidates with one process per clustered order, merged into CANDIDATES_denseon192_tree.json, then scored.
C=/encore/runs/pillar_cmp_1104
cd $C
PY=/encore/base/micromamba/envs/ce_eval/bin/python
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
ds=$1; g=$2
for tag in pub_s1 leg_s2 leg_s3; do
  $PY -u src/pl_run.py $ds $C/index/$ds $C/work/$ds denseon192 tree $tag > logs/paper_${ds}_cands_tree_$tag.log 2>&1 &
done
wait
$PY - $ds <<'PYEOF'
import json, sys
ds = sys.argv[1]
w = f'work/{ds}'
parts = [json.load(open(f'{w}/CANDIDATES_denseon192_tree_{t}.json')) for t in ('pub_s1', 'leg_s2', 'leg_s3')]
merged = dict(parts[0], variants={k: v for p in parts for k, v in p['variants'].items()})
assert len(merged['variants']) == 30, len(merged['variants'])
json.dump(merged, open(f'{w}/CANDIDATES_denseon192_tree.json', 'w'))
PYEOF
echo "${ds}_cands_tree_split exit $? $(date +%T)" >> logs/STATUS
CUDA_VISIBLE_DEVICES=$g $PY -u src/pl_score.py $ds $C/work $C/results denseon192 tree > logs/paper_${ds}_score_tree.log 2>&1
echo "${ds}_score_tree exit $? $(date +%T)" >> logs/STATUS
