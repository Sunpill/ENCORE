#!/bin/bash
# Finish every corpus after the first parallel pass: candidates on separate cores, then GPU stages one at a time.
C=/encore/runs/index_download_1104
cd $C
G=GPU-4ed2b07d-8b87-040c-7d41-069f56a7e760
PY=/encore/base/micromamba/envs/ce_eval/bin/python
PL=/encore/base/micromamba/envs/encbench/bin/python
while pgrep -u "$USER" -f 'src/[i]ndex_scan.py' > /dev/null; do sleep 30; done
c=36
for ds in hotpotqa msmarco fever climate-fever dbpedia; do
  if [ ! -f results/$ds/COURIER_CANDS.json ]; then
    SCAN_CPUS=$c-$((c+3)) $PY -u src/courier_cands.py $ds $C/results > logs/${ds}_courier.log 2>&1 &
  fi
  c=$((c+4))
done
wait
for ds in nq hotpotqa msmarco fever climate-fever dbpedia; do
  [ -f results/$ds/INDEX_SCAN.json ] || CUDA_VISIBLE_DEVICES=$G SCAN_CPUS=24-27 $PY -u src/index_scan.py $ds $C/results > logs/${ds}_scan2.log 2>&1
  [ -f results/$ds/LI_RERANK.json ] || CUDA_VISIBLE_DEVICES=$G $PL -u src/li_rerank.py $ds $C/results > logs/${ds}_li2.log 2>&1
  s=$([ -f results/$ds/INDEX_SCAN.json ] && echo ok || echo MISSING)
  k=$([ -f results/$ds/COURIER_CANDS.json ] && echo ok || echo MISSING)
  l=$([ -f results/$ds/LI_RERANK.json ] && echo ok || echo MISSING)
  echo "$ds scan=$s courier=$k li=$l" >> logs/FINAL
done
echo ALLDONE >> logs/FINAL
