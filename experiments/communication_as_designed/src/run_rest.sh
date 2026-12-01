#!/bin/bash
cd /encore/runs/comm_allcorpora_1103
c=32; pids=""
for ds in hotpotqa msmarco fever climate-fever wiki6m; do
  ONLY_TEXT=1 SERVER_CPUS=$c-$((c+3)) CLIENT_CPUS=$((c+4))-$((c+7)) /encore/base/micromamba/envs/ce_eval/bin/python -u src/measure_shapes.py /encore/runs/comm_allcorpora_1103/out $ds > logs/text_$ds.log 2>&1 & pids="$pids $!"; c=$((c+8))
done
wait $pids; echo "text done $(date)" >> logs/launch.txt
for ds in fever hotpotqa climate-fever wiki6m msmarco; do
  RLIMIT_AS_GB=240 START_TIMEOUT_S=10800 SERVER_CPUS=32-47 CLIENT_CPUS=48-51 /encore/base/micromamba/envs/ce_eval/bin/python -u src/measure_shapes.py /encore/runs/comm_allcorpora_1103/out $ds > logs/saq2_$ds.log 2>&1
  echo "$ds saq2 exit $? $(date)" >> logs/launch.txt
done
