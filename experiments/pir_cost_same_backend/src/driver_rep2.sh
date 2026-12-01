#!/bin/bash
# Repeat passes of selected shapes: same harness as driver.sh, separate plan (SHAPES_PLAN_rep2.json) and output folder.
J=/encore/runs/inspire_swap_1119
PY=/encore/base/micromamba/envs/ce_eval/bin/python
L=$J/logs_rep2
echo "[$(date "+%F %T")] launch pid $$ | $(uptime | sed "s/.*load/load/")" >> $L/driver.log
export RLIMIT_AS_GB=200 START_TIMEOUT_S=14400
for name in $($PY -c "import json; print(*[s[\"name\"] for s in json.load(open(\"$J/src/SHAPES_PLAN_rep2.json\"))])"); do
  [ -f $J/out_rep2/$name.ok ] && continue
  echo "[$(date "+%F %T")] start $name | $(uptime | sed "s/.*load/load/")" >> $L/driver.log
  if $PY $J/src/shape_cpu.py $J/src/SHAPES_PLAN_rep2.json $J/out_rep2 $name >> $L/$name.log 2>&1; then
    echo "[$(date "+%F %T")] ok $name" >> $L/driver.log
  else
    touch $J/out_rep2/$name.fail
    echo "[$(date "+%F %T")] FAIL $name" >> $L/driver.log
  fi
done
touch $J/out_rep2/ALL_DONE
echo "[$(date "+%F %T")] ALL_DONE" >> $L/driver.log
