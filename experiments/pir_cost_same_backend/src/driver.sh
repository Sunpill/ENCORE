#!/bin/bash
# One shape per process, in plan order: a shape that fails does not stop the rest, a shape with .ok is skipped.
J=/encore/runs/inspire_swap_1119
PY=/encore/base/micromamba/envs/ce_eval/bin/python
L=$J/logs
echo "[$(date '+%F %T')] launch pid $$ | $(uptime | sed 's/.*load/load/')" >> $L/driver.log
export RLIMIT_AS_GB=200 START_TIMEOUT_S=14400
for name in $($PY -c "import json; print(' '.join(s['name'] for s in json.load(open('$J/src/SHAPES_PLAN.json'))))"); do
  [ -f $J/out/$name.ok ] && continue
  echo "[$(date '+%F %T')] start $name" >> $L/driver.log
  if $PY $J/src/shape_cpu.py $J/src/SHAPES_PLAN.json $J/out $name >> $L/$name.log 2>&1; then
    echo "[$(date '+%F %T')] ok $name" >> $L/driver.log
  else
    touch $J/out/$name.fail
    echo "[$(date '+%F %T')] FAIL $name" >> $L/driver.log
  fi
done
touch $J/out/ALL_DONE
echo "[$(date '+%F %T')] ALL_DONE" >> $L/driver.log
