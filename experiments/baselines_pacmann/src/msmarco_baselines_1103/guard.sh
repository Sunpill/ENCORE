#!/bin/bash
# Stops this job (only processes whose command line names this job directory) if /encore free space drops below 25 GiB.
J=/encore/runs/msmarco_baselines_1103
while [ ! -f $J/ALL_DONE ]; do
  free=$(df -k --output=avail /encore | tail -1)
  if [ $free -lt $((25*1024*1024)) ]; then
    echo "[$(date '+%F %T')] free $free kB < 25 GiB: stopping job" >> $J/logs/guard.log
    pkill -f "$J/run.sh"; pkill -f "msmarco_baselines_1103/(inputs|src|pacmann|tiptoe)"; touch $J/STOPPED_DISK; exit 1
  fi
  sleep 30
done
