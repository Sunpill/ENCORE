#!/bin/bash
# Start or resume the exact-delivery PACMANN runs detached from the terminal (survives a dropped VPN/ssh). Does nothing
# while the previous launch still has live processes. Failed workloads are retried on the next start.
J=/encore/runs/pacmann_exact_1119
L=$J/logs
mkdir -p $L $J/out
P=$(grep -o 'launch pid [0-9]*' $L/driver.log 2>/dev/null | tail -1 | awk '{print $3}')
if [ -n "$P" ]; then
  live=$(ps -e -o sid= | awk -v p=$P '$1 == p' | wc -l)
  [ $live -gt 0 ] && { echo "already running: session $P, $live processes (stop: kill -TERM -- -$P)"; exit 0; }
fi
[ -f $J/out/ALL_DONE ] && [ -z "$(ls $J/out/*.fail 2>/dev/null)" ] && { echo "finished: $J/out/ALL_DONE"; exit 0; }
rm -f $J/out/*.fail $J/out/ALL_DONE
cd $J
nohup setsid bash $J/src/run_exact.sh >> $J/logs/driver.out 2>&1 < /dev/null &   # a plain command, not a list
sleep 3
tail -2 $L/driver.log
