#!/bin/bash
# Start or resume the repeat passes detached from the terminal. Does nothing while the previous launch is alive.
J=/encore/runs/inspire_swap_1119
L=$J/logs_rep
mkdir -p $L $J/out_rep
P=$(grep -o "launch pid [0-9]*" $L/driver.log 2>/dev/null | tail -1 | awk "{print \$3}")
if [ -n "$P" ]; then
  live=$(ps -e -o sid= | awk -v p=$P "\$1 == p" | wc -l)
  [ $live -gt 0 ] && { echo "already running: session $P, $live processes (stop: kill -TERM -- -$P)"; exit 0; }
fi
[ -f $J/out_rep/ALL_DONE ] && [ -z "$(ls $J/out_rep/*.fail 2>/dev/null)" ] && { echo "finished: $J/out_rep/ALL_DONE"; exit 0; }
rm -f $J/out_rep/*.fail $J/out_rep/ALL_DONE
cd $J
nohup setsid bash $J/src/driver_rep.sh >> $J/logs_rep/driver.out 2>&1 < /dev/null &
sleep 3
tail -2 $L/driver.log
