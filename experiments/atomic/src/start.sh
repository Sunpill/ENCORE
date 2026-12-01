#!/bin/bash
# Start or resume an AToMiC run detached from the terminal (survives a dropped VPN/ssh). Does nothing while the previous
# launch still has live processes. Before relaunching it moves aside what an interrupted step leaves behind and would
# refuse to overwrite: a Tiptoe output directory without its .ok, a PACMANN graph whose build never finished.
# usage: bash start.sh [DIR]   (DIR default /encore/scratch/atomic_run; export ATOMIC_DRY=1 first for a dry directory)
D=${1:-${ATOMIC_DIR:-/encore/scratch/atomic_run}}
L=$D/logs
mkdir -p $L
P=$(grep -o 'launch pid [0-9]*' $L/driver.log 2>/dev/null | tail -1 | awk '{print $3}')
if [ -n "$P" ]; then
  live=$(ps -e -o sid= | awk -v p=$P '$1 == p' | wc -l)
  [ $live -gt 0 ] && { echo "already running: session $P, $live processes (stop: kill -TERM -- -$P)"; exit 0; }
fi
[ -f $D/ALL_DONE ] && { echo "finished: $D/ALL_DONE"; exit 0; }
stamp=$(date +%Y%m%d_%H%M%S)
for s in 1 2 3; do
  r=$D/tiptoe/s$s/tiptoe_results
  [ -d $r ] && [ ! -f $L/tiptoe_run_s$s.ok ] && mv $r $r.interrupted_$stamp && echo "moved aside $r"
done
for g in $D/pacmann/inputs/pacmann_documents_*_graph.npy; do
  [ -f $g ] && [ ! -f $L/pacmann_graph.ok ] && grep -q "start pacmann_graph" $L/driver.log && mv $g $g.interrupted_$stamp && echo "moved aside $g"
done
cd $D
ATOMIC_DIR=$D nohup setsid bash $D/src/run_atomic.sh >> $D/logs_driver.out 2>&1 < /dev/null &   # a plain command, not a list: a list would fork a subshell that keeps the ssh session's fds open
sleep 3
tail -2 $L/driver.log
