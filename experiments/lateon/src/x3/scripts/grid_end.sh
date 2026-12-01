#!/bin/bash
# End phase of the published-grid B2 pass. Waits for the quality chain to finish, then adds grid
# workers on GPU 1 and GPU 3 (GPU 2's worker has been filling its idle periods since it was
# launched), restarts workers that died with stale claims, and runs the layout chain of each corpus
# as soon as all of its chunks are done. One-shot: exits when both chains have been launched.
set -u
BASE=/encore/runs/lateon_x3_0930
S=$BASE/scripts
LOG=$BASE/logs/b2grid
mkdir -p "$LOG"
U1=GPU-044b7ef2-7bca-5f9f-f195-1fe391e7c57b
U2=GPU-83e09a0c-9f4d-4c2c-e224-c56893d4796e
U3=GPU-2e66e161-cfbb-9bba-06d6-f272f37dbc68
say () { echo "[$(date '+%F %H:%M:%S')] $*" >> "$LOG/chain.log"; }
n_chunks () { case $1 in nq) echo 328;; climate-fever) echo 662;; esac; }
done_count () { ls "$BASE/work/b2grid/$1/done" 2>/dev/null | wc -l; }
workers_alive () { pgrep -u "$(id -u)" -f "scripts/grid_assign.py" > /dev/null; }
launch () {  # name uuid cpus
  ( cd "$BASE" && setsid nohup bash "$S/grid_worker.sh" "$1" "$2" "$3" >> "$LOG/launch_$1.out" 2>&1 < /dev/null & )
  say "grid worker $1 launched on $2 cpus $3"
}

say "grid end phase waiting for the quality chain"
until [ -f "$BASE/CHAIN_COMPLETE" ]; do sleep 60; done
say "quality chain complete; adding grid workers on GPU 1 and GPU 3"
sleep 10
launch g1 "$U1" 64-79
launch g3 "$U3" 0-15
if ! pgrep -u "$(id -u)" -f "grid_assign.py .*--worker g2" > /dev/null; then
  launch g2 "$U2" 80-95
fi
relaunches=0
for DS in nq climate-fever; do
  ROOT=$BASE/work/b2grid/$DS
  N=$(n_chunks "$DS")
  while [ "$(done_count "$DS")" -lt "$N" ]; do
    sleep 60
    if ! workers_alive; then
      say "no grid worker alive with $(done_count "$DS")/$N chunks of $DS done"
      [ $relaunches -ge 3 ] && { say "giving up on $DS"; exit 1; }
      for c in "$ROOT"/claims/*; do
        [ -d "$c" ] || continue
        [ -f "$ROOT/done/$(basename "$c").json" ] || rmdir "$c"
      done
      relaunches=$(( relaunches + 1 ))
      launch g1 "$U1" 64-79
      launch g2 "$U2" 80-95
      launch g3 "$U3" 0-15
      sleep 60
    fi
  done
  touch "$ROOT/ALL_CHUNKS_DONE"
  say "$DS: all $N chunks assigned; launching the layout chain"
  ( cd "$BASE" && setsid nohup bash "$S/b2_chain.sh" "$DS" grid >> "$BASE/logs/b2_chain_grid_$DS.out" 2>&1 < /dev/null & )
done
say "grid end phase done (chains launched)"
