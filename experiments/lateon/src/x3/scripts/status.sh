#!/bin/bash
# Wait up to $1 seconds (checking every 30 s) and print a one-screen status of the job; return early
# when a corpus finishes or fails or a traceback appears. Read-only; used by the operator over ssh.
MAX=${1:-540}
BASE=/encore/runs/lateon_x3_0930
cd "$BASE" || exit 1
snapshot () {
  local n=0
  for c in nq climate-fever fever hotpotqa dbpedia msmarco; do
    [ -f "work/$c/CORPUS_DONE" ] && n=$((n+1))
  done
  echo "$n"
}
before=$(snapshot)
failed_before=$(ls work/*/FAILED 2>/dev/null | wc -l)
waited=0
while [ $waited -lt $MAX ]; do
  sleep 30; waited=$((waited+30))
  [ "$(snapshot)" != "$before" ] && break
  [ "$(ls work/*/FAILED 2>/dev/null | wc -l)" != "$failed_before" ] && break
  [ -f CHAIN_COMPLETE ] && break
done
echo "== $(date '+%F %H:%M:%S') load=$(cut -d' ' -f1-3 /proc/loadavg) free=$(df -B1 --output=avail /encore | tail -1 | awk '{printf "%.0f", $1/1073741824}')GiB own=$(du -sh --apparent-size work 2>/dev/null | cut -f1) done_corpora=$(snapshot)/6"
for c in nq climate-fever fever hotpotqa dbpedia msmarco; do
  [ -d "work/$c" ] || continue
  t=$(ls work/$c/run*/hits_*.json 2>/dev/null | wc -l)
  st=""
  [ -f "work/$c/CORPUS_DONE" ] && st="DONE"
  [ -f "work/$c/FAILED" ] && st="FAILED"
  [ -f "work/$c/PARALLEL_STARTED" ] && st="$st parallel"
  [ -f "work/$c/STOP_PARALLEL" ] && st="$st stop-parallel"
  e0=$(tail -1 logs/$c/enc_0.log 2>/dev/null | grep -o '"chunk": [0-9]*\|complete": true\|backpressure' | head -1)
  e1=$(tail -1 logs/$c/enc_1.log 2>/dev/null | grep -o '"chunk": [0-9]*\|complete": true\|backpressure' | head -1)
  echo "$c: tasks $t chunks_on_disk $(ls work/$c/chunks 2>/dev/null | wc -l) enc0[$e0] enc1[$e1] b2done $(ls work/b2/$c/assign_done 2>/dev/null | wc -l) $st | $(tail -1 logs/$c/driver.log 2>/dev/null | cut -c2-17,22-75)"
done
echo "grid: nq $(ls work/b2grid/nq/done 2>/dev/null | wc -l)/328 cf $(ls work/b2grid/climate-fever/done 2>/dev/null | wc -l)/662 | $(tail -1 logs/b2grid/worker_g2_nq.log 2>/dev/null | cut -c1-90)"
tail -2 logs/chain.log 2>/dev/null | cut -c1-100
grep -l Traceback logs/*/*.log logs/*.out 2>/dev/null | head -5
