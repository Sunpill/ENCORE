#!/bin/bash
# usage: cx_run.sh NAME GPU_UUID_or_none CPUS script.py [args...]
# Runs one python step pinned to CPUS on the card chosen BY UUID, in the foreground of the caller.
# Writes logs/NAME.log, logs/NAME.launch, logs/NAME.exit .
set -u
source /encore/runs/colbert_x3_0930/src/cx_env.sh
name=$1; gpu=$2; cpus=$3; script=$4; shift 4
log=$CX_ROOT/logs/$name.log
if ! cx_free_ok; then
  echo "free space below floor, not starting $name" | tee -a "$log"
  echo 97 > $CX_ROOT/logs/$name.exit
  exit 97
fi
if [ "$gpu" = none ]; then export CUDA_VISIBLE_DEVICES=''; else export CUDA_VISIBLE_DEVICES=$gpu; fi
rm -f $CX_ROOT/logs/$name.exit
cd $CX_SRC
taskset -c "$cpus" $CX_PY -u $CX_SRC/$script "$@" >> "$log" 2>&1 &
pid=$!
ticks=$(awk '{print $22}' /proc/$pid/stat 2>/dev/null)
echo "{\"name\": \"$name\", \"pid\": $pid, \"start_ticks\": \"$ticks\", \"boot_id\": \"$(cat /proc/sys/kernel/random/boot_id)\", \"gpu\": \"$gpu\", \"cpus\": \"$cpus\", \"script\": \"$script\", \"args\": \"$*\", \"started\": \"$(date -Is)\"}" > $CX_ROOT/logs/$name.launch
wait $pid
code=$?
echo $code > $CX_ROOT/logs/$name.exit
exit $code
