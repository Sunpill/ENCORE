#!/bin/bash
# Tiptoe's per-search server time on MS MARCO and MIRACL, measured as on NQ in September: the same test binary
# (TestScalingBaseline: one process, database preprocessing once, then a phase pinned to one core, 20 queries after one
# warmup, on-CPU seconds per step and per party), PCA-192, five-bit slots, memory bound to socket 1, phase "k1" on core 56.
# The two corpora run one after the other: the test listens on fixed ports and both use cores 56-63.
# Waits for the exact-delivery PACMANN walks, which use the same socket, to finish.
R=/encore/runs
T=$R/tiptoe_cpu_1119
X=$R/baseline_x3_0927
M=$R/msmarco_baselines_1103
OLD=$R/followup_0917/baselines
PY=/encore/base/micromamba/envs/encbench/bin/python
L=$T/logs
log() { echo "[$(date '+%F %T')] $*" >> $L/driver.log; }
log "launch pid $$"
until [ -f $R/pacmann_exact_1119/out/ALL_DONE ]; do sleep 60; done
log "PACMANN walks finished"

measure() {  # name inputs warmup-query-index
  local ds=$1 in=$2 last=$3 pid
  local o=$T/out/$ds c=$T/out/ctrl_$ds      # a separate statement: bash expands every word of one "local" before it assigns any
  [ -f $o.ok ] && return 0
  rm -rf $o $c
  mkdir -p $c
  log "start $ds"
  cd $X/tiptoe/src
  /usr/bin/time -v -o $T/out/${ds}_time_v.txt env GOMAXPROCS=8 MATCHED_INPUT=$in MATCHED_OUTPUT=$o SCALING_CTRL=$c MATCHED_DIMS=192 MATCHED_BITS=5 \
    LD_LIBRARY_PATH=$OLD/prefix/lib:$OLD/prefix/lib64 CUDA_VISIBLE_DEVICES= numactl --membind=1 taskset -c 56-63 \
    $X/bin/tiptoe_scaling.test -test.run '^TestScalingBaseline$' -test.v -test.timeout 14h > $L/$ds.log 2>&1 < /dev/null &
  pid=$!
  until [ -f $o/READY.json ]; do
    kill -0 $pid 2>/dev/null || { log "FAIL $ds (stopped before READY)"; touch $o.fail; return 1; }
    sleep 10
  done
  log "$ds database ready"
  echo "{\"name\": \"k1\", \"cpus\": [56], \"gomaxprocs\": 1, \"warmup\": [$last], \"queries\": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19], \"exit\": false}" > $c/cmd_000.json.tmp
  mv $c/cmd_000.json.tmp $c/cmd_000.json
  until [ -f $o/done_000.json ]; do
    kill -0 $pid 2>/dev/null || { log "FAIL $ds (stopped during the phase)"; touch $o.fail; return 1; }
    sleep 5
  done
  echo '{"name": "exit", "cpus": [], "gomaxprocs": 1, "warmup": [], "queries": [], "exit": true}' > $c/cmd_001.json.tmp
  mv $c/cmd_001.json.tmp $c/cmd_001.json
  wait $pid
  touch $o.ok
  log "ok $ds"
}

# MS MARCO: the quantized records were deleted after the November run; the original prep script regenerates the inputs.
if [ ! -f $T/out/msmarco.ok ]; then
  if [ ! -f $T/inputs_msmarco/COMPLETE.json ]; then
    rm -rf $T/inputs_msmarco
    log "start msmarco prep"
    OMP_NUM_THREADS=16 taskset -c 40-55 $PY -u $M/src/prep_tiptoe.py $T/inputs_msmarco --clusters 4224 > $L/msmarco_prepare.log 2>&1 < /dev/null \
      || { log "FAIL msmarco prep"; touch $T/out/msmarco.fail; }
  fi
  [ -f $T/inputs_msmarco/COMPLETE.json ] && measure msmarco $T/inputs_msmarco 399
fi
measure miracl /encore/archive/miracl/base/ad/tiptoe_s1/inputs 798
touch $T/out/ALL_DONE
log "ALL_DONE"
