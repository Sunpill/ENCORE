#!/bin/bash
# Tiptoe (PCA-192) and corrected PACMANN (PCA-192, 768; seeds 1-3) on MS MARCO, same 400 queries as COURIER.
set -uo pipefail
J=/encore/runs/msmarco_baselines_1103
R=/encore/runs
OLD=$R/followup_0917/baselines
GO=/encore/base/goroot/go/bin/go
PY=/encore/base/micromamba/envs/encbench/bin/python
CE=/encore/base/micromamba/envs/ce_eval/bin/python
N=8841823
export PATH="$(dirname $GO):$PATH" GOPATH=$OLD/gopath GOMODCACHE=$OLD/gomodcache GOCACHE=$OLD/gocache CGO_ENABLED=1
export LD_LIBRARY_PATH=$OLD/prefix/lib:$OLD/prefix/lib64 CUDA_VISIBLE_DEVICES=
cd $J
log() { echo "[$(date '+%F %T')] $*" >> $J/logs/driver.log; }
mark() { touch $J/logs/$1.done; }

tiptoe() {
  log "tiptoe prepare"
  [ -f inputs_tiptoe/COMPLETE.json ] || OMP_NUM_THREADS=16 taskset -c 0-15 $PY -u src/prep_tiptoe.py inputs_tiptoe --clusters 4224 > logs/tiptoe_prepare.log 2>&1 || { log "tiptoe prepare FAIL"; return; }
  log "tiptoe run"
  GOMAXPROCS=8 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 MATCHED_INPUT=$J/inputs_tiptoe MATCHED_OUTPUT=$J/tiptoe_results \
    taskset -c 0-7 $R/tiptoe_pca192_0922/tiptoe.test -test.run '^TestMatchedBaseline$' -test.v -test.timeout 14h > logs/tiptoe.log 2>&1 || { log "tiptoe run FAIL"; return; }
  $PY src/collect_tiptoe.py $J/tiptoe_results > logs/tiptoe_collect.log 2>&1
  log "tiptoe done"; mark tiptoe
}

pacmann() {  # $1 = dimension, $2 = graph binary, $3 = prepare script, $4 = graph cores, $5..$7 = run cores
  d=$1; in=$J/inputs_pac$d
  log "pacmann$d prepare"
  [ -f $in/COMPLETE.json ] || taskset -c $4 $PY -u $3 $in > logs/pac${d}_prepare.log 2>&1 || { log "pacmann$d prepare FAIL"; return; }
  log "pacmann$d graph"
  [ -f $in/pacmann_documents_${N}_${d}_32_graph.npy ] || (cd $in && PACMANN_GRAPH_THREADS=16 GOMAXPROCS=16 OMP_NUM_THREADS=16 taskset -c $4 $2 -input $in/pacmann_documents.fvecs -n $N) > logs/pac${d}_graph.log 2>&1 || { log "pacmann$d graph FAIL"; return; }
  for s in 1 2 3; do
    eval "cores=\${$((4 + s))}"
    out=$J/pacmann_runs/pac${d}_s$s; mkdir -p $out
    ( GOMAXPROCS=8 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 PACMANN_DIAG_REPORT=$out/diag.json PACMANN_CPU_REPORT=$out/cpu_report.json \
      taskset -c $cores $R/baseline_x3_0927/bin/pacmann_fixed -n $N -d $d -m 32 -k 100 -q 400 \
      -input $in/pacmann_documents.fvecs -query $in/pacmann_queries.fvecs -output $out/rankings.txt -report $out/cost_report.txt \
      -step 20 -parallel 3 -rtt 0 -seed $s > $out/run.log 2>&1 && touch $out/DONE ) &
  done
  wait
  log "pacmann$d runs done"; mark pac$d
}

log "launch"
tiptoe &
pacmann 192 $R/pacmann_pca192_0923/pacmann_graph src/prep_pacmann192.py 16-31 32-39 40-47 48-55 &
pacmann 768 $R/efficient_followup_0917/baselines_v3/pacmann_graph src/prep_pacmann768.py 56-71 72-79 80-87 88-95 &
wait
log "score"
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=GPU-c31444b5-df45-f5d6-341c-a3a2ba21c625 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  $CE -u src/score_x3.py $J/quality $(for d in 192 768; do for s in 1 2 3; do printf "pac${d}_s$s=$J/pacmann_runs/pac${d}_s$s/rankings.txt "; done; done) > logs/score.log 2>&1
log "ALL DONE"; touch $J/ALL_DONE
