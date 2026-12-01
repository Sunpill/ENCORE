#!/bin/bash
# Tiptoe (PCA-192) and corrected PACMANN (PCA-192, 768; walk seeds 1-3) on HotpotQA, FEVER, Climate-FEVER and DBpedia with the
# same 400 queries, binaries and settings as the NQ and MS MARCO runs; Tiptoe on the image-query Wiki6M test set; and the
# MS MARCO Tiptoe collect + CE that the MS MARCO job's layout skips. Unattended on the server (setsid nohup):
#  * disk gates wait for space; this script never deletes inputs (cleanup_beir4.sh, run by the user, does);
#  * every Tiptoe run on the server waits for the MS MARCO job and holds the shared port lock;
#  * Climate-FEVER and DBpedia Tiptoe run on a second machine via remote19/run_tiptoe19.sh once it is validated, else on the server.
set -uo pipefail
B=/encore/runs/beir4_baselines_1103
M=/encore/runs/msmarco_baselines_1103
IMG=/encore/runs/imgquery_infoseek_1103
R=/encore/runs
Q=$R/eval_0916/quality_campaign_1789487160
OLD=$R/followup_0917/baselines
PY=/encore/base/micromamba/envs/encbench/bin/python
CE=/encore/base/micromamba/envs/ce_eval/bin/python
TT=$R/tiptoe_pca192_0922/tiptoe.test
FIXED=$R/baseline_x3_0927/bin/pacmann_fixed
LOCK=/encore/base/tiptoe_ports.lock
GPU0=GPU-c31444b5-df45-f5d6-341c-a3a2ba21c625
export LD_LIBRARY_PATH=$OLD/prefix/lib:$OLD/prefix/lib64 CUDA_VISIBLE_DEVICES= CUDA_DEVICE_ORDER=PCI_BUS_ID HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
DSETS="hotpotqa fever climate-fever dbpedia"
REMOTE_DEADLINE=$(date -d 'today 07:30' +%s)
mkdir -p $B/logs
log() { echo "[$(date '+%F %T')] $*" >> $B/logs/driver.log; }
free_gb() { df -B1G --output=avail /encore | tail -1 | tr -d ' '; }
wait_disk() { while [ "$(free_gb)" -lt "$1" ]; do sleep 60; done; }
wait_file() { while [ ! -e "$1" ]; do sleep 60; done; }
nof() { $PY -c "import json,sys; print(json.load(open(sys.argv[1]))['N'])" $1; }
clusters() { $PY -c "import math,sys; print(64 * math.ceil(1280 * int(sys.argv[1]) / 2681468 / 64))" $1; }

setup() {  # copies of the MS MARCO scripts pointed at one corpus ($2 = BASE dir replacing fresh_msmarco/sweep_prepared)
  local ds=$1 base=$2
  mkdir -p $B/$ds/src $B/$ds/logs $B/$ds/tiptoe $B/$ds/pacmann_runs
  echo $(clusters $(nof $base/prepared.done.json)) > $B/$ds/CLUSTERS
  for f in prep_tiptoe prep_pacmann192 prep_pacmann768 collect_tiptoe score_x3; do
    sed -e "s#$Q/fresh_msmarco/sweep_prepared#$base#g" -e "s#iter_docs(\"msmarco\")#iter_docs(\"$ds\")#g" \
        -e "s#1280 clusters#$(cat $B/$ds/CLUSTERS) clusters#" $M/src/$f.py > $B/$ds/src/$f.py
  done
  grep -n msmarco $B/$ds/src/*.py > $B/$ds/logs/setup_leftover_msmarco.txt
  log "setup $ds N=$(nof $base/prepared.done.json) clusters=$(cat $B/$ds/CLUSTERS)"
}

tiptoe_prep() {
  local ds=$1 root=$B/$1/tiptoe
  [ -f $root/inputs/COMPLETE.json ] && return 0
  wait_disk 36
  log "$ds tiptoe prepare"
  OMP_NUM_THREADS=16 taskset -c 8-23 $PY -u $B/$ds/src/prep_tiptoe.py $root/inputs --clusters $(cat $B/$ds/CLUSTERS) \
    > $B/$ds/logs/tiptoe_prepare.log 2>&1 || { log "$ds tiptoe prepare FAIL"; touch $B/$ds/logs/tiptoe.fail; return 1; }
}

tiptoe_local() {
  local ds=$1 root=$B/$1/tiptoe
  wait_file $M/ALL_DONE
  log "$ds tiptoe run on the server (waiting for port lock)"
  ( cd $root && flock $LOCK env GOMAXPROCS=8 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 \
      MATCHED_INPUT=$root/inputs MATCHED_OUTPUT=$root/tiptoe_results \
      taskset -c 0-7 $TT -test.run '^TestMatchedBaseline$' -test.v -test.timeout 14h ) > $B/$ds/logs/tiptoe.log 2>&1
}

tiptoe_remote() {
  local ds=$1 root=$B/$1/tiptoe
  while [ $(date +%s) -lt $REMOTE_DEADLINE ]; do
    if [ -f $B/remote19/run_tiptoe19.sh ] && ssh -o BatchMode=yes -o ConnectTimeout=10 USER@SERVER2 test -f /encore/remote/tiptoe_build/VALIDATED.json; then
      log "$ds tiptoe run on the second machine"
      bash $B/remote19/run_tiptoe19.sh $root $ds > $B/$ds/logs/tiptoe.log 2>&1 && return 0
      log "$ds tiptoe on the second machine FAIL, falling back to the server"; break
    fi
    sleep 120
  done
  tiptoe_local $ds
}

tiptoe_finish() {
  local ds=$1 root=$B/$1/tiptoe
  $PY $B/$ds/src/collect_tiptoe.py $root > $B/$ds/logs/tiptoe_collect.log 2>&1 || { log "$ds tiptoe collect FAIL"; touch $B/$ds/logs/tiptoe.fail; return 1; }
  $PY $B/tiptoe_rankings.py $root && touch $B/$ds/logs/tiptoe.done && log "$ds tiptoe done"
}

tiptoe_chain() {  # $1 = local|remote, then corpora in order
  local where=$1; shift
  for ds in "$@"; do
    wait_file $B/$ds/tiptoe/inputs/COMPLETE.json
    if [ $where = remote ]; then tiptoe_remote $ds; else tiptoe_local $ds; fi && tiptoe_finish $ds || { log "$ds tiptoe run FAIL"; touch $B/$ds/logs/tiptoe.fail; }
  done
}

pacmann() {  # ds dimension first_core (24 cores from there: graph on the first 16, the three runs on 8 each)
  local ds=$1 d=$2 c=$3 in=$B/$1/inputs_pac$2 n g
  n=$(nof $Q/fresh_$ds/sweep_prepared/prepared.done.json)
  [ $d = 192 ] && g=$R/pacmann_pca192_0923/pacmann_graph || g=$R/efficient_followup_0917/baselines_v3/pacmann_graph
  [ -f $in/COMPLETE.json ] || taskset -c $c-$((c + 15)) $PY -u $B/$ds/src/prep_pacmann$d.py $in > $B/$ds/logs/pac${d}_prepare.log 2>&1 \
    || { log "$ds pacmann$d prepare FAIL"; return 1; }
  [ -f $in/pacmann_documents_${n}_${d}_32_graph.npy ] || (cd $in && PACMANN_GRAPH_THREADS=16 GOMAXPROCS=16 OMP_NUM_THREADS=16 \
    taskset -c $c-$((c + 15)) $g -input $in/pacmann_documents.fvecs -n $n) > $B/$ds/logs/pac${d}_graph.log 2>&1 \
    || { log "$ds pacmann$d graph FAIL"; return 1; }
  touch $B/$ds/logs/pac${d}_graph.done; log "$ds pacmann$d graph done"
  for s in 1 2 3; do
    local cs=$((c + 8 * (s - 1))) out=$B/$ds/pacmann_runs/pac${d}_s$s
    mkdir -p $out; [ -f $out/DONE ] && continue
    ( GOMAXPROCS=8 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 PACMANN_DIAG_REPORT=$out/diag.json PACMANN_CPU_REPORT=$out/cpu_report.json \
      taskset -c $cs-$((cs + 7)) $FIXED -n $n -d $d -m 32 -k 100 -q 400 \
      -input $in/pacmann_documents.fvecs -query $in/pacmann_queries.fvecs -output $out/rankings.txt -report $out/cost_report.txt \
      -step 20 -parallel 3 -rtt 0 -seed $s > $out/run.log 2>&1 && touch $out/DONE ) &
  done
  wait
  [ -f $B/$ds/pacmann_runs/pac${d}_s1/DONE ] && [ -f $B/$ds/pacmann_runs/pac${d}_s2/DONE ] && [ -f $B/$ds/pacmann_runs/pac${d}_s3/DONE ] \
    || { log "$ds pacmann$d runs FAIL"; return 1; }
  touch $B/$ds/logs/pac$d.done; log "$ds pacmann$d runs done"
}

pacmann_ds() {  # ds first_core_192 first_core_768; waits for the inputs' peak footprint (about 7.35 kB per document) + 22 GB
  local ds=$1 need
  need=$(( $(nof $Q/fresh_$ds/sweep_prepared/prepared.done.json) * 7350 / 1000000000 + 22 ))
  log "$ds pacmann waiting for $need GB"; wait_disk $need; log "$ds pacmann start (free $(free_gb) GB)"
  pacmann $ds 192 $2 & pacmann $ds 768 $3 & wait
}

score() {
  local ds=$1 arms="" root=$B/$1/tiptoe
  while ! { [ -f $B/$ds/logs/pac192.done ] && [ -f $B/$ds/logs/pac768.done ] && { [ -f $B/$ds/logs/tiptoe.done ] || [ -f $B/$ds/logs/tiptoe.fail ]; }; }; do
    sleep 60
    [ -f $B/logs/pacmann_slots.done ] && [ ! -f $B/$ds/logs/pac768.done ] && break
  done
  for d in 192 768; do for s in 1 2 3; do
    [ -f $B/$ds/pacmann_runs/pac${d}_s$s/DONE ] && arms="$arms pac${d}_s$s=$B/$ds/pacmann_runs/pac${d}_s$s/rankings.txt"; done; done
  [ -f $root/rankings.txt ] && arms="$arms tiptoe=$root/rankings.txt"
  log "$ds score:$arms"
  CUDA_VISIBLE_DEVICES=$GPU0 $CE -u $B/$ds/src/score_x3.py $B/$ds/quality $arms > $B/$ds/logs/score.log 2>&1 \
    && { touch $B/$ds/logs/score.done; log "$ds score done"; } || log "$ds score FAIL"
}

msmarco_tiptoe() {  # the MS MARCO job's collect expects ROOT/{inputs,tiptoe_results}; re-collect and add Tiptoe + CE
  local root=$B/msmarco_tiptoe
  wait_file $M/ALL_DONE
  mkdir -p $root/logs; ln -sfn $M/inputs_tiptoe $root/inputs; ln -sfn $M/tiptoe_results $root/tiptoe_results
  $PY $M/src/collect_tiptoe.py $root > $root/logs/collect.log 2>&1 && $PY $B/tiptoe_rankings.py $root \
    && CUDA_VISIBLE_DEVICES=$GPU0 $CE -u $M/src/score_x3.py $root/quality tiptoe=$root/rankings.txt > $root/logs/score.log 2>&1 \
    && log "msmarco tiptoe collect+score done" || log "msmarco tiptoe collect/score FAIL"
}

image_tiptoe() {
  local ds=imgquery root=$B/imgquery/tiptoe
  wait_file $IMG/builds/s1/prepared_test/prepared.done.json
  setup imgquery $IMG/builds/s1/prepared_test
  wait_file $B/logs/tiptoe_preps.done
  tiptoe_prep imgquery || return 1
  tiptoe_local imgquery && $PY $B/$ds/src/collect_tiptoe.py $root > $B/$ds/logs/tiptoe_collect.log 2>&1 \
    && CUDA_VISIBLE_DEVICES=$GPU0 HF_HOME=/encore/base/hf_cache $IMG/venv/bin/python -u $B/score_tiptoe_img.py $root > $B/$ds/logs/score.log 2>&1 \
    && { touch $B/$ds/logs/score.done; log "imgquery tiptoe done"; } || log "imgquery tiptoe FAIL"
}

log "launch pid $$"
for ds in $DSETS; do setup $ds $Q/fresh_$ds/sweep_prepared; done
( for ds in $DSETS; do tiptoe_prep $ds; done; touch $B/logs/tiptoe_preps.done ) &
tiptoe_chain local hotpotqa fever &
tiptoe_chain remote climate-fever dbpedia &
( wait_file $M/ALL_DONE
  ( pacmann_ds hotpotqa 24 48; pacmann_ds climate-fever 24 48 ) &
  ( wait_file $B/hotpotqa/logs/pac768_graph.done; pacmann_ds fever 80 104; pacmann_ds dbpedia 80 104 ) &
  wait; touch $B/logs/pacmann_slots.done ) &
for ds in $DSETS; do score $ds & done
msmarco_tiptoe &
image_tiptoe &
wait
log "ALL DONE"; touch $B/ALL_DONE
