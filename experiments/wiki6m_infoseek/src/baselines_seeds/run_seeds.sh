#!/bin/bash
# Tiptoe clustering seeds 2 and 3 (k-means seed 1235, 1236; seed 1 = the existing seed-1234 runs) on NQ, MS MARCO,
# HotpotQA, FEVER, Climate-FEVER, DBpedia and the image-query test set, scored with seed 1 so every Tiptoe row is a
# 3-seed mean; and PACMANN-192/768 (walk seeds 1-3) on the image-query test set with jina-reranker-m0 on its top 32.
# Unattended on the server (setsid nohup); never deletes (cleanup_seeds.sh, run by the user, does).
# Tiptoe runs use build/tiptoe_ports.test (fixed ports + TIPTOE_PORT_OFFSET; build/SMOKE_EQUAL.json: ranks and scores
# identical to the frozen binary, also when two run at once), four at a time on cores 0-31. These runs share the
# machine, so their timings are not cost evidence; quality and communication are.
set -uo pipefail
C=/encore/runs/seeds_pacimg_1103
R=/encore/runs
B=$R/beir4_baselines_1103
M=$R/msmarco_baselines_1103
T=$R/tiptoe_pca192_0922
X=$R/baseline_x3_0927
IMG=$R/imgquery_infoseek_1103
OLD=$R/followup_0917/baselines
PY=/encore/base/micromamba/envs/encbench/bin/python
CE=/encore/base/micromamba/envs/ce_eval/bin/python
IPY="env HF_HOME=/encore/base/hf_cache $IMG/venv/bin/python -u"
TT=$C/build/tiptoe_ports.test
FIXED=$X/bin/pacmann_fixed
GPU0=GPU-c31444b5-df45-f5d6-341c-a3a2ba21c625
CEGPUS=(GPU-044b7ef2-7bca-5f9f-f195-1fe391e7c57b GPU-83e09a0c-9f4d-4c2c-e224-c56893d4796e GPU-5f7b28a5-501a-06c6-f0c2-8deef48d2abe GPU-224a38c7-fbb9-b46a-e2a0-1ecc8926c528)
export LD_LIBRARY_PATH=$OLD/prefix/lib:$OLD/prefix/lib64 CUDA_VISIBLE_DEVICES= CUDA_DEVICE_ORDER=PCI_BUS_ID HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
DSETS="nq msmarco hotpotqa fever climate-fever dbpedia imgquery"
JOBS="msmarco_s2 imgquery_s2 fever_s2 climate-fever_s2 msmarco_s3 imgquery_s3 fever_s3 climate-fever_s3 hotpotqa_s2 dbpedia_s2 hotpotqa_s3 dbpedia_s3 nq_s2 nq_s3"
CL=$C/claims.$$
mkdir -p $C/logs
log() { echo "[$(date '+%F %T')] $*" >> $C/logs/driver.log; }
free_gb() { df -B1G --output=avail /encore | tail -1 | tr -d ' '; }
wait_disk() { while [ "$(free_gb)" -lt "$1" ]; do sleep 60; done; }
wait_file() { while [ ! -e "$1" ]; do sleep 60; done; }
nof() { $PY -c "import json,sys; print(json.load(open(sys.argv[1]))['N'])" $1; }
claim() { mkdir $CL/$1 2>/dev/null; }

corpus_info() {  # sets S1IN S1RES PREPSRC COLLECT SCORER for one corpus
  case $1 in
    nq) S1IN=$T/inputs; S1RES=$T/tiptoe_results; PREPSRC=$T/prepare_denseon_pca192.py; COLLECT=$C/nq/src/collect_tiptoe.py; SCORER=$X/quality/score_x3.py ;;
    msmarco) S1IN=$M/inputs_tiptoe; S1RES=$M/tiptoe_results; PREPSRC=$M/src/prep_tiptoe.py; COLLECT=$M/src/collect_tiptoe.py; SCORER=$M/src/score_x3.py ;;
    *) S1IN=$B/$1/tiptoe/inputs; S1RES=$B/$1/tiptoe/tiptoe_results; PREPSRC=$B/$1/src/prep_tiptoe.py; COLLECT=$B/$1/src/collect_tiptoe.py; SCORER=$B/$1/src/score_x3.py ;;
  esac
}

setup_ds() {  # seed-1 run linked in as tiptoe_s1; prep copy whose only change is the k-means seed argument
  local ds=$1; corpus_info $ds
  mkdir -p $C/$ds/src $C/$ds/logs $C/$ds/tiptoe_s1
  [ $ds = nq ] && sed -e "s#fresh_hotpotqa#fresh_nq#" -e "s#2560 clusters#1280 clusters#" $B/hotpotqa/src/collect_tiptoe.py > $COLLECT
  ln -sfn $S1IN $C/$ds/tiptoe_s1/inputs; ln -sfn $S1RES $C/$ds/tiptoe_s1/tiptoe_results
  [ -f $C/$ds/tiptoe_s1/rankings.txt ] || $PY $B/tiptoe_rankings.py $C/$ds/tiptoe_s1 || return 1
  sed -e "s/seed=1234, verbose/seed=a.seed, verbose/" -e "/'--clusters'/a\    ap.add_argument('--seed', type=int, default=1234)" \
      -e "s/manifest = dict(documents=/manifest = dict(kmeans_seed=a.seed, documents=/" $PREPSRC > $C/$ds/src/prep_tiptoe_seeded.py
  [ "$(grep -c "seed=a.seed, verbose\|'--seed'\|kmeans_seed=a.seed" $C/$ds/src/prep_tiptoe_seeded.py)" = 3 ] || return 1
  $PY -c "import ast,sys; ast.parse(open(sys.argv[1]).read())" $C/$ds/src/prep_tiptoe_seeded.py || return 1
  $PY -c "import json,sys; print(json.load(open(sys.argv[1]))['clusters'])" $S1IN/COMPLETE.json > $C/$ds/CLUSTERS
  log "setup $ds clusters=$(cat $C/$ds/CLUSTERS)"
}

prep() {  # ds seed cores
  local ds=$1 s=$2 root=$C/$1/tiptoe_s$2
  [ -f $root/inputs/COMPLETE.json ] && return 0
  mkdir -p $root; [ -e $root/inputs ] && mv $root/inputs $root/inputs.partial.$(date +%s)
  wait_disk 10
  log "$ds s$s tiptoe prepare (k-means seed $((1233 + s)), cores $3)"
  OMP_NUM_THREADS=16 taskset -c $3 $PY -u $C/$ds/src/prep_tiptoe_seeded.py $root/inputs --clusters $(cat $C/$ds/CLUSTERS) --seed $((1233 + s)) \
    > $C/$ds/logs/prep_s$s.log 2>&1 && log "$ds s$s prepared" || { log "$ds s$s tiptoe prepare FAIL"; touch $root/FAIL; }
}

tiptoe_run() {  # ds seed slot
  local ds=$1 s=$2 root=$C/$1/tiptoe_s$2 off=$((10000 + 100 * $3)) cores=$((8 * $3))-$((8 * $3 + 7))
  [ -f $root/tiptoe.done ] && return 0
  while [ ! -f $root/inputs/COMPLETE.json ]; do [ -f $root/FAIL ] && return 1; sleep 60; done
  [ -e $root/tiptoe_results ] && mv $root/tiptoe_results $root/tiptoe_results.partial.$(date +%s)
  log "$ds s$s tiptoe run (slot $3, cores $cores, port offset $off)"
  ( cd $root && env GOMAXPROCS=8 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 TIPTOE_PORT_OFFSET=$off \
      MATCHED_INPUT=$root/inputs MATCHED_OUTPUT=$root/tiptoe_results \
      taskset -c $cores $TT -test.run '^TestMatchedBaseline$' -test.v -test.timeout 14h ) > $C/$ds/logs/tiptoe_s$s.log 2>&1 \
    || { log "$ds s$s tiptoe run FAIL"; touch $root/FAIL; return 1; }
  corpus_info $ds
  $PY $COLLECT $root > $C/$ds/logs/collect_s$s.log 2>&1 && $PY $B/tiptoe_rankings.py $root && touch $root/tiptoe.done && log "$ds s$s tiptoe done" \
    || { log "$ds s$s tiptoe collect FAIL"; touch $root/FAIL; }
}

prep_worker() { for j in $JOBS; do claim prep_$j && prep ${j%_s*} ${j##*_s} $1; done; }
tiptoe_slot() { for j in $JOBS; do claim run_$j && tiptoe_run ${j%_s*} ${j##*_s} $1; done; }

wait_seeds() {  # ds: both new seeds collected (returns 1 if either failed)
  for s in 2 3; do
    while [ ! -f $C/$1/tiptoe_s$s/tiptoe.done ]; do [ -f $C/$1/tiptoe_s$s/FAIL ] && return 1; sleep 60; done
  done
}

score_text() {
  local ds=$1; corpus_info $ds
  wait_seeds $ds || { log "$ds score skipped (a seed failed)"; return 1; }
  log "$ds score"
  CUDA_VISIBLE_DEVICES=$GPU0 $CE -u $SCORER $C/$ds/quality $(for s in 1 2 3; do echo tiptoe_s$s=$C/$ds/tiptoe_s$s/rankings.txt; done) \
    > $C/$ds/logs/score.log 2>&1 && { touch $C/$ds/score.done; log "$ds score done"; } || log "$ds score FAIL"
}

pacmann_img() {  # dimension first_core (graph on the first 16 cores, the three walk seeds on 8 each), as in run_beir4.sh
  local d=$1 c=$2 in=$C/imgquery/inputs_pac$1 n=$NIMG g
  [ $d = 192 ] && g=$R/pacmann_pca192_0923/pacmann_graph || g=$R/efficient_followup_0917/baselines_v3/pacmann_graph
  [ -f $in/COMPLETE.json ] || taskset -c $c-$((c + 15)) $PY -u $B/imgquery/src/prep_pacmann$d.py $in > $C/imgquery/logs/pac${d}_prepare.log 2>&1 \
    || { log "imgquery pacmann$d prepare FAIL"; return 1; }
  [ -f $in/pacmann_documents_${n}_${d}_32_graph.npy ] || (cd $in && PACMANN_GRAPH_THREADS=16 GOMAXPROCS=16 OMP_NUM_THREADS=16 \
    taskset -c $c-$((c + 15)) $g -input $in/pacmann_documents.fvecs -n $n) > $C/imgquery/logs/pac${d}_graph.log 2>&1 \
    || { log "imgquery pacmann$d graph FAIL"; return 1; }
  touch $C/imgquery/logs/pac${d}_graph.done; log "imgquery pacmann$d graph done"
  for s in 1 2 3; do
    local cs=$((c + 8 * (s - 1))) out=$C/imgquery/pacmann_runs/pac${d}_s$s
    mkdir -p $out; [ -f $out/DONE ] && continue
    ( GOMAXPROCS=8 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 PACMANN_DIAG_REPORT=$out/diag.json PACMANN_CPU_REPORT=$out/cpu_report.json \
      taskset -c $cs-$((cs + 7)) $FIXED -n $n -d $d -m 32 -k 100 -q 400 \
      -input $in/pacmann_documents.fvecs -query $in/pacmann_queries.fvecs -output $out/rankings.txt -report $out/cost_report.txt \
      -step 20 -parallel 3 -rtt 0 -seed $s > $out/run.log 2>&1 && touch $out/DONE ) &
  done
  wait
  [ -f $C/imgquery/pacmann_runs/pac${d}_s1/DONE ] && [ -f $C/imgquery/pacmann_runs/pac${d}_s2/DONE ] && [ -f $C/imgquery/pacmann_runs/pac${d}_s3/DONE ] \
    || { log "imgquery pacmann$d runs FAIL"; return 1; }
  touch $C/imgquery/logs/pac$d.done; log "imgquery pacmann$d runs done"
}

img_score() {  # pass arm=rankings ...: new CE pairs over four GPUs, then metrics for every arm given
  local pass=$1 out=$C/imgquery/quality k=0; shift
  log "imgquery score $pass: $*"
  $IPY $C/src/score_rank_img.py todo $out "$@" > $C/imgquery/logs/score_${pass}_todo.log 2>&1 || { log "imgquery score $pass todo FAIL"; return 1; }
  for g in ${CEGPUS[@]}; do
    CUDA_VISIBLE_DEVICES=$g $IPY $C/src/score_rank_img.py ce $out $k ${#CEGPUS[@]} > $C/imgquery/logs/score_${pass}_ce$k.log 2>&1 &
    k=$((k + 1))
  done
  wait
  $IPY $C/src/score_rank_img.py metrics $out "$@" > $C/imgquery/logs/score_${pass}.log 2>&1 && cp $out/RESULTS.json $out/RESULTS_$pass.json \
    && log "imgquery score $pass done" || { log "imgquery score $pass FAIL"; return 1; }
}

img_arms() {  # $1 = list of Tiptoe seeds to include
  local s d
  for d in 192 768; do for s in 1 2 3; do echo pac${d}_s$s=$C/imgquery/pacmann_runs/pac${d}_s$s/rankings.txt; done; done
  for s in $1; do echo tiptoe_s$s=$C/imgquery/tiptoe_s$s/rankings.txt; done
}

log "launch pid $$"
for ds in $DSETS; do setup_ds $ds || { log "setup $ds FAIL"; exit 1; }; done
mkdir -p $CL $C/imgquery/pacmann_runs
NIMG=$(nof $IMG/builds/s1/prepared_test/prepared.done.json)
need=$(( NIMG * 7350 / 1000000000 + 22 )); log "imgquery pacmann waiting for $need GB"; wait_disk $need
log "imgquery pacmann start (free $(free_gb) GB)"
( { pacmann_img 192 80 || touch $C/imgquery/logs/pac192.fail; } & { pacmann_img 768 104 || touch $C/imgquery/logs/pac768.fail; } & wait ) &
for cores in 32-47 48-63 64-79; do prep_worker $cores & done
for i in 0 1 2 3; do tiptoe_slot $i & done
for ds in nq msmarco hotpotqa fever climate-fever dbpedia; do score_text $ds & done
( for d in 192 768; do
    until [ -f $C/imgquery/logs/pac$d.done ]; do [ -f $C/imgquery/logs/pac$d.fail ] && { log "imgquery scoring skipped (pacmann$d failed)"; exit 1; }; sleep 60; done
  done
  img_score pacmann $(img_arms 1)
  wait_seeds imgquery && img_score all $(img_arms "1 2 3") && touch $C/imgquery/score.done ) &
wait
$PY $C/src/agg_seeds.py > $C/logs/agg.log 2>&1 || log "aggregate FAIL"
log "ALL DONE"; touch $C/ALL_DONE
