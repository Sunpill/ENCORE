#!/bin/bash
# AToMiC text-to-image run on the server, unattended (setsid nohup): wait for the download, embed the images on six GPUs, build
# COURIER (three seeds), run Tiptoe (k-means seeds 1234-1236), PACMANN PCA-192 (walk seeds 1-3) and PILLAR-Tree C3 (on the
# three COURIER builds), rerank every system's top 32 with jina-reranker-m0, write results/. Each finished step leaves
# logs/<step>.ok, so a rerun resumes. ATOMIC_DRY=1 with ATOMIC_DIR=<dir>: first two shards, CE on three queries.
set -uo pipefail
D=${ATOMIC_DIR:-/encore/scratch/atomic_run}
SRC=$D/src
PY=/encore/runs/imgquery_infoseek_1103/venv/bin/python
R=/encore/runs
OLD=$R/followup_0917/baselines
TT=$R/seeds_pacimg_1103/build/tiptoe_ports.test
GRAPH=$R/pacmann_pca192_0923/pacmann_graph
FIXED=$R/baseline_x3_0927/bin/pacmann_fixed
export HF_HOME=/encore/base/hf_cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
export OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 ATOMIC_DIR=$D
GPUS=(GPU-83e09a0c-9f4d-4c2c-e224-c56893d4796e GPU-5f7b28a5-501a-06c6-f0c2-8deef48d2abe
      GPU-224a38c7-fbb9-b46a-e2a0-1ecc8926c528 GPU-4ed2b07d-8b87-040c-7d41-069f56a7e760
      GPU-c31444b5-df45-f5d6-341c-a3a2ba21c625 GPU-044b7ef2-7bca-5f9f-f195-1fe391e7c57b)   # GPUs 2 5 6 7 0 1; 3 is in use by others, 4 is down
NG=${#GPUS[@]}
mkdir -p $D/logs
L=$D/logs/driver.log
log() { echo "[$(date '+%F %T')] $*" >> $L; }
step() {  # name cmd...: runs once, leaves logs/name.ok or logs/name.fail
  local name=$1; shift
  [ -f $D/logs/$name.ok ] && return 0
  rm -f $D/logs/$name.fail; log "start $name"
  "$@" > $D/logs/$name.log 2>&1 || { log "FAIL $name"; touch $D/logs/$name.fail; return 1; }
  touch $D/logs/$name.ok; log "ok $name"
}
waitok() { while [ ! -f $D/logs/$1.ok ]; do [ -f $D/logs/$1.fail ] && return 1; sleep 30; done; }
ce_round() {  # tag rankings...: CE pairs, one worker per GPU, metrics
  local tag=$1; shift
  step todo_$tag $PY -u $SRC/score_atomic.py todo "$@" || return 1
  [ -f $D/logs/ce_$tag.ok ] || {
    for k in $(seq 0 $((NG - 1))); do CUDA_VISIBLE_DEVICES=${GPUS[$k]} $PY -u $SRC/score_atomic.py ce $k $NG > $D/logs/ce_${tag}_$k.log 2>&1 & done
    wait
    for k in $(seq 0 $((NG - 1))); do grep -q "^ce done $k " $D/logs/ce_${tag}_$k.log || { log "FAIL ce_$tag worker $k"; return 1; }; done
    touch $D/logs/ce_$tag.ok; log "ok ce_$tag"; }
  step metrics_$tag $PY -u $SRC/score_atomic.py metrics "$@" && cp $D/results/TABLE.md $D/results/TABLE_$tag.md
}

embed() {
  for k in $(seq 0 $((NG - 1))); do
    c0=$((10 * k))
    CUDA_VISIBLE_DEVICES=${GPUS[$k]} taskset -c $c0-$((c0 + 9)) $PY -u $SRC/embed_images.py $k $NG $D/emb $([ $k = 0 ] && echo --check) \
      > $D/logs/embed_$k.log 2>&1 &
  done
  wait
  [ $(ls $D/emb/DONE_*.json 2>/dev/null | wc -l) -eq $NG ]
}

courier() {
  step queries env CUDA_VISIBLE_DEVICES=${GPUS[0]} $PY -u $SRC/embed_queries.py || return 1
  step corpus env CUDA_VISIBLE_DEVICES=${GPUS[0]} $PY -u $SRC/prepare_corpus.py || return 1
  for s in 1 2 3; do step kmeans_s$s taskset -c $((40 + 4 * s))-$((43 + 4 * s)) $PY -u $SRC/kmeans_img.py $s & done; wait
  for s in 1 2 3; do waitok kmeans_s$s || return 1; done
  step prepare env CUDA_VISIBLE_DEVICES=${GPUS[0]} $PY -u $SRC/prepare_seed_img.py || return 1
  for s in 1 2 3; do step codec_s$s taskset -c $((56 + 4 * s))-$((59 + 4 * s)) $PY -u $SRC/codec_search_img.py $s & done; wait
  for s in 1 2 3; do waitok codec_s$s || return 1; done
  ce_round courier
}

tiptoe() {
  waitok corpus || return 1
  export LD_LIBRARY_PATH=$OLD/prefix/lib:$OLD/prefix/lib64
  for s in 1 2 3; do
    local root=$D/tiptoe/s$s
    mkdir -p $root
    step tiptoe_prep_s$s env OMP_NUM_THREADS=16 taskset -c 88-103 $PY -u $SRC/tiptoe/prep_tiptoe_atomic.py $root/inputs --seed $((1233 + s)) || return 1
    ( cd $root && step tiptoe_run_s$s env GOMAXPROCS=8 OMP_NUM_THREADS=8 TIPTOE_PORT_OFFSET=$((20000 + 100 * s)) \
        MATCHED_INPUT=$root/inputs MATCHED_OUTPUT=$root/tiptoe_results taskset -c $((96 + 8 * s))-$((103 + 8 * s)) \
        $TT -test.run '^TestMatchedBaseline$' -test.v -test.timeout 30h \
      && step tiptoe_collect_s$s $PY -u $SRC/tiptoe/collect_tiptoe_atomic.py $root ) &
  done
  wait
  for s in 1 2 3; do waitok tiptoe_collect_s$s || return 1; done
}

pacmann() {
  waitok prepare || return 1
  export LD_LIBRARY_PATH=$OLD/prefix/lib:$OLD/prefix/lib64
  local in=$D/pacmann/inputs n
  step pacmann_prep taskset -c 64-79 $PY -u $SRC/prep_pacmann192.py $in || return 1
  n=$($PY -c "import json,sys; print(json.load(open(sys.argv[1]))['documents'])" $in/COMPLETE.json)
  [ -f $in/pacmann_documents_${n}_192_32_graph.npy ] || step pacmann_graph env PACMANN_GRAPH_THREADS=16 GOMAXPROCS=16 OMP_NUM_THREADS=16 \
    taskset -c 64-79 sh -c "cd $in && $GRAPH -input $in/pacmann_documents.fvecs -n $n" || return 1
  local nq=$($PY -c "import json,sys; print(json.load(open(sys.argv[1]))['queries'])" $in/COMPLETE.json)
  for s in 1 2 3; do
    local out=$D/pacmann/runs/pac192_s$s cs=$((64 + 8 * (s - 1)))
    mkdir -p $out
    step pacmann_run_s$s env GOMAXPROCS=8 OMP_NUM_THREADS=8 PACMANN_DIAG_REPORT=$out/diag.json PACMANN_CPU_REPORT=$out/cpu_report.json \
      taskset -c $cs-$((cs + 7)) $FIXED -n $n -d 192 -m 32 -k 100 -q $nq -input $in/pacmann_documents.fvecs -query $in/pacmann_queries.fvecs \
      -output $out/rankings.txt -report $out/cost_report.txt -step 20 -parallel 3 -rtt 0 -seed $s &
  done
  wait
  for s in 1 2 3; do waitok pacmann_run_s$s || return 1; done
}

pillar() {
  waitok prepare || return 1
  step pillar_index taskset -c 40-55 $PY -u $SRC/pillar_atomic.py index 16 || return 1
  step pillar_pca192 taskset -c 40-55 $PY -u $SRC/pillar_atomic.py pca192 || return 1
  for s in 1 2 3; do step pillar_tree_s$s taskset -c $((36 + 4 * s))-$((39 + 4 * s)) $PY -u $SRC/pillar_atomic.py tree $s & done; wait
  for s in 1 2 3; do waitok pillar_tree_s$s || return 1; done
}

log "launch pid $$ dry=${ATOMIC_DRY:-0}"
if [ "${ATOMIC_DRY:-0}" != 1 ]; then
  until grep -q ALL_DONE /encore/scratch/atomic/logs/download.log 2>/dev/null; do sleep 60; done
  log "download complete: $(ls /encore/scratch/atomic/images/data/*.parquet | wc -l) shards"
fi
step embed embed || exit 1
courier & tiptoe & pacmann & pillar &
wait
ARMS=""
for s in 1 2 3; do
  for a in tiptoe_s$s=$D/tiptoe/s$s/rankings.txt pacmann192_s$s=$D/pacmann/runs/pac192_s$s/rankings.txt pillar_c3_s$s=$D/pillar/rankings_c3_qstar_s$s.txt; do
    if [ -f ${a#*=} ]; then ARMS="$ARMS $a"; else log "missing ${a%%=*}"; fi
  done
done
ce_round all $ARMS && touch $D/ALL_DONE && log "ALL DONE"
