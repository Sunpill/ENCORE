#!/bin/bash
# The released Tiptoe and PACMANN (TAS-B encoder, released parameters and batching) on HotpotQA, MS MARCO, FEVER,
# Climate-FEVER and DBpedia, three runs each (Tiptoe k-means seeds 1234-1236, PACMANN walk seeds 1-3), as on NQ:
# the released encoder and preparation scripts (copies changed only as src/patch_sources.py lists), the released
# PACMANN graph and search binaries, Tiptoe through the port-offset build of the same test source; Tiptoe's cluster
# count scaled with N as in our adaptations. Scored by each corpus's score_x3.py on the same 400 queries.
# Unattended on SERVER (setsid nohup); writes only under $C; never deletes: cleanup_beir5.sh, run by the user, removes
# each regenerable intermediate once its consumers finished, and every heavy step waits for disk instead of failing.
# These runs share the machine, so timings are not cost evidence; quality and communication counters are.
set -uo pipefail
C=/encore/runs/released_beir5_1103
R=/encore/runs
OLD=$R/followup_0917/baselines
B=$R/beir4_baselines_1103
M=$R/msmarco_baselines_1103
Q=$R/eval_0916/quality_campaign_1789487160
TT=$R/seeds_pacimg_1103/build/tiptoe_ports.test
PY=/encore/base/micromamba/envs/encbench/bin/python
CE=/encore/base/micromamba/envs/ce_eval/bin/python
MODEL=$OLD/hf_cache/hub/models--sentence-transformers--msmarco-distilbert-base-tas-b/snapshots/b12d9352e776979147078a8975a4885042984fd1
REV=b12d9352e776979147078a8975a4885042984fd1
# GPU 4 (GPU-ad7387e5) reports "GPU requires reset" and GPU 3 holds another user's process, so GPU 0 takes two shards.
GPUS=(GPU-c31444b5-df45-f5d6-341c-a3a2ba21c625 GPU-044b7ef2-7bca-5f9f-f195-1fe391e7c57b GPU-83e09a0c-9f4d-4c2c-e224-c56893d4796e
      GPU-c31444b5-df45-f5d6-341c-a3a2ba21c625 GPU-5f7b28a5-501a-06c6-f0c2-8deef48d2abe GPU-224a38c7-fbb9-b46a-e2a0-1ecc8926c528
      GPU-4ed2b07d-8b87-040c-7d41-069f56a7e760)
GPU0=${GPUS[0]}
DSETS="msmarco hotpotqa fever climate-fever dbpedia"
JOBS=$(for ds in $DSETS; do for s in 1 2 3; do echo -n "${ds}_s$s "; done; done)
export LD_LIBRARY_PATH=$OLD/prefix/lib:$OLD/prefix/lib64 CUDA_VISIBLE_DEVICES= CUDA_DEVICE_ORDER=PCI_BUS_ID HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
CL=$C/claims.$$
mkdir -p $C/logs $C/enc $CL
log() { echo "[$(date '+%F %T')] $*" >> $C/logs/driver.log; }
free_gb() { df -B1G --output=avail /encore | tail -1 | tr -d ' '; }
wait_disk() { local said=0; while [ "$(free_gb)" -lt "$1" ]; do [ $said = 0 ] && log "waiting for $1 GB free ($2)"; said=1; sleep 60; done; }
nof() { $PY -c "import json,sys; print(json.load(open(sys.argv[1]))['N'])" $Q/fresh_$1/sweep_prepared/prepared.done.json; }
claim() { mkdir $CL/$1 2>/dev/null; }
scorer() { [ $1 = msmarco ] && echo $M/src/score_x3.py || echo $B/$1/src/score_x3.py; }
wait_for() { while [ ! -f "$1" ]; do [ -f "$2" ] && return 1; sleep 60; done; }

setup() {
  $PY $C/src/patch_sources.py $OLD $C/src || return 1
  diff $OLD/source_v3/encode_tasb.py $C/src/encode_tasb_beir.py > $C/src/encode_tasb_beir.diff
  diff $OLD/source_v13/prepare_ann_inputs.py $C/src/prepare_seeded.py > $C/src/prepare_seeded.diff
  for ds in $DSETS; do
    mkdir -p $C/$ds/logs
    local n; n=$(nof $ds) || return 1
    echo $n > $C/$ds/N
    echo $(( 64 * ( (1280 * n + 2681468 * 64 - 1) / (2681468 * 64) ) )) > $C/$ds/CLUSTERS
    [ -f $(scorer $ds) ] || return 1
    log "setup $ds N=$n clusters=$(cat $C/$ds/CLUSTERS)"
  done
}

encode() {  # one corpus over the seven GPUs, one tokenizing core each, then the order and query check
  local ds=$1 n=$(cat $C/$1/N) k
  [ -f $C/enc/$ds.done ] && return 0
  wait_disk $(( n * 3072 / 1000000000 + 20 )) "encode $ds"
  [ -e $C/enc/encodings/$ds ] && mv $C/enc/encodings/$ds $C/enc/$ds.partial.$(date +%s)
  log "$ds encode (7 shards)"
  for k in 0 1 2 3 4 5 6; do
    CUDA_VISIBLE_DEVICES=${GPUS[$k]} $PY -u $C/src/encode_tasb_beir.py --root $C/enc --model $MODEL --revision $REV \
      --dataset $ds --shard $k --shards 7 --cpu $((116 + k)) > $C/$ds/logs/enc_$k.log 2>&1 &
  done
  wait
  $PY $C/src/verify_enc.py $C/enc/encodings/$ds $Q/fresh_$ds/sweep_prepared > $C/$ds/logs/enc_verify.log 2>&1 \
    && touch $C/enc/$ds.done && log "$ds encoded" || { log "$ds encode FAIL"; touch $C/enc/$ds.fail; return 1; }
}

prep() {  # ds seed cores: seed 1 also writes PACMANN's PCA-192 vectors; seeds 2 and 3 only Tiptoe's inputs
  local ds=$1 s=$2 root=$C/$1/tiptoe_s$2 n=$(cat $C/$1/N) flag=--tiptoe-only need
  [ -f $root/prep.done ] && return 0
  wait_for $C/enc/$ds.done $C/enc/$ds.fail || { touch $root.fail; return 1; }
  mkdir -p $root; ln -sfn $C/enc/encodings $root/encodings
  [ -e $root/inputs ] && mv $root/inputs $root/inputs.partial.$(date +%s)
  [ $s = 1 ] && flag= && need=$(( n * 1010 / 1000000000 + 10 )) || need=$(( n * 240 / 1000000000 + 10 ))
  wait_disk $need "prepare $ds s$s"
  log "$ds s$s prepare (k-means seed $((1233 + s)), cores $3)"
  OMP_NUM_THREADS=12 OPENBLAS_NUM_THREADS=12 MKL_NUM_THREADS=12 taskset -c $3 $PY -u $C/src/prepare_seeded.py --root $root \
    --dataset $ds --clusters $(cat $C/$ds/CLUSTERS) --threads 12 --seed $((1233 + s)) $flag > $C/$ds/logs/prep_s$s.log 2>&1 \
    && touch $root/prep.done && log "$ds s$s prepared" || { log "$ds s$s prepare FAIL"; touch $root.fail; return 1; }
}

prep_slot() { for ds in $DSETS; do prep $ds $1 $2; done; }

graph() {
  local ds=$1 in=$C/$1/tiptoe_s1/inputs/$1 n=$(cat $C/$1/N)
  [ -f $C/$ds/graph.done ] && return 0
  wait_for $C/$ds/tiptoe_s1/prep.done $C/$ds/tiptoe_s1.fail || { touch $C/$ds/graph.fail; return 1; }
  wait_disk $(( n * 1000 / 1000000000 + 10 )) "graph $ds"
  log "$ds pacmann graph"
  (cd $in && taskset -c 76-91 $OLD/bin/pacmann_graph -input $in/pacmann_documents.fvecs -n $n) > $C/$ds/logs/graph.log 2>&1 \
    && [ -f $in/pacmann_documents_${n}_192_32_graph.npy ] && touch $C/$ds/graph.done && log "$ds graph done" \
    || { log "$ds graph FAIL"; touch $C/$ds/graph.fail; return 1; }
}

pacmann() {  # the released search binary, walk seeds 1-3 at once
  local ds=$1 in=$C/$1/tiptoe_s1/inputs/$1 n=$(cat $C/$1/N) s
  [ -f $C/$ds/pacmann.done ] && return 0
  wait_for $C/$ds/graph.done $C/$ds/graph.fail || { touch $C/$ds/pacmann.fail; return 1; }
  log "$ds pacmann runs"
  for s in 1 2 3; do
    local out=$C/$ds/pacmann_s$s cs=$((92 + 8 * (s - 1)))
    mkdir -p $out; [ -f $out/DONE ] && continue
    ( cd $out && GOMAXPROCS=8 OMP_NUM_THREADS=8 taskset -c $cs-$((cs + 7)) $OLD/bin/pacmann -n $n -d 192 -m 32 -k 100 -q 400 \
        -input $in/pacmann_documents.fvecs -query $in/pacmann_queries.fvecs -output $out/rankings.txt -report $out/cost_report.txt \
        -step 20 -parallel 3 -rtt 0 -seed $s > $out/run.log 2>&1 && touch $out/DONE ) &
  done
  wait
  for s in 1 2 3; do [ -f $C/$ds/pacmann_s$s/DONE ] || { log "$ds pacmann s$s FAIL"; touch $C/$ds/pacmann.fail; return 1; }; done
  touch $C/$ds/pacmann.done; log "$ds pacmann done"
}

pacmann_chain() { for ds in $DSETS; do graph $ds; pacmann $ds; done; }

tiptoe_run() {  # ds seed slot
  local ds=$1 s=$2 root=$C/$1/tiptoe_s$2 off=$((30000 + 100 * $3)) cores=$((8 * $3))-$((8 * $3 + 7))
  [ -f $root/tiptoe.done ] && return 0
  wait_for $root/prep.done $root.fail || { touch $root.tfail; return 1; }
  [ -e $root/tiptoe_results ] && mv $root/tiptoe_results $root/tiptoe_results.partial.$(date +%s)
  log "$ds s$s tiptoe run (slot $3, cores $cores, port offset $off)"
  ( cd $root && env GOMAXPROCS=8 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 TIPTOE_PORT_OFFSET=$off \
      MATCHED_INPUT=$root/inputs/$ds MATCHED_OUTPUT=$root/tiptoe_results \
      taskset -c $cores $TT -test.run '^TestMatchedBaseline$' -test.v -test.timeout 14h ) > $C/$ds/logs/tiptoe_s$s.log 2>&1 \
    || { log "$ds s$s tiptoe run FAIL"; touch $root.tfail; return 1; }
  $PY $B/tiptoe_rankings.py $root && touch $root/tiptoe.done && log "$ds s$s tiptoe done" || { log "$ds s$s rankings FAIL"; touch $root.tfail; }
}

tiptoe_slot() { for j in $JOBS; do claim run_$j && tiptoe_run ${j%_s*} ${j##*_s} $1; done; }

score() {
  local ds=$1 s
  for s in 1 2 3; do wait_for $C/$ds/tiptoe_s$s/tiptoe.done $C/$ds/tiptoe_s$s.tfail || { log "$ds score skipped"; return 1; }; done
  wait_for $C/$ds/pacmann.done $C/$ds/pacmann.fail || { log "$ds score skipped"; return 1; }
  log "$ds score"
  CUDA_VISIBLE_DEVICES=$GPU0 $CE -u $(scorer $ds) $C/$ds/quality \
    $(for s in 1 2 3; do echo tiptoe_s$s=$C/$ds/tiptoe_s$s/rankings.txt pacmann_s$s=$C/$ds/pacmann_s$s/rankings.txt; done) \
    > $C/$ds/logs/score.log 2>&1 && { touch $C/$ds/score.done; log "$ds score done"; } || log "$ds score FAIL"
}

log "launch pid $$"
setup || { log "setup FAIL"; exit 1; }
( for ds in $DSETS; do encode $ds; done ) &
prep_slot 1 40-51 & prep_slot 2 52-63 & prep_slot 3 64-75 &
pacmann_chain &
for i in 0 1 2 3 4; do tiptoe_slot $i & done
for ds in $DSETS; do score $ds & done
wait
$PY $C/src/agg_beir5.py > $C/logs/agg.log 2>&1 || log "aggregate FAIL"
log "ALL DONE"; touch $C/ALL_DONE
