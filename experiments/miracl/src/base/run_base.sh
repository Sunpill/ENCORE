#!/bin/bash
# MIRACL-en Table IV rows of Tiptoe and PACMANN: the released pipelines (TAS-B encoder; Tiptoe k-means seeds 1234-1236,
# PACMANN walk seeds 1-3) and our adaptations (COURIER's DenseOn vectors; the same seeds), with the scripts and binaries
# the BEIR corpora used, copied by src/patch_miracl.py. Tiptoe clusters: 64*ceil(1280*N/2681468/64) = 15,744. All six
# Tiptoe runs are the private protocol, checked against their plaintext oracles. 799 dev queries; no 768-d rows (S11).
# The order follows RAM: every heavy step reserves its estimated peak in the ledger (lib.sh) before it starts.
# usage: setsid nohup bash src/run_base.sh > /dev/null 2>&1 < /dev/null &   (restart-safe)
set -uo pipefail
source /encore/archive/miracl/base/src/lib.sh
TT=$R/seeds_pacimg_1103/build/tiptoe_ports.test
MODEL=$OLD/hf_cache/hub/models--sentence-transformers--msmarco-distilbert-base-tas-b/snapshots/b12d9352e776979147078a8975a4885042984fd1
FIXED=$R/baseline_x3_0927/bin/pacmann_fixed
CL=15744
# The two preparations run side by side, one per NUMA node; the private runs float.
T0="OMP_NUM_THREADS=64 OPENBLAS_NUM_THREADS=64 MKL_NUM_THREADS=64"
T1="OMP_NUM_THREADS=60 OPENBLAS_NUM_THREADS=60 MKL_NUM_THREADS=60"

encode() {  # twelve shards, two per GPU, one tokenizing core each (44-55)
  local k g=(0 0 1 1 3 3 5 5 6 6 7 7)
  for k in $(seq 0 11); do
    DISK=110 OUT=$B/tasb/encodings/miracl/shard$k job tasb_$k 4 env CUDA_VISIBLE_DEVICES=$(uuid ${g[$k]}) $PY -u $B/src/encode_tasb_miracl.py \
      --root $B/tasb --model $MODEL --revision ${MODEL##*/} --dataset miracl --shard $k --shards 12 --cpu $((44 + k)) &
  done
  wait
  job tasb_verify 2 $PY $B/src/verify_enc_miracl.py $B/tasb/encodings/miracl $ROOT/prepared
}

rel_prep() {  # seed: seed 1 also writes PACMANN's PCA-192 inputs
  local s=$1 root=$B/rel/tiptoe_s$1 flag=--tiptoe-only
  [ $s = 1 ] && flag=
  mkdir -p $root; ln -sfn $B/tasb/encodings $root/encodings
  DISK=$([ $s = 1 ] && echo 45 || echo 15) OUT=$root/inputs job rel_prep_s$s 230 env $T1 taskset -c 32-39,44-63,96-127 $PY -u $B/src/prepare_seeded_miracl.py \
    --root $root --dataset miracl --clusters $CL --threads 60 --seed $((1233 + s)) $flag
}

ad_prep() {
  local s=$1
  DISK=15 OUT=$B/ad/tiptoe_s$s/inputs job ad_prep_s$s 180 env $T0 taskset -c 0-31,64-95 $PY -u $B/src/adapt_prep_tiptoe.py \
    $B/ad/tiptoe_s$s/inputs --clusters $CL --threads 64 --seed $((1233 + s))
}

tiptoe() {  # name root inputs port_slot
  local name=$1 root=$2 in=$3
  wait_done ${name/_tt_/_prep_}
  OUT=$root/tiptoe_results job $name 180 bash -c "cd $root && exec env GOMAXPROCS=16 GOMEMLIMIT=170GiB \
    TIPTOE_PORT_OFFSET=$((40000 + 100 * $4)) MATCHED_INPUT=$in MATCHED_OUTPUT=$root/tiptoe_results \
    $TT -test.run '^TestMatchedBaseline\$' -test.v -test.timeout 30h" \
    && job ${name}_rank 2 $PY $B/src/tiptoe_rankings_miracl.py $root $in/tiptoe_plaintext_oracle.json
}

pac_graph() {  # name binary inputs_dir
  DISK=45 job $1 70 bash -c "cd $3 && exec env PACMANN_GRAPH_THREADS=16 GOMAXPROCS=16 OMP_NUM_THREADS=16 $2 -input $3/pacmann_documents.fvecs -n $N"
}

pac_run() {  # name binary inputs_dir out_dir seed
  mkdir -p $4
  job $1 150 bash -c "cd $4 && exec env GOMAXPROCS=8 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 \
    PACMANN_DIAG_REPORT=$4/diag.json PACMANN_CPU_REPORT=$4/cpu_report.json $2 -n $N -d 192 -m 32 -k 100 -q $NQ \
    -input $3/pacmann_documents.fvecs -query $3/pacmann_queries.fvecs -output $4/rankings.txt -report $4/cost_report.txt \
    -step 20 -parallel 3 -rtt 0 -seed $5"
}

score() {  # name quality_dir tag=job=rankings ...: waits for every job, then the 17M cross-encoder on GPU 1
  local name=$1 q=$2 a tag j path arms=; shift 2
  for a in "$@"; do IFS== read tag j path <<< "$a"; wait_done $j; arms="$arms $tag=$path"; done
  job $name 20 env CUDA_VISIBLE_DEVICES=$(uuid 1) $CE -u $B/src/score_x3_miracl.py $q $arms
}

log "launch pid $$"
job patch 1 $PY $B/src/patch_miracl.py $B/src || exit 1
[ -e $DATA/miracl ] || ln -s $ROOT/data $DATA/miracl
( for s in 1 2 3; do ad_prep $s || break; done ) &
( encode && for s in 1 2 3; do rel_prep $s || break; done ) &
for s in 1 2 3; do
  tiptoe ad_tt_s$s $B/ad/tiptoe_s$s $B/ad/tiptoe_s$s/inputs $((s + 2)) &
  tiptoe rel_tt_s$s $B/rel/tiptoe_s$s $B/rel/tiptoe_s$s/inputs/miracl $((s - 1)) &
done
( DISK=30 OUT=$B/ad/pac192 job ad_pac_prep 40 $PY -u $B/src/adapt_prep_pacmann192.py $B/ad/pac192 \
  && pac_graph ad_pac_graph $R/pacmann_pca192_0923/pacmann_graph $B/ad/pac192 \
  && for s in 1 2 3; do pac_run ad_pac_s$s $FIXED $B/ad/pac192 $B/ad/pacmann_s$s $s & done; wait ) &
( wait_done rel_prep_s1 && pac_graph rel_pac_graph $OLD/bin/pacmann_graph $B/rel/tiptoe_s1/inputs/miracl \
  && for s in 1 2 3; do pac_run rel_pac_s$s $OLD/bin/pacmann $B/rel/tiptoe_s1/inputs/miracl $B/rel/pacmann_s$s $s & done; wait ) &
score ad_score_pac $B/ad/quality_pac $(for s in 1 2 3; do echo pac192_s$s=ad_pac_s$s=$B/ad/pacmann_s$s/rankings.txt; done) &
score ad_score_tt $B/ad/quality_tt $(for s in 1 2 3; do echo tiptoe_s$s=ad_tt_s${s}_rank=$B/ad/tiptoe_s$s/rankings.txt; done) &
score rel_score_pac $B/rel/quality_pac $(for s in 1 2 3; do echo pacmann_s$s=rel_pac_s$s=$B/rel/pacmann_s$s/rankings.txt; done) &
score rel_score_tt $B/rel/quality_tt $(for s in 1 2 3; do echo tiptoe_s$s=rel_tt_s${s}_rank=$B/rel/tiptoe_s$s/rankings.txt; done) &
wait
log "ALL DONE"
