#!/bin/bash
# Chain B: per corpus: chunk offsets -> three codebooks (in parallel) -> encode once, compress three times.
# usage: cx_chain_encode.sh dataset [dataset ...]
# GPU 5 and 6 always. GPU 7 only when the sibling's registry says COMPLETE + released AND the card is empty.
set -u
source /encore/runs/colbert_x3_0930/src/cx_env.sh
cd $CX_ROOT
WORKER_CPUS=32-43,96-107
W=${CX_WORKERS_PER_GPU:-4}
SIBLING=/encore/shared/jobs/quality_seeds_0930.md

gpu7_allowed() {
  [ -r "$SIBLING" ] || return 1
  grep -E '^Status:' "$SIBLING" | tail -1 | grep -q 'COMPLETE' || return 1
  grep -E '^Resources released:' "$SIBLING" | tail -1 | grep -qi 'released: *yes' || return 1
  local p
  for p in $(nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader | grep "$GPU7" | awk -F', ' '{print $2}'); do
    grep -qs "colbert_x3_0930" /proc/$p/cmdline || return 1
  done
  return 0
}

launch_workers() {
  local d=$1 g=$2 uuid=$3 attempt=$4 k tag
  for k in $(seq 1 $W); do
    tag=${d}_enc_g${g}_k${k}_a${attempt}
    echo $tag >> work/$d/markers/encode_tags
    setsid nohup $CX_SRC/cx_run.sh $tag $uuid $WORKER_CPUS cx_encode.py --dataset $d --root $CX_ROOT/work/$d \
      --worker g${g}k${k} --codec r1=$CX_ROOT/work/$d/codec_r1/codec.npz \
      --codec r2=$CX_ROOT/work/$d/codec_r2/codec.npz --codec r3=$CX_ROOT/work/$d/codec_r3/codec.npz \
      --published-check r1 > /dev/null 2>&1 < /dev/null &
  done
  echo "$(date -Is) launched $W workers for $d on GPU $g ($uuid) attempt $attempt" >> logs/chain_encode.log
}

running_workers() {
  local d=$1 t n=0
  for t in $(cat work/$d/markers/encode_tags 2>/dev/null); do
    [ -f logs/$t.exit ] || n=$((n+1))
  done
  echo $n
}

codec_one() {
  local d=$1 r=$2 gpu=$3 cpus=$4 out=work/$1/codec_r$2 extra=""
  [ -f $out/CODEC_DONE ] && return 0
  rm -rf $CX_ROOT/$out
  [ $r = 1 ] && extra="--queries"
  $CX_SRC/cx_run.sh ${d}_codec_r$r $gpu $cpus cx_codec.py --dataset $d --run $r --out $CX_ROOT/$out $extra
}

for d in "$@"; do
  mkdir -p work/$d/markers
  [ -f work/$d/markers/encode.done ] && continue
  [ -f work/STOP ] && { echo "STOP file present"; exit 9; }
  # workers started by hand (NQ) are waited for before anything else touches the cards
  while [ "$(running_workers $d)" -gt 0 ]; do sleep 30; done
  if [ ! -f work/$d/OFFSETS.json ]; then
    $CX_SRC/cx_run.sh ${d}_offsets none 32-35 cx_offsets.py --dataset $d --out $CX_ROOT/work/$d \
      || { echo "$(date -Is) offsets failed for $d" | tee -a logs/chain_encode.log work/$d/markers/encode.FAILED; exit 1; }
  fi
  third=$GPU5
  gpu7_allowed && third=$GPU7
  codec_one $d 1 $GPU5 32-35 &
  c1=$!
  codec_one $d 2 $GPU6 36-39 &
  c2=$!
  codec_one $d 3 $third 40-43 &
  c3=$!
  bad=0
  wait $c1 || bad=1
  wait $c2 || bad=1
  wait $c3 || bad=1
  [ $bad = 0 ] || { echo "$(date -Is) codec failed for $d" | tee -a logs/chain_encode.log work/$d/markers/encode.FAILED; exit 1; }
  echo "$(date -Is) codecs complete for $d" >> logs/chain_encode.log
  attempt=1
  while true; do
    if $CX_PY $CX_SRC/cx_claims.py --root $CX_ROOT/work/$d --complete >> logs/chain_encode.log 2>&1; then
      date -Is > work/$d/markers/encode.done
      break
    fi
    attempt=$((attempt+1))
    [ $attempt -gt 5 ] && break
    [ -f work/STOP ] && { echo "STOP file present"; exit 9; }
    cx_free_ok || { echo "$(date -Is) free space below floor" | tee -a logs/chain_encode.log work/$d/markers/encode.FAILED; exit 1; }
    $CX_PY $CX_SRC/cx_claims.py --root $CX_ROOT/work/$d --clean >> logs/chain_encode.log 2>&1
    : > work/$d/markers/encode_tags
    g7=0
    launch_workers $d 5 $GPU5 $attempt
    launch_workers $d 6 $GPU6 $attempt
    if gpu7_allowed; then launch_workers $d 7 $GPU7 $attempt; g7=1; fi
    sleep 60
    while [ "$(running_workers $d)" -gt 0 ]; do
      if [ $g7 -eq 0 ] && gpu7_allowed; then launch_workers $d 7 $GPU7 $attempt; g7=1; fi
      [ -f work/STOP ] && { echo "STOP file present"; exit 9; }
      sleep 30
    done
  done
  [ -f work/$d/markers/encode.done ] || { echo "$(date -Is) encode failed for $d" | tee -a logs/chain_encode.log work/$d/markers/encode.FAILED; exit 1; }
  echo "$(date -Is) encode complete for $d" >> logs/chain_encode.log
done
date -Is > work/ENCODE_ALL_DONE
