#!/bin/bash
# Chain C: per corpus, after its encode: finalize (3 runs) -> search (3 runs) -> per-query files -> cleanup.
# NQ keeps its indexes and starts the geometry chain, which deletes them when it is done.
# usage: cx_chain_post.sh dataset [dataset ...]
set -u
source /encore/runs/colbert_x3_0930/src/cx_env.sh
cd $CX_ROOT
CPUS=46-47,110-111
SIBLING=/encore/shared/jobs/quality_seeds_0930.md
PUBLISHED=/encore/runs/eval_0916/fast_native_parallel_run_1789555608/completed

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

pick_gpu() {
  local best="" bestfree=-1 uuid used free list="$GPU5 $GPU6"
  gpu7_allowed && list="$list $GPU7"
  for uuid in $list; do
    used=$(nvidia-smi --query-gpu=uuid,memory.used --format=csv,noheader,nounits | grep "$uuid" | awk -F', ' '{print $2}')
    free=$((46068 - used))
    if [ $free -gt $bestfree ]; then bestfree=$free; best=$uuid; fi
  done
  echo $best
}

fail() {
  echo "$(date -Is) $1" | tee -a logs/chain_post.log work/$2/markers/post.FAILED
  exit 1
}

search_one() {
  local d=$1 r=$2 gpu=$3 out=results/$1/run$2 cmp="" try
  [ -f $out/SEARCH_COMPLETE.json ] && return 0
  [ $r = 1 ] && cmp="--compare $PUBLISHED/$d/search/RESULTS.json"
  for try in 1 2 3; do
    echo "$(date -Is) search $d r$r try $try on $gpu" >> logs/chain_post.log
    $CX_SRC/cx_run.sh ${d}_search_r${r}_t$try $gpu $CPUS cx_search.py --index $CX_ROOT/work/$d/r$r/index \
      --out $CX_ROOT/$out $cmp && return 0
    sleep 90
    gpu=$(pick_gpu)
  done
  return 1
}

for d in "$@"; do
  mkdir -p work/$d/markers results/$d
  [ -f work/$d/markers/post.done ] && continue
  until [ -f work/$d/markers/encode.done ]; do
    [ -f work/$d/markers/encode.FAILED ] && fail "encode failed, post not started" $d
    [ -f work/STOP ] && { echo "STOP file present"; exit 9; }
    sleep 30
  done
  echo "$(date -Is) post start $d" >> logs/chain_post.log
  pids=""
  for r in 1 2 3; do
    [ -f work/$d/r$r/index/FINALIZE.json ] && continue
    $CX_SRC/cx_run.sh ${d}_finalize_r$r none $CPUS cx_finalize.py --dataset $d --root $CX_ROOT/work/$d --run $r \
      --codec-dir $CX_ROOT/work/$d/codec_r$r --query-vectors $CX_ROOT/work/$d/codec_r1/query_vectors.npy &
    pids="$pids $!"
  done
  for p in $pids; do wait $p || fail "finalize failed" $d; done
  for r in 1 2 3; do
    [ -f work/$d/r$r/index/FINALIZE.json ] || fail "finalize output missing r$r" $d
    mkdir -p results/$d/run$r
    cp work/$d/r$r/index/{FINALIZE.json,INPUTS.json,ENCODE_COMPLETE.json,INVERT_COMPLETE.json,CODEBOOK.json,chunks_manifest.json} results/$d/run$r/
  done
  echo "$(date -Is) finalize complete $d" >> logs/chain_post.log
  if [ -f work/ENCODE_ALL_DONE ]; then
    search_one $d 1 $GPU5 &
    p1=$!
    search_one $d 2 $GPU6 &
    p2=$!
    wait $p1 || fail "search failed r1" $d
    search_one $d 3 $GPU5 || fail "search failed r3" $d
    wait $p2 || fail "search failed r2" $d
  else
    for r in 1 2 3; do
      search_one $d $r $(pick_gpu) || fail "search failed r$r" $d
    done
  fi
  taskset -c $CPUS $CX_PY $CX_SRC/cx_perquery.py --dataset $d >> logs/${d}_perquery.log 2>&1 || fail "per-query extraction failed" $d
  if [ $d = nq ]; then
    setsid nohup $CX_SRC/cx_chain_geometry.sh >> logs/chain_geometry.out 2>&1 < /dev/null &
  else
    rm -rf $CX_ROOT/work/$d/r1 $CX_ROOT/work/$d/r2 $CX_ROOT/work/$d/r3 $CX_ROOT/work/$d/claims
    echo "$(date -Is) indexes of $d deleted" >> logs/chain_post.log
  fi
  date -Is > work/$d/markers/post.done
  echo "$(date -Is) post complete $d" >> logs/chain_post.log
done
date -Is > work/POST_ALL_DONE
