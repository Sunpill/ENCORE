#!/bin/bash
# One corpus end to end: encode ONCE, build every shard six times (3 runs x 2 bit widths),
# search each build right away, delete the index, delete the chunks after the six builds.
#
# Derived from lateon_allcorpora_0923/scripts/run_corpus.sh. Same shard plan arithmetic, same
# build and search calls. Differences:
#   - 2 encoders (GPU 1, GPU 2, by UUID) instead of 4; build/search on GPU 3.
#   - every shard is built for run 1,2,3 x nbits 1,2. Run 1 = published call (library seed 42),
#     run 2 / run 3 pass seed 43 / 44.
#   - builds are sequential while the encoders run. After the encoders of THIS corpus have exited a
#     second build stream starts on GPU 1 with CPUs 64-95; it stops for good if any build takes
#     more than 3x its solo time.
#   - for NQ and Climate-FEVER the chunks also feed the B2 centroid assignment, and a chunk is
#     deleted only after both consumers are done with it.
#   - free-space floor 80 GiB asserted by every writer.
set -u
DS=$1
NDOCS=$2
B2=${3:-0}
BASE=/encore/runs/lateon_x3_0930
S=$BASE/scripts
P=/encore/base/micromamba/envs/encbench/bin/python
export HF_HOME=/encore/base/hf_cache
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

CHUNK=25000
CHUNK_COUNT=$(( (NDOCS + CHUNK - 1) / CHUNK ))
SHARDS=$(( (NDOCS + 449999) / 450000 ))
PER=$(( (CHUNK_COUNT + SHARDS - 1) / SHARDS ))
U1=GPU-044b7ef2-7bca-5f9f-f195-1fe391e7c57b
U2=GPU-83e09a0c-9f4d-4c2c-e224-c56893d4796e
U3=GPU-2e66e161-cfbb-9bba-06d6-f272f37dbc68
ENC_UUID=("$U1" "$U2")
ENC_CPUS=(64-79 80-95)
ENC_N=2
FLOOR=80
ENC_MIN_FREE=95
ENC_BACKLOG=100

W=$BASE/work/$DS
C=$W/chunks
LOG=$BASE/logs/$DS
B2ROOT=$BASE/work/b2/$DS
mkdir -p "$C" "$LOG" "$W/consumed" "$W/claim" "$W/run1" "$W/run2" "$W/run3" "$BASE/results"

free_gib () { df -B1 --output=avail /encore | tail -1 | awk '{printf "%.2f", $1/1073741824}'; }
note () { echo "[$(date '+%F %H:%M:%S')] $* | free=$(free_gib) GiB" | tee -a "$LOG/driver.log"; }
alive () { local p; for p in "$@"; do kill -0 "$p" 2>/dev/null && return 0; done; return 1; }
task_done () { [ -f "$W/run$2/shardinfo_b$3_$1.json" ] && [ -f "$W/run$2/hits_b$3_shard_$1.json" ]; }
shard_range () { LO=$(( $1 * PER )); HI=$(( ($1 + 1) * PER )); [ $HI -gt $CHUNK_COUNT ] && HI=$CHUNK_COUNT; return 0; }

wait_floor () {
  local waited=0
  while [ "$(df -B1 --output=avail /encore | tail -1)" -lt $(( (FLOOR + 6) * 1073741824 )) ]; do
    [ $(( waited % 600 )) -eq 0 ] && { note "FLOOR: free space below $((FLOOR + 6)) GiB, builder waiting"; touch "$BASE/FLOOR_HIT"; }
    sleep 30; waited=$(( waited + 30 ))
  done
}

# Delete the chunks of every shard whose six builds are done (and, for B2 corpora, whose chunks
# have all been assigned). Idempotent; both build streams call it.
sweep () {
  local j JJ r B c CC ok
  for j in $(seq 0 $((SHARDS - 1))); do
    printf -v JJ '%02d' "$j"
    [ -f "$W/consumed/shard_$JJ" ] && continue
    ok=1
    for r in 1 2 3; do for B in 1 2; do task_done "$JJ" $r $B || ok=0; done; done
    [ $ok -eq 1 ] || continue
    shard_range "$j"
    if [ "$B2" != 0 ]; then
      for c in $(seq $LO $((HI - 1))); do
        printf -v CC '%06d' "$c"
        [ -f "$B2ROOT/assign_done/$CC.json" ] || ok=0
      done
      [ $ok -eq 1 ] || continue
    fi
    for c in $(seq $LO $((HI - 1))); do
      printf -v CC '%06d' "$c"
      touch "$W/consumed/chunk_$CC"
      rm -f "$C/chunk_$CC.npz"
    done
    touch "$W/consumed/shard_$JJ"
    note "shard $JJ chunks [$LO,$HI) deleted"
  done
}

wait_chunks () {
  local j=$1 c CC missing
  shard_range "$j"
  while :; do
    missing=0
    for c in $(seq $LO $((HI - 1))); do
      printf -v CC '%06d' "$c"
      [ -f "$C/chunk_$CC.npz" ] || missing=$(( missing + 1 ))
    done
    [ $missing -eq 0 ] && return 0
    if ! alive "${ENC_PIDS[@]}"; then
      sleep 5
      missing=0
      for c in $(seq $LO $((HI - 1))); do
        printf -v CC '%06d' "$c"
        [ -f "$C/chunk_$CC.npz" ] || missing=$(( missing + 1 ))
      done
      [ $missing -eq 0 ] && return 0
      note "ENCODERS GONE with $missing chunks of shard $j missing"
      return 1
    fi
    sweep
    sleep 20
  done
}

run_task () {
  local WN=$1 GU=$2 CP=$3 j=$4 r=$5 B=$6 JJ RD IDX SEEDARG try
  printf -v JJ '%02d' "$j"
  RD=$W/run$r
  IDX=$W/idx_${WN}_r${r}_b${B}_$JJ
  SEEDARG=""
  [ "$r" = 2 ] && SEEDARG="--seed 43"
  [ "$r" = 3 ] && SEEDARG="--seed 44"
  for try in 1 2 3; do
    wait_floor
    rm -rf "$IDX"
    if CUDA_VISIBLE_DEVICES=$GU taskset -c "$CP" "$P" -u "$S/build_shard.py" "$C" "$IDX" \
         "$RD/shardinfo_b${B}_$JJ.json" --chunk-count "$CHUNK_COUNT" --shards "$SHARDS" \
         --shard "$j" --nbits "$B" --threads 32 --run "$r" --worker "$WN" $SEEDARG \
         >> "$LOG/build_${WN}_r${r}_b$B.log" 2>&1 \
       && CUDA_VISIBLE_DEVICES=$GU taskset -c "$CP" "$P" -u "$S/shard_search.py" "$DS" "$IDX" \
         "$RD/hits_b${B}_shard_$JJ.json" --nbits "$B" --k-shard 100 \
         >> "$LOG/search_${WN}_r${r}_b$B.log" 2>&1; then
      rm -rf "$IDX"
      note "[$WN] shard $JJ run $r b$B built+searched+index removed"
      return 0
    fi
    note "[$WN] TASK FAILED shard $JJ run $r b$B try $try"
    rm -rf "$IDX" "$RD/shardinfo_b${B}_$JJ.json" "$RD/hits_b${B}_shard_$JJ.json"
    sleep 30
  done
  return 1
}

worker () {
  local WN=$1 GU=$2 CP=$3 ORDER=$4 j r B JJ list
  if [ "$ORDER" = forward ]; then list=$(seq 0 $((SHARDS - 1))); else list=$(seq $((SHARDS - 1)) -1 0); fi
  for j in $list; do
    printf -v JJ '%02d' "$j"
    for r in 1 2 3; do
      for B in 1 2; do
        [ -f "$W/FAILED" ] && return 1
        [ "$WN" = B ] && [ -f "$W/STOP_PARALLEL" ] && return 0
        task_done "$JJ" $r $B && continue
        mkdir "$W/claim/r${r}_b${B}_$JJ" 2>/dev/null || continue
        if [ "$WN" = A ]; then
          wait_chunks "$j" || { touch "$W/FAILED"; return 1; }
        fi
        run_task "$WN" "$GU" "$CP" "$j" "$r" "$B" || { touch "$W/FAILED"; return 1; }
        if [ -f "$W/PARALLEL_STARTED" ] && [ ! -f "$W/STOP_PARALLEL" ]; then
          "$P" "$S/slow_check.py" "$W" "$W/run$r/shardinfo_b${B}_$JJ.json" >> "$LOG/slow_check.log" 2>&1
          if [ $? -eq 3 ]; then
            touch "$W/STOP_PARALLEL"
            note "[$WN] build took more than 3x its solo time: second build stream stops after its current task"
          fi
        fi
        sweep
      done
    done
  done
  return 0
}

note "START $DS docs=$NDOCS chunks=$CHUNK_COUNT shards=$SHARDS per=$PER b2=$B2 enc_gpus=1,2 build_gpu=3"
# Never start on top of a previous attempt that is still alive.
STALE=$(pgrep -u "$(id -u)" -f "lateon_x3_0930/scripts/(lateon_encode_shard|b2_assign|build_shard|shard_search)\.py" | tr '\n' ' ')
if [ -n "$STALE" ]; then
  note "REFUSING TO START: processes of this job are still running: $STALE"
  exit 2
fi
rm -f "$W/FAILED"
# stale claims and indexes from an interrupted attempt (nothing of this corpus is running now)
rm -rf "$W"/claim/* "$W"/idx_*
[ -f "$W/encode_started_at" ] || date +%s > "$W/encode_started_at"

: > "$W/gpu_assignment.txt"
ENC_PIDS=()
B2_PIDS=()
for i in $(seq 0 $((ENC_N - 1))); do
  U=${ENC_UUID[$i]}
  if [ ! -f "$W/encoder_$i.done" ]; then
    CUDA_VISIBLE_DEVICES=$U OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 NUMEXPR_NUM_THREADS=8 \
      nohup taskset -c "${ENC_CPUS[$i]}" "$P" -u "$S/lateon_encode_shard.py" "$DS" "$C" \
      --shard "$i" --shards "$ENC_N" --min-free-gib "$ENC_MIN_FREE" --max-backlog-gib "$ENC_BACKLOG" \
      --consumed-dir "$W/consumed" >> "$LOG/enc_$i.log" 2>&1 &
    ENC_PIDS+=($!)
    echo "encoder $i pid $! uuid $U cpus ${ENC_CPUS[$i]}" >> "$W/gpu_assignment.txt"
  fi
  if [ "$B2" != 0 ] && [ ! -f "$B2ROOT/assign_worker_$i.done" ]; then
    # B2=1: codes + residuals under the three seeds, plus the published codec codes as a control.
    # B2=2: codes only under the three seeds (geometry from cell counts; no page store).
    PUB=/encore/runs/lateon_pir_b_0924/work/codec/codec.npz
    [ "$DS" = climate-fever ] && PUB=/encore/runs/lateon_pir_b_0924/work/codec_cf/codec.npz
    if [ "$B2" = 1 ]; then
      CODECARGS="--codec s20260915=$B2ROOT/codec_s20260915/codec.npz --codec s20260916=$B2ROOT/codec_s20260916/codec.npz --codec s20260917=$B2ROOT/codec_s20260917/codec.npz --codes-only pub=$PUB"
    else
      CODECARGS="--codes-only s20260915=$B2ROOT/codec_s20260915/codec.npz --codes-only s20260916=$B2ROOT/codec_s20260916/codec.npz --codes-only s20260917=$B2ROOT/codec_s20260917/codec.npz"
    fi
    CUDA_VISIBLE_DEVICES=$U OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 NUMEXPR_NUM_THREADS=8 \
      nohup taskset -c "${ENC_CPUS[$i]}" "$P" -u "$S/b2_assign.py" --chunks "$C" --out "$B2ROOT" \
      --chunk-count "$CHUNK_COUNT" --documents "$NDOCS" --shard "$i" --shards "$ENC_N" \
      $CODECARGS --floor-gib "$FLOOR" >> "$LOG/b2_assign_$i.log" 2>&1 &
    B2_PIDS+=($!)
    echo "b2assign $i pid $! uuid $U cpus ${ENC_CPUS[$i]}" >> "$W/gpu_assignment.txt"
  fi
done
echo "build/search uuid $U3 cpus 0-31 ; second build stream uuid $U1 cpus 64-95" >> "$W/gpu_assignment.txt"
note "encoders launched: ${ENC_PIDS[*]:-none} ; b2 assigners: ${B2_PIDS[*]:-none}"

# Verify each launched process materialised on the GPU it was told to use (poll up to 300 s).
while read -r kind i _ pid _ u _; do
  obs=""
  for _try in $(seq 1 60); do
    kill -0 "$pid" 2>/dev/null || break
    obs=$(nvidia-smi --query-compute-apps=pid,gpu_uuid --format=csv,noheader | awk -F', ' -v p="$pid" '$1==p{print $2}')
    [ -n "$obs" ] && break
    sleep 5
  done
  if [ "$obs" != "$u" ]; then
    note "GPU PLACEMENT MISMATCH $kind $i pid $pid wanted $u got ${obs:-none} - aborting"
    kill -9 "${ENC_PIDS[@]}" "${B2_PIDS[@]}" 2>/dev/null
    touch "$W/FAILED"
    exit 1
  fi
  note "$kind $i pid $pid verified on $u"
done < <(grep -E '^(encoder|b2assign)' "$W/gpu_assignment.txt")
nvidia-smi --query-compute-apps=pid,gpu_uuid,used_memory --format=csv,noheader > "$W/gpu_observed.txt"

# Second build stream: only after every encoder and assigner of this corpus has exited.
(
  while alive "${ENC_PIDS[@]}" "${B2_PIDS[@]}"; do
    [ -f "$W/FAILED" ] && exit 1
    sleep 15
  done
  [ -f "$W/STOP_PARALLEL" ] && exit 0
  touch "$W/PARALLEL_STARTED"
  note "[B] encoders finished: second build stream starts on GPU 1 (CPUs 64-95)"
  worker B "$U1" 64-95 backward
) &
WB=$!

worker A "$U3" 0-31 forward
RA=$?
if [ $RA -ne 0 ] || [ -f "$W/FAILED" ]; then
  # do not leave encoders or assigners of a failed corpus running behind the next corpus
  touch "$W/FAILED"
  kill "${ENC_PIDS[@]}" "${B2_PIDS[@]}" 2>/dev/null
fi
wait "$WB"
RB=$?
wait
date +%s > "$W/encode_finished_at"
sweep
if [ $RA -ne 0 ] || [ $RB -ne 0 ] || [ -f "$W/FAILED" ]; then
  note "CORPUS FAILED $DS (worker A $RA, worker B $RB)"
  exit 1
fi
for i in $(seq 0 $((ENC_N - 1))); do
  [ -f "$W/encoder_$i.done" ] || { note "encoder $i did not finish"; exit 1; }
  if [ "$B2" != 0 ]; then
    [ -f "$B2ROOT/assign_worker_$i.done" ] || { note "b2 assigner $i did not finish"; exit 1; }
  fi
done
LEFT=$(ls "$C" | wc -l)
[ "$LEFT" -eq 0 ] || { note "chunk directory still holds $LEFT files"; exit 1; }
note "all shards done; encoders joined"

for r in 1 2 3; do
  for B in 1 2; do
    "$P" -u "$S/merge_score.py" "$DS" "$W/run$r" "$BASE/results/${DS}_b${B}_run${r}.json" \
      --nbits "$B" --shards "$SHARDS" --k-shard 100 --assert-nq >> "$LOG/merge.log" 2>&1 \
      || { note "MERGE FAILED run $r b$B"; exit 1; }
  done
done
rmdir "$C"
touch "$W/CORPUS_DONE"
note "DONE $DS"
