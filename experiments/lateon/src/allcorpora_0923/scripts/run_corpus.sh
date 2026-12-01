#!/bin/bash
# One corpus end to end.
#
# /encore has far less free space than a whole LateOn index pair needs, so this never holds a
# whole corpus on disk. Encoders (GPUs 1,2,3,5) stream chunks with a free-space floor; the consumer
# takes one ~425-450k document shard at a time, builds it at 1 bit and at 2 bits, searches each
# right away, records the measured index size, then deletes the index and the chunks. Peak is one
# shard, not one corpus. Merging the saved per-shard top-100 by MaxSim is the same arithmetic the
# NQ run did in a single process.
#
# Builds run strictly one at a time and thread-capped: parallel builds once stalled a 75 s shard
# for 35 minutes through thread oversubscription.
set -u
DS=$1
NDOCS=$2
BASE=/encore/runs/lateon_allcorpora_0923
P=/encore/base/micromamba/envs/encbench/bin/python
export HF_HOME=/encore/base/hf_cache
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

CHUNK=25000
CHUNK_COUNT=$(( (NDOCS + CHUNK - 1) / CHUNK ))
SHARDS=$(( (NDOCS + 449999) / 450000 ))
PER=$(( (CHUNK_COUNT + SHARDS - 1) / SHARDS ))
ENC_GPUS=(1 2 3 5)
ENC_N=${#ENC_GPUS[@]}
BUILD_GPU=7
MIN_FREE=20

# GPU 4 is unhealthy (nvidia-smi reports [N/A]) and CUDA SKIPS it when enumerating, so CUDA device
# N stops matching nvidia-smi index N above 4: CUDA_VISIBLE_DEVICES=5 actually lands on nvidia-smi
# GPU 6, which belongs to another agent. CUDA_DEVICE_ORDER=PCI_BUS_ID does not repair this. Select
# by UUID instead, which is unambiguous, and verify placement after launch.
uuid_of () { nvidia-smi --query-gpu=index,uuid --format=csv,noheader | awk -F', ' -v i="$1" '$1==i{print $2}'; }
for g in "${ENC_GPUS[@]}" "$BUILD_GPU"; do
  [ -n "$(uuid_of "$g")" ] || { echo "no uuid for GPU $g"; exit 1; }
done
BUILD_UUID=$(uuid_of "$BUILD_GPU")

W=$BASE/work/$DS
C=$W/chunks
mkdir -p "$C" "$BASE/logs/$DS"
LOG=$BASE/logs/$DS

free_gib () { df -B1 --output=avail /encore | tail -1 | awk '{printf "%.2f", $1/1073741824}'; }
note () { echo "[$(date +%H:%M:%S)] $* | free=$(free_gib) GiB" | tee -a "$LOG/driver.log"; }

note "START $DS docs=$NDOCS chunks=$CHUNK_COUNT shards=$SHARDS per=$PER enc_gpus=${ENC_GPUS[*]} build_gpu=$BUILD_GPU"
date +%s > "$W/encode_started_at"

: > "$W/gpu_assignment.txt"
for i in $(seq 0 $((ENC_N - 1))); do
  G=${ENC_GPUS[$i]}; U=$(uuid_of "$G")
  CUDA_VISIBLE_DEVICES=$U nohup "$P" -u "$BASE/scripts/lateon_encode_shard.py" \
    "$DS" "$C" --shard "$i" --shards "$ENC_N" --min-free-gib "$MIN_FREE" \
    > "$LOG/enc_$i.log" 2>&1 &
  echo "encoder $i pid $! intended_gpu $G uuid $U" >> "$W/gpu_assignment.txt"
done
echo "build/search intended_gpu $BUILD_GPU uuid $BUILD_UUID" >> "$W/gpu_assignment.txt"
note "encoders launched"

# Verify each encoder actually materialised on the GPU it was told to use.
sleep 90
nvidia-smi --query-compute-apps=pid,gpu_uuid --format=csv,noheader > "$W/gpu_observed.txt"
while read -r _ i _ pid _ g _ u; do
  obs=$(awk -F', ' -v p="$pid" '$1==p{print $2}' "$W/gpu_observed.txt")
  if [ "$obs" != "$u" ]; then
    note "GPU PLACEMENT MISMATCH encoder $i pid $pid wanted GPU $g ($u) got ${obs:-none} - aborting"
    kill -9 $(awk '{print $3}' "$W/gpu_assignment.txt" | head -n $ENC_N) 2>/dev/null
    exit 1
  fi
  note "encoder $i pid $pid verified on GPU $g"
done < <(grep '^encoder' "$W/gpu_assignment.txt")

for j in $(seq 0 $((SHARDS - 1))); do
  LO=$(( j * PER ))
  HI=$(( (j + 1) * PER )); [ $HI -gt $CHUNK_COUNT ] && HI=$CHUNK_COUNT
  [ $LO -ge $HI ] && continue
  printf -v JJ '%02d' $j

  while :; do
    MISSING=0
    for c in $(seq $LO $((HI - 1))); do
      printf -v CC '%06d' $c
      [ -f "$C/chunk_$CC.npz" ] || { MISSING=$((MISSING + 1)); }
    done
    [ $MISSING -eq 0 ] && break
    sleep 20
  done
  note "shard $JJ chunks [$LO,$HI) ready"

  for B in 1 2; do
    CUDA_VISIBLE_DEVICES=$BUILD_UUID "$P" -u "$BASE/scripts/build_shard.py" "$C" \
      "$W/idx_b${B}_$JJ" "$W/shardinfo_b${B}_$JJ.json" \
      --chunk-count "$CHUNK_COUNT" --shards "$SHARDS" --shard "$j" --nbits "$B" --threads 32 \
      >> "$LOG/build_b$B.log" 2>&1 || { note "BUILD FAILED shard $JJ b$B"; exit 1; }
    CUDA_VISIBLE_DEVICES=$BUILD_UUID "$P" -u "$BASE/scripts/shard_search.py" "$DS" \
      "$W/idx_b${B}_$JJ" "$W/hits_b${B}_shard_$JJ.json" --nbits "$B" --k-shard 100 \
      >> "$LOG/search_b$B.log" 2>&1 || { note "SEARCH FAILED shard $JJ b$B"; exit 1; }
    rm -rf "$W/idx_b${B}_$JJ"
    note "shard $JJ b$B built+searched+index removed"
  done

  for c in $(seq $LO $((HI - 1))); do
    printf -v CC '%06d' $c
    rm -f "$C/chunk_$CC.npz"
  done
  note "shard $JJ chunks deleted"
done

wait
date +%s > "$W/encode_finished_at"
note "all shards done; encoders joined"

for B in 1 2; do
  "$P" -u "$BASE/scripts/merge_score.py" "$DS" "$W" "$BASE/results/${DS}_b${B}.json" \
    --nbits "$B" --shards "$SHARDS" --k-shard 100 --assert-nq >> "$LOG/merge.log" 2>&1 \
    || { note "MERGE FAILED b$B"; exit 1; }
done
rm -rf "$C"
note "DONE $DS"
