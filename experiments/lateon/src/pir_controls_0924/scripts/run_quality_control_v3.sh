#!/bin/bash
# LateOn NQ quality control, v3: same work as v2 but the per-shard encode is spread over the GPUs
# that fell idle when the other session's encoders finished.
#
# Question being answered: does a fresh LateOn re-encode of NQ reproduce the published numbers --
#   2-bit 56.9421 MRR@10 / 61.7294 nDCG@10, 1-bit 54.3728 / 59.5986,
#   266,464,562 tokens, 99.3726 tokens per document, payload 4.96 / 8.93 GiB?
# The other session pricing the PIR layout validates its re-encode on the token count alone, which
# checks the tokenizer and the truncation but not the embeddings.
#
# Disk, not GPU, is the binding constraint: the corpus as fp16 embeddings is 63.5 GiB and another
# session is writing a 44 GiB store on the same filesystem. So exactly one 18-chunk shard window
# exists at a time (about 11.5 GiB) and it is deleted as soon as it has been consumed. Spreading
# that window over several GPUs makes it appear faster; it does not make it bigger.
#
# Every card is chosen BY UUID and every encoder's placement is verified with
# nvidia-smi --query-compute-apps after launch: GPU 4 is unhealthy and CUDA skips it while
# enumerating, so CUDA device N stops matching nvidia-smi index N above 4. A card that already has
# a foreign process is not taken.
set -u
BASE=/encore/runs/lateon_pir_0924
PY=/encore/base/micromamba/envs/encbench/bin/python
FPY=/encore/runs/campaign_0915/native_colbertv2_20260915_221131/faiss_gpu_env/bin/python
export HF_HOME=/encore/base/hf_cache
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

DS=nq
NDOCS=2681468
CHUNK=25000
CHUNK_COUNT=$(( (NDOCS + CHUNK - 1) / CHUNK ))      # 108
SHARDS=$(( (NDOCS + 449999) / 450000 ))             # 6
PER=$(( (CHUNK_COUNT + SHARDS - 1) / SHARDS ))      # 18
CANDIDATES=(1 2 3 5 6 7)
WORK_GPU=7
MIN_FREE=30
BUILD_CPUS=0-31

W=$BASE/work/qc
EMB=$W/emb
LOG=$BASE/logs/qc
mkdir -p "$EMB" "$LOG" "$W/cellcounts" "$BASE/results"

uuid_of () { nvidia-smi --query-gpu=index,uuid --format=csv,noheader | awk -F', ' -v i="$1" '$1==i{print $2}'; }
free_gib () { df -B1 --output=avail /encore | tail -1 | awk '{printf "%.2f", $1/1073741824}'; }
note () { echo "[$(date +%H:%M:%S)] $* | free=$(free_gib) GiB" | tee -a "$LOG/driver.log"; }

# Which cards are free RIGHT NOW. Re-evaluated before every shard window, so a card another agent
# takes mid-run is dropped rather than contended for.
pick_gpus () {
  PICKED=()
  nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader > "$W/busy.txt"
  for g in "${CANDIDATES[@]}"; do
    [ "$g" = "4" ] && continue
    u=$(uuid_of "$g")
    [ -n "$u" ] || continue
    if [ "$(grep -c "$u" "$W/busy.txt")" = "0" ]; then PICKED+=("$g"); fi
  done
}

WORK_UUID=$(uuid_of "$WORK_GPU")
[ -n "$WORK_UUID" ] || { note "no uuid for GPU $WORK_GPU"; exit 1; }
note "START qc v3 candidates=${CANDIDATES[*]} work_gpu=$WORK_GPU chunks=$CHUNK_COUNT shards=$SHARDS per=$PER"

for j in $(seq 0 $((SHARDS - 1))); do
  LO=$(( j * PER )); HI=$(( (j + 1) * PER )); [ $HI -gt $CHUNK_COUNT ] && HI=$CHUNK_COUNT
  [ $LO -ge $HI ] && continue
  printf -v JJ '%02d' $j

  if [ ! -f "$W/hits_b1_shard_$JJ.json" ] || [ ! -f "$W/hits_b2_shard_$JJ.json" ] \
     || [ ! -f "$W/cellcounts/shard_$JJ.npy" ]; then
    MISSING=0
    for c in $(seq $LO $((HI - 1))); do
      printf -v CC '%06d' $c
      [ -f "$EMB/chunk_$CC.npz" ] || MISSING=$((MISSING + 1))
    done
    if [ $MISSING -gt 0 ]; then
      pick_gpus
      N=${#PICKED[@]}
      [ $N -ge 1 ] || { note "no free GPU for shard $JJ - aborting"; exit 1; }
      note "shard $JJ: $MISSING chunks to encode on $N GPU(s): ${PICKED[*]}"
      : > "$W/placement_$JJ.txt"
      SPAN=$(( HI - LO ))
      PIDS=()
      for i in $(seq 0 $((N - 1))); do
        A=$(( LO + i * SPAN / N )); B=$(( LO + (i + 1) * SPAN / N ))
        [ $A -ge $B ] && continue
        G=${PICKED[$i]}; U=$(uuid_of "$G")
        CUDA_VISIBLE_DEVICES=$U nohup "$PY" -u "$BASE/scripts/lateon_encode_range.py" \
          "$DS" "$EMB" --chunk-lo "$A" --chunk-hi "$B" --min-free-gib "$MIN_FREE" \
          > "$LOG/enc_${JJ}_$i.log" 2>&1 &
        PIDS+=("$!")
        echo "part $i $! $A $B $G $U" >> "$W/placement_$JJ.txt"
      done
      sleep 75
      nvidia-smi --query-compute-apps=pid,gpu_uuid --format=csv,noheader > "$W/observed_$JJ.txt"
      BAD=0
      while read -r _ i pid a b g u; do
        obs=$(awk -F', ' -v p="$pid" '$1==p{print $2}' "$W/observed_$JJ.txt")
        if [ -z "$obs" ]; then
          note "shard $JJ part $i pid $pid not on any GPU (may have finished chunks $a-$b early)"
        elif [ "$obs" != "$u" ]; then
          note "GPU PLACEMENT MISMATCH shard $JJ part $i pid $pid wanted $u got $obs"
          BAD=1
        else
          note "shard $JJ part $i pid $pid verified on GPU $g"
        fi
      done < <(grep '^part' "$W/placement_$JJ.txt")
      if [ $BAD -ne 0 ]; then
        kill -9 "${PIDS[@]}" 2>/dev/null
        note "aborting on placement mismatch"
        exit 1
      fi
      FAIL=0
      for p in "${PIDS[@]}"; do wait "$p" || FAIL=1; done
      [ $FAIL -eq 0 ] || { note "ENCODE FAILED shard $JJ"; exit 1; }
      for c in $(seq $LO $((HI - 1))); do
        printf -v CC '%06d' $c
        [ -f "$EMB/chunk_$CC.npz" ] || { note "shard $JJ chunk $CC missing after encode"; exit 1; }
      done
      note "shard $JJ encoded (all $SPAN chunks present)"
    else
      note "shard $JJ chunks already present"
    fi
  fi

  for B in 2 1; do
    if [ ! -f "$W/hits_b${B}_shard_$JJ.json" ]; then
      CUDA_VISIBLE_DEVICES=$WORK_UUID taskset -c $BUILD_CPUS "$PY" -u "$BASE/scripts/build_shard.py" "$EMB" \
        "$W/idx_b${B}_$JJ" "$W/shardinfo_b${B}_$JJ.json" \
        --chunk-count "$CHUNK_COUNT" --shards "$SHARDS" --shard "$j" --nbits "$B" --threads 32 \
        >> "$LOG/build_b$B.log" 2>&1 || { note "BUILD FAILED shard $JJ b$B"; exit 1; }
      CUDA_VISIBLE_DEVICES=$WORK_UUID taskset -c $BUILD_CPUS "$PY" -u "$BASE/scripts/shard_search.py" "$DS" \
        "$W/idx_b${B}_$JJ" "$W/hits_b${B}_shard_$JJ.json" --nbits "$B" --k-shard 100 \
        >> "$LOG/search_b$B.log" 2>&1 || { note "SEARCH FAILED shard $JJ b$B"; exit 1; }
      rm -rf "$W/idx_b${B}_$JJ"
      note "shard $JJ b$B built+searched+index removed"
    fi
  done

  # Second, independent page directory. The two sessions' codebooks differ (faiss spherical
  # k-means at 131,072 centroids is not bit-reproducible from the same seed), and the padded-page
  # geometry is a function of the per-cell token counts, so the Stage-1 bucket count inherits that.
  # cell_token_counts is one megabyte and needs no store. Runs BEFORE the embeddings are deleted.
  CUDA_VISIBLE_DEVICES=$WORK_UUID taskset -c $BUILD_CPUS "$FPY" -u "$BASE/scripts/count_cells.py" \
    "$EMB" "$BASE/work/index/codec.npz" "$W/cellcounts/shard_$JJ.npy" --lo "$LO" --hi "$HI" \
    >> "$LOG/cellcounts.log" 2>&1 || { note "CELL COUNT FAILED shard $JJ"; exit 1; }
  note "shard $JJ cell counts accumulated"

  for c in $(seq $LO $((HI - 1))); do
    printf -v CC '%06d' $c
    rm -f "$EMB/chunk_$CC.npz"
  done
  note "shard $JJ embeddings deleted"
done

for B in 1 2; do
  "$PY" -u "$BASE/scripts/merge_score.py" "$DS" "$W" "$BASE/results/qc_plaid_b${B}.json" \
    --nbits "$B" --shards "$SHARDS" --k-shard 100 --assert-nq >> "$LOG/merge.log" 2>&1 \
    || { note "MERGE FAILED b$B"; exit 1; }
  note "merged b$B"
done
rm -rf "$EMB"
note "QUALITY CONTROL DONE"
touch "$W/QC_DONE"
