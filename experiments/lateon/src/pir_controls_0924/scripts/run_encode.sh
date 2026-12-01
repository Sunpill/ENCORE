#!/bin/bash
# LateOn NQ re-encode -> native chunks, with the PyLate PLAID quality control in the same pass.
#
# The LateOn token encodings were deleted, so everything is rebuilt. The corpus never fits on
# disk as fp16 embeddings (266.5M tokens x 256 B = 63.5 GiB), so encoders stream chunks with a
# free-space floor and the consumer deletes each 18-chunk shard's embeddings as soon as BOTH
# consumers are done with it:
#   1. the PyLate PLAID control (build -> search -> delete index), which must reproduce the
#      published 56.9421 MRR@10 / 61.7294 nDCG@10 at 2 bits, and
#   2. assign_pack, which writes the native codes/residual chunks the PIR page layout needs.
#
# GPU 4 is unhealthy and CUDA SKIPS it while enumerating, so CUDA device N stops matching
# nvidia-smi index N above 4. Cards are selected BY UUID and the placement of every encoder is
# verified against nvidia-smi --query-compute-apps after launch.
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
ENC_GPUS=(1 2 3 5)
ENC_N=${#ENC_GPUS[@]}
PLAID_GPU=7
ASSIGN_GPU=6
MIN_FREE=30

W=$BASE/work
EMB=$W/emb
IDX=$W/index
LOG=$BASE/logs
mkdir -p "$EMB" "$IDX" "$LOG" "$BASE/results"

uuid_of () { nvidia-smi --query-gpu=index,uuid --format=csv,noheader | awk -F', ' -v i="$1" '$1==i{print $2}'; }
free_gib () { df -B1 --output=avail /encore | tail -1 | awk '{printf "%.2f", $1/1073741824}'; }
note () { echo "[$(date +%H:%M:%S)] $* | free=$(free_gib) GiB" | tee -a "$LOG/driver.log"; }

for g in "${ENC_GPUS[@]}" "$PLAID_GPU" "$ASSIGN_GPU"; do
  [ "$g" = "4" ] && { note "refusing GPU 4"; exit 1; }
  U=$(uuid_of "$g"); [ -n "$U" ] || { note "no uuid for GPU $g"; exit 1; }
  FOREIGN=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -c "$U")
  [ "$FOREIGN" = "0" ] || { note "GPU $g already has $FOREIGN process(es) - not taking it"; exit 1; }
done
PLAID_UUID=$(uuid_of "$PLAID_GPU")
ASSIGN_UUID=$(uuid_of "$ASSIGN_GPU")
note "START docs=$NDOCS chunks=$CHUNK_COUNT shards=$SHARDS per=$PER enc=${ENC_GPUS[*]} plaid=$PLAID_GPU assign=$ASSIGN_GPU"

# ---- codebook sample (same rows and seed as the published ColBERTv2 NQ codebook) ----
if [ ! -f "$IDX/CODEBOOK.json" ]; then
  CUDA_VISIBLE_DEVICES=$PLAID_UUID "$PY" -u "$BASE/scripts/sample_encode.py" "$DS" "$W/sample" \
    > "$LOG/sample_encode.log" 2>&1 || { note "SAMPLE ENCODE FAILED"; exit 1; }
  note "sample encoded: $(tail -1 "$LOG/sample_encode.log")"
  CUDA_VISIBLE_DEVICES=$PLAID_UUID "$FPY" -u "$BASE/scripts/make_codebook.py" "$DS" "$W/sample" "$IDX" \
    > "$LOG/make_codebook.log" 2>&1 || { note "CODEBOOK FAILED"; exit 1; }
  note "codebook: $(tail -1 "$LOG/make_codebook.log")"
fi

# ---- encoders ----
: > "$W/gpu_assignment.txt"
for i in $(seq 0 $((ENC_N - 1))); do
  G=${ENC_GPUS[$i]}; U=$(uuid_of "$G")
  CUDA_VISIBLE_DEVICES=$U nohup "$PY" -u "$BASE/scripts/lateon_encode_shard.py" \
    "$DS" "$EMB" --shard "$i" --shards "$ENC_N" --min-free-gib "$MIN_FREE" \
    > "$LOG/enc_$i.log" 2>&1 &
  echo "encoder $i pid $! intended_gpu $G uuid $U" >> "$W/gpu_assignment.txt"
done
echo "plaid intended_gpu $PLAID_GPU uuid $PLAID_UUID" >> "$W/gpu_assignment.txt"
echo "assign intended_gpu $ASSIGN_GPU uuid $ASSIGN_UUID" >> "$W/gpu_assignment.txt"
note "encoders launched"

sleep 120
nvidia-smi --query-compute-apps=pid,gpu_uuid --format=csv,noheader > "$W/gpu_observed.txt"
while read -r _ i _ pid _ g _ u; do
  obs=$(awk -F', ' -v p="$pid" '$1==p{print $2}' "$W/gpu_observed.txt")
  if [ "$obs" != "$u" ]; then
    note "GPU PLACEMENT MISMATCH encoder $i pid $pid wanted GPU $g ($u) got ${obs:-none} - aborting"
    kill -9 $(awk '/^encoder/{print $4}' "$W/gpu_assignment.txt") 2>/dev/null
    exit 1
  fi
  note "encoder $i pid $pid verified on GPU $g uuid $u"
done < <(grep '^encoder' "$W/gpu_assignment.txt")

# ---- per shard: PLAID control, then assign+pack, then drop the embeddings ----
for j in $(seq 0 $((SHARDS - 1))); do
  LO=$(( j * PER )); HI=$(( (j + 1) * PER )); [ $HI -gt $CHUNK_COUNT ] && HI=$CHUNK_COUNT
  [ $LO -ge $HI ] && continue
  printf -v JJ '%02d' $j
  while :; do
    MISSING=0
    for c in $(seq $LO $((HI - 1))); do
      printf -v CC '%06d' $c
      [ -f "$EMB/chunk_$CC.npz" ] || MISSING=$((MISSING + 1))
    done
    [ $MISSING -eq 0 ] && break
    sleep 20
  done
  note "shard $JJ chunks [$LO,$HI) ready"

  for B in 2 1; do
    if [ ! -f "$W/hits_b${B}_shard_$JJ.json" ]; then
      CUDA_VISIBLE_DEVICES=$PLAID_UUID "$PY" -u "$BASE/scripts/build_shard.py" "$EMB" \
        "$W/idx_b${B}_$JJ" "$W/shardinfo_b${B}_$JJ.json" \
        --chunk-count "$CHUNK_COUNT" --shards "$SHARDS" --shard "$j" --nbits "$B" --threads 32 \
        >> "$LOG/build_b$B.log" 2>&1 || { note "PLAID BUILD FAILED shard $JJ b$B"; exit 1; }
      CUDA_VISIBLE_DEVICES=$PLAID_UUID "$PY" -u "$BASE/scripts/shard_search.py" "$DS" \
        "$W/idx_b${B}_$JJ" "$W/hits_b${B}_shard_$JJ.json" --nbits "$B" --k-shard 100 \
        >> "$LOG/search_b$B.log" 2>&1 || { note "PLAID SEARCH FAILED shard $JJ b$B"; exit 1; }
      rm -rf "$W/idx_b${B}_$JJ"
      note "shard $JJ b$B PLAID control built+searched+index removed"
    fi
  done

  CUDA_VISIBLE_DEVICES=$ASSIGN_UUID "$FPY" -u "$BASE/scripts/assign_pack.py" "$EMB" "$IDX" \
    --lo "$LO" --hi "$HI" >> "$LOG/assign.log" 2>&1 || { note "ASSIGN FAILED shard $JJ"; exit 1; }
  note "shard $JJ assigned+packed"

  for c in $(seq $LO $((HI - 1))); do
    printf -v CC '%06d' $c
    rm -f "$EMB/chunk_$CC.npz"
  done
  note "shard $JJ embeddings deleted"
done

wait
note "encoders joined"

"$PY" -u "$BASE/scripts/finalize_index.py" "$DS" "$IDX" --chunks "$CHUNK_COUNT" \
  > "$LOG/finalize.log" 2>&1 || { note "FINALIZE FAILED"; exit 1; }
note "finalize: $(tail -1 "$LOG/finalize.log")"

for B in 1 2; do
  "$PY" -u "$BASE/scripts/merge_score.py" "$DS" "$W" "$BASE/results/plaid_control_b${B}.json" \
    --nbits "$B" --shards "$SHARDS" --k-shard 100 --assert-nq >> "$LOG/merge.log" 2>&1 \
    || { note "MERGE FAILED b$B"; exit 1; }
done
rm -rf "$EMB"
note "PHASE 1-4 DONE"
touch "$BASE/work/ENCODE_PHASE_DONE"
