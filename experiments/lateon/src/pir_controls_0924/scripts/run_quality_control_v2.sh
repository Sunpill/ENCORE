#!/bin/bash
# LateOn NQ quality control: does a fresh re-encode reproduce the published NQ numbers?
#   2-bit 56.9421 MRR@10 / 61.7294 nDCG@10, 1-bit 54.3728 / 59.5986,
#   266,464,562 tokens, 99.3726 tokens per document, payload 4.96 / 8.93 GiB.
# The other agent pricing the PIR layout validates its re-encode on the token count alone, which
# checks the tokenizer and the truncation but not the embeddings. This checks the embeddings.
#
# One shard at a time, strictly: encode its 18 chunks, build and search at 2 bits, then at 1 bit,
# delete each index as soon as it is searched, then delete the embeddings. Peak disk is one
# shard's window, because another agent is writing a 44 GiB store on the same filesystem.
#
# ONE GPU, selected by UUID. GPU 4 is unhealthy and CUDA skips it while enumerating, so CUDA
# device N stops matching nvidia-smi index N above 4; placement is verified after each launch.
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
GPU=7
MIN_FREE=30
BUILD_CPUS=0-31

W=$BASE/work/qc
EMB=$W/emb
LOG=$BASE/logs/qc
mkdir -p "$EMB" "$LOG" "$BASE/results"

uuid_of () { nvidia-smi --query-gpu=index,uuid --format=csv,noheader | awk -F', ' -v i="$1" '$1==i{print $2}'; }
free_gib () { df -B1 --output=avail /encore | tail -1 | awk '{printf "%.2f", $1/1073741824}'; }
note () { echo "[$(date +%H:%M:%S)] $* | free=$(free_gib) GiB" | tee -a "$LOG/driver.log"; }

[ "$GPU" = "4" ] && { note "refusing GPU 4"; exit 1; }
UUID=$(uuid_of "$GPU")
[ -n "$UUID" ] || { note "no uuid for GPU $GPU"; exit 1; }
note "START qc gpu=$GPU uuid=$UUID chunks=$CHUNK_COUNT shards=$SHARDS per=$PER"
nvidia-smi --query-compute-apps=pid,gpu_uuid --format=csv,noheader > "$W/gpu_before.txt"
note "foreign processes on GPU $GPU at start: $(grep -c "$UUID" "$W/gpu_before.txt")"

for j in $(seq 0 $((SHARDS - 1))); do
  LO=$(( j * PER )); HI=$(( (j + 1) * PER )); [ $HI -gt $CHUNK_COUNT ] && HI=$CHUNK_COUNT
  [ $LO -ge $HI ] && continue
  printf -v JJ '%02d' $j

  if [ ! -f "$W/hits_b1_shard_$JJ.json" ] || [ ! -f "$W/hits_b2_shard_$JJ.json" ]; then
    CUDA_VISIBLE_DEVICES=$UUID nohup "$PY" -u "$BASE/scripts/lateon_encode_range.py" \
      "$DS" "$EMB" --chunk-lo "$LO" --chunk-hi "$HI" --min-free-gib "$MIN_FREE" \
      > "$LOG/enc_$JJ.log" 2>&1 &
    ENC=$!
    sleep 60
    nvidia-smi --query-compute-apps=pid,gpu_uuid --format=csv,noheader > "$W/gpu_observed_$JJ.txt"
    OBS=$(awk -F', ' -v p="$ENC" '$1==p{print $2}' "$W/gpu_observed_$JJ.txt")
    if [ "$OBS" != "$UUID" ]; then
      note "GPU PLACEMENT MISMATCH shard $JJ pid $ENC wanted $UUID got ${OBS:-none} - aborting"
      kill -9 $ENC 2>/dev/null
      exit 1
    fi
    note "shard $JJ encoder pid $ENC verified on GPU $GPU uuid $UUID"
    wait $ENC || { note "ENCODE FAILED shard $JJ"; exit 1; }
    note "shard $JJ encoded: $(tail -1 "$LOG/enc_$JJ.log")"
  fi

  for B in 2 1; do
    if [ ! -f "$W/hits_b${B}_shard_$JJ.json" ]; then
      CUDA_VISIBLE_DEVICES=$UUID taskset -c $BUILD_CPUS "$PY" -u "$BASE/scripts/build_shard.py" "$EMB" \
        "$W/idx_b${B}_$JJ" "$W/shardinfo_b${B}_$JJ.json" \
        --chunk-count "$CHUNK_COUNT" --shards "$SHARDS" --shard "$j" --nbits "$B" --threads 32 \
        >> "$LOG/build_b$B.log" 2>&1 || { note "BUILD FAILED shard $JJ b$B"; exit 1; }
      CUDA_VISIBLE_DEVICES=$UUID taskset -c $BUILD_CPUS "$PY" -u "$BASE/scripts/shard_search.py" "$DS" \
        "$W/idx_b${B}_$JJ" "$W/hits_b${B}_shard_$JJ.json" --nbits "$B" --k-shard 100 \
        >> "$LOG/search_b$B.log" 2>&1 || { note "SEARCH FAILED shard $JJ b$B"; exit 1; }
      rm -rf "$W/idx_b${B}_$JJ"
      note "shard $JJ b$B built+searched+index removed ($(python3 -c "import json;d=json.load(open('$W/shardinfo_b${B}_$JJ.json'));print(d['documents'],'docs',d['tokens'],'tokens',round(d['index_bytes']/2**30,2),'GiB',round(d['seconds'],1),'s')"))"
    fi
  done

  # Second, independent page directory for LateOn NQ. faiss spherical k-means at 131,072
  # centroids is NOT bit-reproducible (this session's codebook and the other session's differ:
  # mean |delta| 0.0230 per component, nearest-centroid cosine 0.9963 mean / 0.9640 worst, from
  # the same sample rows and the same seed). The padded-page geometry is a function of the
  # per-cell token counts, so the Stage-1 bucket count inherits that nondeterminism. Counting
  # cells here costs ~2 min of the GPU per shard and no disk, and turns that into a measured
  # range. Runs BEFORE the embeddings are deleted.
  mkdir -p "$W/cellcounts"
  CUDA_VISIBLE_DEVICES=$UUID taskset -c $BUILD_CPUS "$FPY" -u "$BASE/scripts/count_cells.py" \
    "$EMB" "$BASE/work/index/codec.npz" "$W/cellcounts/shard_$JJ.npy" --lo "$LO" --hi "$HI" \
    >> "$LOG/cellcounts.log" 2>&1 || { note "CELL COUNT FAILED shard $JJ"; exit 1; }
  note "shard $JJ cell counts accumulated ($(tail -1 "$LOG/cellcounts.log"))"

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
