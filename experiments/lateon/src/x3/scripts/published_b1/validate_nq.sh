#!/bin/bash
# Control: reproduce the completed NQ numbers through the new per-shard search + merge path.
# The existing NQ shard indices are read only; nothing under misc_0923 is touched.
# Expect 1-bit 0.5437281746/0.5959860572 and 2-bit 0.5694206349/0.6172942753 exactly.
set -u
BASE=/encore/runs/lateon_allcorpora_0923
OLD=/encore/runs/misc_0923/lateon
P=/encore/base/micromamba/envs/encbench/bin/python
export HF_HOME=/encore/base/hf_cache
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
W=$BASE/work/nq_validate
mkdir -p "$W"

for B in 2 1; do
  SRC=$OLD/nq_b${B}_shards
  for s in 0 1 2 3 4 5; do
    printf -v SS '%02d' $s
    cp "$SRC/shard_$SS/SHARD.json" "$W/shardinfo_b${B}_$SS.json"
    if [ ! -f "$W/hits_b${B}_shard_$SS.json" ]; then
      "$P" -u "$BASE/scripts/shard_search.py" nq "$SRC/shard_$SS" \
        "$W/hits_b${B}_shard_$SS.json" --nbits $B --k-shard 100
    fi
  done
  "$P" -u "$BASE/scripts/merge_score.py" nq "$W" "$BASE/results/nq_b${B}_control.json" \
    --nbits $B --shards 6 --k-shard 100 --assert-nq
done
echo "VALIDATE_DONE"
