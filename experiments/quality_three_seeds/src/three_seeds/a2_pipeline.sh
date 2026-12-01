#!/bin/bash
# A2: per corpus, as soon as its regenerated legacy FP16 input is complete and gated,
#   k-means s=1,2,3 on it -> centroid gate -> full chain (leg_s1..3) -> extended scoring ->
#   delete that corpus's chunks -> done marker.   Then the aggregation (src/a2_finish.sh).
# Self-sufficient: survives the agent disappearing. Resumable: skips corpora with work/a2/<ds>.done.
# One-shot; no periodic monitor is created.
set -u
R=/encore/runs/quality_seeds_0930
PY=/encore/base/micromamba/envs/encbench/bin/python
CE=/encore/base/micromamba/envs/ce_eval/bin/python
GPU=GPU-4ed2b07d-8b87-040c-7d41-069f56a7e760
export CUDA_DEVICE_ORDER=PCI_BUS_ID HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
cd "$R" || exit 10
mkdir -p work/a2 logs/a2 work/locks
SLOTS=(42-45 46-49 50-53)

for ds in dbpedia hotpotqa fever climate-fever msmarco; do
  if [ -e "work/a2/$ds.done" ]; then echo "[$ds] already done"; continue; fi
  rm -f "work/a2/$ds.failed"
  echo "[$ds] waiting for the legacy input $(date +%FT%T)"
  while true; do
    if /usr/bin/python3 src/legacy_finalize.py "$ds" "work/legacy_fp16/$ds" --quiet; then break; fi
    if ! pgrep -f legacy_encode_shard.py > /dev/null; then
      echo "ENCODE_INCOMPLETE_NO_WORKER" > "work/a2/$ds.failed"; break
    fi
    sleep 180
  done
  if [ -e "work/a2/$ds.failed" ]; then
    /usr/bin/python3 src/legacy_finalize.py "$ds" "work/legacy_fp16/$ds" > "logs/a2/finalize_$ds.log" 2>&1
    echo "[$ds] FAILED at the input gate; continuing with the next corpus"; continue
  fi
  /usr/bin/python3 src/legacy_finalize.py "$ds" "work/legacy_fp16/$ds" > "logs/a2/finalize_$ds.log" 2>&1
  echo "[$ds] input gate PASS; k-means $(date +%FT%T)"
  i=0
  for s in 1 2 3; do
    OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 CUDA_VISIBLE_DEVICES= \
      taskset -c "${SLOTS[$i]}" "$PY" -u src/kmeans_seed.py "$ds" "$s" legacy \
      "work/kmeans/${ds}__legacy__seed${s}" "work/legacy_fp16/$ds" \
      > "logs/a2/kmeans_${ds}_s${s}.log" 2>&1 &
    i=$((i + 1))
  done
  wait
  for s in 1 2 3; do
    [ -e "work/kmeans/${ds}__legacy__seed${s}/KMEANS.json" ] || echo "KMEANS_FAILED_s${s}" > "work/a2/$ds.failed"
  done
  if [ -e "work/a2/$ds.failed" ]; then echo "[$ds] k-means failed; continuing"; continue; fi
  if ! /usr/bin/python3 -c "import json,sys; sys.exit(0 if json.load(open('work/kmeans/${ds}__legacy__seed1/KMEANS.json'))['identical_to_published'] else 5)"; then
    echo "GATE_CENTROIDS_NOT_IDENTICAL" > "work/a2/$ds.failed"
    echo "[$ds] leg_s1 centroids are NOT bit-identical to the published ones; skipping its builds"; continue
  fi
  echo "[$ds] centroid gate PASS; chain $(date +%FT%T)"
  /usr/bin/python3 src/make_leg_plans.py "$ds" > "logs/a2/plan_$ds.log" 2>&1
  if ! taskset -c 54-57 bash src/chain_v2.sh "$ds" leg core leg_s1 leg_s2 leg_s3 > "logs/a2/chain_${ds}_leg.log" 2>&1; then
    echo "CHAIN_FAILED" > "work/a2/$ds.failed"; echo "[$ds] chain failed; continuing"; continue
  fi
  # Extended scoring is done for the NEW builds only. The pub_s1 / sub_s* extended cells were written
  # on 2026-09-30 and are reused as they are: their candidate files (prepared/exact_candidates.json,
  # saq_candidates.json) were deleted by that job's cleanup, so those tags cannot be rescored and do
  # not need to be - identical inputs would give identical outputs.
  echo "[$ds] extended scoring (leg builds only) $(date +%FT%T)"
  if ! CUDA_VISIBLE_DEVICES=$GPU OMP_NUM_THREADS=4 taskset -c 58-61 \
       flock "work/locks/score_${ds}.lock" "$CE" -u src/score_seed.py "$ds" extended results/cells \
       leg_s1 leg_s2 leg_s3 > "logs/a2/extended_${ds}.log" 2>&1; then
    echo "EXTENDED_FAILED" > "work/a2/$ds.failed"; echo "[$ds] extended scoring failed; continuing"; continue
  fi
  echo "[$ds] deleting its legacy chunks (NQ's are kept) $(date +%FT%T)"
  du -sb "work/legacy_fp16/$ds" > "logs/a2/chunks_size_$ds.txt" 2>&1
  rm -f "work/legacy_fp16/$ds"/emb_*.npy "work/legacy_fp16/$ds"/done_* "work/legacy_fp16/$ds"/*.tmp.npy
  date +%FT%T > "work/a2/$ds.done"
  echo "[$ds] DONE $(date +%FT%T)"
done

echo "=== all corpora handled; aggregation $(date +%FT%T)"
bash src/a2_finish.sh > logs/a2/finish.log 2>&1
echo "=== a2_pipeline finished $(date +%FT%T)"
