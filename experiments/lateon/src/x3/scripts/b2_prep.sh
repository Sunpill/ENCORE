#!/bin/bash
# B2 codecs: three recipe seeds per corpus (20260915 published, 20260916, 20260917).
# The seed drives everything the published recipe seeded with 20260915: the training-document
# sample (encode_sample.py), the held-out split and the faiss k-means (train_codec.py).
# encode_sample.py and train_codec.py are the published files, unmodified.
#
# Three chains, one per GPU of this job, selected by UUID:
#   GPU 1 (CPUs 64-79): NQ samples x3, then NQ codecs x3
#   GPU 2 (CPUs 80-95): Climate-FEVER samples x3, then Climate-FEVER codec 20260915
#   GPU 3 (CPUs 0-15) : Climate-FEVER codecs 20260916 and 20260917 as their samples appear
set -u
BASE=/encore/runs/lateon_x3_0930
S=$BASE/scripts
P=/encore/base/micromamba/envs/encbench/bin/python
F=/encore/runs/campaign_0915/native_colbertv2_20260915_221131/faiss_gpu_env/bin/python
export HF_HOME=/encore/base/hf_cache
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
U1=GPU-044b7ef2-7bca-5f9f-f195-1fe391e7c57b
U2=GPU-83e09a0c-9f4d-4c2c-e224-c56893d4796e
U3=GPU-2e66e161-cfbb-9bba-06d6-f272f37dbc68
LOG=$BASE/logs/b2_prep
mkdir -p "$LOG" "$BASE/work/b2/nq" "$BASE/work/b2/climate-fever"
cd "$S"

note () { echo "[$(date '+%F %H:%M:%S')] $*" | tee -a "$LOG/prep.log"; }
floor_ok () { [ "$(df -B1 --output=avail /encore | tail -1)" -ge $(( 86 * 1073741824 )) ]; }

sample () {  # dataset seed uuid cpus
  local DS=$1 SEED=$2 U=$3 CP=$4 OUT=$BASE/work/b2/$1/sample_s$2
  [ -f "$OUT/SAMPLE_COMPLETE.json" ] && return 0
  floor_ok || { note "FLOOR: not sampling $DS $SEED"; return 1; }
  CUDA_VISIBLE_DEVICES=$U OMP_NUM_THREADS=8 taskset -c "$CP" "$P" -u encode_sample.py \
    --dataset "$DS" --out "$OUT" --seed "$SEED" > "$LOG/sample_${DS}_s$SEED.log" 2>&1 \
    || { note "SAMPLE FAILED $DS $SEED"; return 1; }
  note "sample $DS seed $SEED done"
}

codec () {  # dataset seed uuid cpus
  local DS=$1 SEED=$2 U=$3 CP=$4 OUT=$BASE/work/b2/$1/codec_s$2
  [ -f "$OUT/CODEBOOK.json" ] && return 0
  floor_ok || { note "FLOOR: not training $DS $SEED"; return 1; }
  rm -rf "$OUT"
  CUDA_VISIBLE_DEVICES=$U taskset -c "$CP" "$F" -u train_codec.py \
    --sample-dir "$BASE/work/b2/$DS/sample_s$SEED" --out "$OUT" --seed "$SEED" \
    > "$LOG/codec_${DS}_s$SEED.log" 2>&1 \
    || { note "CODEC FAILED $DS $SEED"; return 1; }
  note "codec $DS seed $SEED done"
}

note "B2 PREP START"
(
  for s in 20260915 20260916 20260917; do sample nq $s $U1 64-79 || exit 1; done
  for s in 20260915 20260916 20260917; do codec nq $s $U1 64-79 || exit 1; done
) &
C1=$!
(
  for s in 20260915 20260916 20260917; do sample climate-fever $s $U2 80-95 || exit 1; done
  codec climate-fever 20260915 $U2 80-95 || exit 1
) &
C2=$!
(
  for s in 20260916 20260917; do
    until [ -f "$BASE/work/b2/climate-fever/sample_s$s/SAMPLE_COMPLETE.json" ]; do
      kill -0 $C2 2>/dev/null || [ -f "$BASE/work/b2/climate-fever/sample_s$s/SAMPLE_COMPLETE.json" ] || exit 1
      sleep 5
    done
    codec climate-fever $s $U3 0-15 || exit 1
  done
) &
C3=$!
wait $C1; R1=$?
wait $C2; R2=$?
wait $C3; R3=$?
if [ $R1 -ne 0 ] || [ $R2 -ne 0 ] || [ $R3 -ne 0 ]; then
  note "B2 PREP FAILED ($R1 $R2 $R3)"
  exit 1
fi
touch "$BASE/work/b2/PREP_DONE"
note "B2 PREP DONE"
