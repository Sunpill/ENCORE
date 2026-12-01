#!/bin/bash
# Full-split quality for one seed build: prepare (GPU) -> SAQ2 encode -> chunked search -> R=32 candidates -> CE scoring (GPU).
# usage: chain_full.sh DATASET TAG SYSTEM_SEED            (GPU chosen by the caller through CUDA_VISIBLE_DEVICES=UUID)
set -euo pipefail
DS=$1; TAG=$2; S=$3
J=/encore/runs/bits_full_1029
SEEDS=/encore/runs/quality_seeds_0930
FULL=/encore/runs/misc_0923/fullsplit
CAMPAIGN=/encore/runs/eval_0916
SEARCH=$CAMPAIGN/quality_source_1789487068/search
LIB=/encore/runs/campaign_0915/codec_deps/usr/lib/x86_64-linux-gnu
PY=/encore/base/micromamba/envs/encbench/bin/python
CE=/encore/base/micromamba/envs/ce_eval/bin/python
declare -A SEL=([nq]=128 [hotpotqa]=128 [msmarco]=64 [fever]=128 [climate-fever]=64 [dbpedia]=128)
P=${SEL[$DS]}
OUT=$J/work/full/$DS/$TAG
export CUDA_DEVICE_ORDER=PCI_BUS_ID HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
[ -f "$OUT/chain.done" ] && { echo "already done"; exit 0; }
rm -rf "$OUT"; mkdir -p "$OUT"
echo "[$(date -Is)] start $DS $TAG s=$S p=$P gpu=$CUDA_VISIBLE_DEVICES"
"$PY" -u "$J/src/prepare_full_seed.py" "$DS" "$P" "$TAG" "$OUT/prepared" | tail -3
N=$("$PY" -c "import json;print(json.load(open('$OUT/prepared/prepared.done.json'))['N'])")
echo "[$(date -Is)] encode SAQ2 seed $S"
LD_LIBRARY_PATH=$LIB COURIER_SAQ_SEED=$((20260915 + S - 1)) CUDA_VISIBLE_DEVICES= \
  "$SEEDS/bin/saq_aligned_seed" encode "$SEEDS/work/builds/$DS/$TAG/prepared" "$N" 768 4096 strict_cap1.5 2 "$OUT/codec_b2" \
  2>&1 | grep -v "^encoded " > "$OUT/encode.log"
grep -q "saq_srand_seed $((20260915 + S - 1))" "$OUT/encode.log"
"$PY" -c "
import json; i=json.load(open('$OUT/codec_b2.codec.json'))
assert i['serialized_all_bytes_equal'] and i['packed_roundtrip_mismatches']==0 and i['reloaded_estimator_max_error']<=1e-5 and i['N']==$N"
echo "[$(date -Is)] chunked search"
CUDA_VISIBLE_DEVICES= "$PY" -u "$FULL/source/chunk_search.py" "$SEARCH" "$OUT/prepared" "$OUT/codec_b2" "$P" "$OUT/saq_b2_p$P" | tail -1
sha256sum "$OUT/codec_b2.packed.bin" > "$OUT/codec_b2.packed.sha256"; rm -f "$OUT/codec_b2.packed.bin"
"$PY" -u "$FULL/source/build_candidates.py" "$OUT/prepared" "$OUT/saq_b2_p$P.candidates.tsv" "$P" "$OUT/candidates.json" "$OUT/candidates_esti.json"
rm -rf "$OUT/saq_b2_p$P.candidates.tsv" "$OUT/search_chunks"
echo "[$(date -Is)] score"
"$CE" -u "$FULL/source/score_full.py" "$OUT/prepared" "$OUT/candidates.json" "$OUT/scores" \
  --esti-only "$OUT/candidates_esti.json" \
  --extra-cache "$SEEDS/results/cells/$DS/scores.sqlite" \
  --extra-cache "$FULL/$DS/scores/scores.sqlite" \
  --extra-cache "$CAMPAIGN/quality_campaign_1789487160/fresh_$DS/A1/scores.sqlite" \
  --extra-cache "$CAMPAIGN/quality_campaign_1789487160/fresh_$DS/A2/scores.sqlite" | tail -1
touch "$OUT/chain.done"
echo "[$(date -Is)] done $DS $TAG"
