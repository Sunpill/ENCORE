#!/bin/bash
# Full-split COURIER quality evaluation for one corpus.
# Usage: run_dataset.sh <dataset> <p>
set -euo pipefail
DS=$1
P=$2
BASE=/encore/runs/misc_0923/fullsplit
SRC=$BASE/source
CAMPAIGN=/encore/runs/eval_0916
SEARCH=$CAMPAIGN/quality_source_1789487068/search
PY=/encore/base/micromamba/envs/encbench/bin/python
CE_PY=/encore/base/micromamba/envs/ce_eval/bin/python
OUT=$BASE/$DS
mkdir -p "$OUT"

export CUDA_VISIBLE_DEVICES=${GPU:-1}
export OMP_NUM_THREADS=${OMP:-32}
export LD_LIBRARY_PATH=/encore/runs/campaign_0915/codec_deps/usr/lib/x86_64-linux-gnu

echo "[$(date -Is)] prepare $DS p=$P"
$PY -u "$SRC/prepare_full.py" "$DS" "$P" "$OUT/prepared" 2>&1 | tail -5

N=$($PY -c "import json;print(json.load(open('$OUT/prepared/prepared.done.json'))['N'])")
NQ=$($PY -c "import json;print(json.load(open('$OUT/prepared/prepared.done.json'))['NQ'])")
echo "[$(date -Is)] search $DS N=$N NQ=$NQ p=$P"
$SEARCH "$OUT/prepared" "$N" "$NQ" strict_cap1.5 \
  "$CAMPAIGN/quality_campaign_1789487160/fresh_$DS/codecs/strict_cap1.5__saq_b2" \
  "$OUT/prepared/probes.u32" "$P" "$OUT/saq_b2_p$P" > "$OUT/search.log" 2>&1

echo "[$(date -Is)] candidates $DS"
$PY -u "$SRC/build_candidates.py" "$OUT/prepared" "$OUT/saq_b2_p$P.candidates.tsv" "$P" \
  "$OUT/candidates.json" "$OUT/candidates_esti.json"

echo "[$(date -Is)] score $DS"
$CE_PY -u "$SRC/score_full.py" "$OUT/prepared" "$OUT/candidates.json" "$OUT/scores" \
  --esti-only "$OUT/candidates_esti.json" \
  --extra-cache "$CAMPAIGN/quality_campaign_1789487160/fresh_$DS/A1/scores.sqlite" \
  --extra-cache "$CAMPAIGN/quality_campaign_1789487160/fresh_$DS/A2/scores.sqlite" 2>&1 | tail -3

$PY - <<PY
import json
d=json.load(open("$OUT/scores/results.json"))
print("== $DS  NQ=%d p=%d ==" % (d["NQ"], d["p"]))
for r in d["results"]:
    m=r["means"]
    print("%-42s R=%-4s nDCG=%.4f MRR=%.4f candrec=%.4f ann=%.4f" % (
        r["config"]+"/"+r["scorer"], r["R"], m["ndcg_at10"], m["mrr_at10"],
        m["qrels_candidate_recall"], m["ann_top10_agreement"]))
PY
echo "[$(date -Is)] done $DS"
