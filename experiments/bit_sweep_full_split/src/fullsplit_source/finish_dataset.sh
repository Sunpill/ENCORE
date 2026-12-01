#!/bin/bash
# Chunked search + candidates + cross-encoder scoring, for a dataset whose prepared/ already exists.
# Usage: finish_dataset.sh <dataset> <p>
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

export CUDA_VISIBLE_DEVICES=${GPU:-1}

echo "[$(date -Is)] chunked search $DS p=$P"
$PY -u "$SRC/chunk_search.py" "$SEARCH" "$OUT/prepared" \
  "$CAMPAIGN/quality_campaign_1789487160/fresh_$DS/codecs/strict_cap1.5__saq_b2" \
  "$P" "$OUT/saq_b2_p$P" 2>&1 | tail -3

echo "[$(date -Is)] candidates $DS"
$PY -u "$SRC/build_candidates.py" "$OUT/prepared" "$OUT/saq_b2_p$P.candidates.tsv" "$P" \
  "$OUT/candidates.json" "$OUT/candidates_esti.json"

echo "[$(date -Is)] score $DS"
$CE_PY -u "$SRC/score_full.py" "$OUT/prepared" "$OUT/candidates.json" "$OUT/scores" \
  --esti-only "$OUT/candidates_esti.json" \
  --extra-cache "$CAMPAIGN/quality_campaign_1789487160/fresh_$DS/A1/scores.sqlite" \
  --extra-cache "$CAMPAIGN/quality_campaign_1789487160/fresh_$DS/A2/scores.sqlite" 2>&1 | tail -2

$PY - <<PY
import json
d=json.load(open("$OUT/scores/results.json"))
print("== $DS  NQ=%d p=%d  new_pairs=%d reused=%d ==" % (d["NQ"], d["p"], d["new_pairs"], d["reused_inputs"]))
for r in d["results"]:
    m=r["means"]
    print("%-52s nDCG=%.4f MRR=%.4f candrec=%.4f ann10=%.4f" % (
        r["config"]+"/"+r["scorer"], m["ndcg_at10"], m["mrr_at10"],
        m["qrels_candidate_recall"], m["ann_top10_agreement"]))
PY
echo "[$(date -Is)] done $DS"
