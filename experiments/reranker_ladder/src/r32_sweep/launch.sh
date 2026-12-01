#!/bin/bash
# Launch the R=32 bit sweep (6 corpora, one GPU + 4 cores each, cores 0-23) and,
# unless it already exists, the K=10 document-round bucket (cores 24-31).
# SEARCH_LD_LIBRARY_PATH (exported by the caller) is inherited by the workers.
set -euo pipefail
RUN="$1"
PY=/encore/base/micromamba/envs/ce_eval/bin/python
mkdir -p "$RUN/logs"
cd "$RUN"
test ! -d "$RUN/bitsweep" || { echo "bitsweep/ exists; remove it first"; exit 2; }
i=0
for ds in nq hotpotqa msmarco fever climate-fever dbpedia; do
  cores="$((i*4)),$((i*4+1)),$((i*4+2)),$((i*4+3))"
  setsid nohup "$PY" -u "$RUN/r32_bitsweep.py" "$ds" "$RUN/bitsweep/$ds" --gpu "$i" --cores "$cores" \
      > "$RUN/logs/bitsweep_$ds.log" 2>&1 &
  echo "{\"job\":\"bitsweep\",\"dataset\":\"$ds\",\"pid\":$!,\"gpu\":$i,\"cores\":\"$cores\",\"search_ld\":\"${SEARCH_LD_LIBRARY_PATH:-}\"}" >> "$RUN/LAUNCH.jsonl"
  i=$((i+1))
done
if [ ! -d "$RUN/docround" ]; then
  CUDA_VISIBLE_DEVICES= setsid nohup "$PY" -u "$RUN/docround_k10.py" "$RUN/docround" \
      > "$RUN/logs/docround.log" 2>&1 &
  echo "{\"job\":\"docround_k10\",\"pid\":$!,\"cores\":\"24-31 (inside run_case)\"}" >> "$RUN/LAUNCH.jsonl"
fi
date +%s >> LAUNCH.json
tail -n 7 "$RUN/LAUNCH.jsonl"
