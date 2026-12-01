#!/bin/bash
# Cross-encoder ladder (17m / 150m / 400m) on the R=32 SAQ2 candidates of all six corpora.
# One GPU and four pinned cores per corpus; the CPU timing inside each job uses those four cores.
set -euo pipefail
RUN=/encore/runs/ce_ladder_0922
PY=/encore/base/micromamba/envs/ce_eval/bin/python
mkdir -p "$RUN/logs"
cd "$RUN"
echo "[$(date '+%F %T')] predownload" | tee -a driver.log
CUDA_VISIBLE_DEVICES= "$PY" - <<'PYEOF' >> "$RUN/logs/predownload.log" 2>&1
from sentence_transformers import CrossEncoder
for m in ['cross-encoder/ettin-reranker-150m-v1', 'cross-encoder/ettin-reranker-400m-v1']:
    ce = CrossEncoder(m, device='cpu')
    print(m, sum(t.numel() for t in ce.model.parameters()))
PYEOF
echo "[$(date '+%F %T')] launch" | tee -a driver.log
gpus=(0 1 2 3 5 6)
i=0
for ds in nq hotpotqa msmarco fever climate-fever dbpedia; do
  cores="$((i*4))-$((i*4+3))"
  CUDA_VISIBLE_DEVICES="${gpus[$i]}" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
    setsid nohup taskset -c "$cores" "$PY" -u "$RUN/ce_ladder_r32.py" "$ds" "$RUN/$ds" > "$RUN/logs/$ds.log" 2>&1 &
  echo "{\"dataset\":\"$ds\",\"pid\":$!,\"gpu\":${gpus[$i]},\"cores\":\"$cores\"}" >> "$RUN/LAUNCH.jsonl"
  i=$((i+1))
done
echo "[$(date '+%F %T')] launched 6 jobs" | tee -a driver.log
