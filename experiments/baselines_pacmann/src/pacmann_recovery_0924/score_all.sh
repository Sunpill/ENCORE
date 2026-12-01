#!/bin/bash
# Score every arm in one process (shared text load + one model load), then the bootstrap.
set -euo pipefail
R=/encore/runs/pacmann_recovery_0924
PY=/encore/base/micromamba/envs/ce_eval/bin/python
PUB192=/encore/runs/pacmann_pca192_0923/pacmann_results/rankings.txt
PUB768=/encore/runs/efficient_followup_0917/baselines_v3/pacmann_results/rankings.txt
# GPU 1 selected by UUID (never GPU 4; GPU 0 has another process resident)
export CUDA_VISIBLE_DEVICES=GPU-044b7ef2-7bca-5f9f-f195-1fe391e7c57b
export CUDA_DEVICE_ORDER=PCI_BUS_ID
nvidia-smi --query-gpu=index,uuid,memory.used --format=csv,noheader > "$R/quality/gpu_before.txt"
taskset -c 64-79 "$PY" -u "$R/score_arms.py" "$R/quality" \
  "pub192=$PUB192" \
  "pub768=$PUB768" \
  "fixed192=$R/results/fixed192/rankings.txt" \
  "fixed768=$R/results/fixed768/rankings.txt" \
  "nonpriv192=$R/results/nonpriv192/rankings.txt" \
  "nonpriv768=$R/results/nonpriv768/rankings.txt" 2>&1 | tee "$R/logs/score_all.log"
nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv,noheader > "$R/quality/gpu_during.txt" || true
"$PY" -u "$R/bootstrap_pacmann.py" "$R/quality/ARMS.json" "$R/quality/BOOTSTRAP.json" 2>&1 | tee "$R/logs/bootstrap.log"
echo SCORE_ALL_DONE
