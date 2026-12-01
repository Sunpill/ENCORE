#!/bin/bash
# Score the six corrected Pacmann runs (+ the two 20260924 fixed runs as a scorer control) in one
# process with the ce_eval env, then the three-run bootstrap and the verbatim per-arm bootstrap.
# usage: score_all_x3.sh GPU_UUID CPUS
set -euo pipefail
R=/encore/runs/baseline_x3_0927
PY=/encore/base/micromamba/envs/ce_eval/bin/python
REC=/encore/runs/pacmann_recovery_0924/results
GPU=$1; CPUS=$2
export CUDA_VISIBLE_DEVICES=$GPU CUDA_DEVICE_ORDER=PCI_BUS_ID PYTHONDONTWRITEBYTECODE=1
pick() { ls -d $R/pacmann/runs/$1_a* | head -1; }   # attempt 1 of each seed is the designated quality run
ARGS=()
for d in 192 768; do for s in 1 2 3; do ARGS+=("p${d}_s${s}=$(pick pac${d}_s${s})/rankings.txt"); done; done
ARGS+=("ctrl_fixed192=$REC/fixed192/rankings.txt" "ctrl_fixed768=$REC/fixed768/rankings.txt")
printf '%s\n' "${ARGS[@]}" > $R/quality/ARMS_INPUTS.txt
nvidia-smi --query-gpu=index,uuid,memory.used,utilization.gpu --format=csv,noheader > $R/quality/gpu_before.txt
( sleep 60; nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv,noheader > $R/quality/gpu_during.txt ) &
taskset -c $CPUS $PY -u $R/quality/score_x3.py $R/quality "${ARGS[@]}" 2>&1 | tee $R/logs/score_x3.log
wait
taskset -c $CPUS $PY -u $R/quality/bootstrap_x3.py $R/quality/ARMS.json $R/quality/BOOTSTRAP_x3.json 2>&1 | tee $R/logs/bootstrap_x3.log
taskset -c $CPUS $PY -u $R/quality/bootstrap_pacmann_verbatim.py $R/quality/ARMS.json $R/quality/BOOTSTRAP_per_arm_verbatim.json 2>&1 | tee $R/logs/bootstrap_verbatim.log
sha256sum $R/quality/ARMS.json $R/quality/BOOTSTRAP_x3.json $R/quality/BOOTSTRAP_per_arm_verbatim.json > $R/quality/HASHES.txt
echo SCORE_ALL_X3_DONE
