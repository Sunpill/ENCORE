#!/bin/bash
# One identical core allocation for every system: the eight physical cores 24-31.
# Baselines are single processes on 24-31 with GOMAXPROCS=8. ours keeps its published
# split inside that same allocation: server 24-27, client 28-31, four threads each.
# Strictly sequential. No GPU. Nothing else heavy launched from here.
set -euo pipefail
R=/encore/runs/baseline_cpu_0924
TIP=/encore/runs/tiptoe_pca192_0922
PAC=/encore/runs/pacmann_pca192_0923
FU=/encore/runs/efficient_followup_0917
OLD=/encore/runs/followup_0917/baselines
PY=/encore/base/micromamba/envs/ce_eval/bin/python
export LD_LIBRARY_PATH="$OLD/prefix/lib:$OLD/prefix/lib64" CUDA_VISIBLE_DEVICES=
TIMED="GOMAXPROCS=8 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8"

env_snapshot() {
  local tag=$1
  set +o pipefail +e
  {
    echo "### $tag $(date '+%F %T%z')"
    echo "uptime: $(uptime)"
    echo "loadavg: $(cat /proc/loadavg)"
    echo "own-core users (cpu 24-31 and siblings 88-95):"
    ps -eo pid,user,psr,pcpu,comm --sort=-pcpu | awk 'NR==1 || ($3>=24 && $3<=31) || ($3>=88 && $3<=95)' | head -20
    echo "nvidia-smi:"
    nvidia-smi --query-gpu=index,uuid,utilization.gpu,memory.used --format=csv,noheader
    nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv,noheader
    echo "df: $(df -h /encore | tail -1)"
  } >> "$R/results/ENVIRONMENT.txt"
  set -o pipefail -e
}

run_pacmann() {
  local tag=$1 dim=$2 inputs=$3 rep=$4
  local o="$R/results/${tag}_rep${rep}"
  rm -rf "$o"; mkdir -p "$o"
  env_snapshot "BEFORE ${tag}_rep${rep}"
  /usr/bin/time -v -o "$o/time_v.txt" \
    env $TIMED PACMANN_CPU_REPORT="$o/cpu_report.json" \
    taskset -c 24-31 "$R/pacmann_cpu" -n 2681468 -d "$dim" -m 32 -k 100 -q 400 \
    -input "$inputs/pacmann_documents.fvecs" -query "$inputs/pacmann_queries.fvecs" \
    -output "$o/rankings.txt" -report "$o/cost_report.txt" \
    -step 20 -parallel 3 -rtt 0 > "$o/run.log" 2>&1
  env_snapshot "AFTER ${tag}_rep${rep}"
  echo "[$(date '+%F %T')] done ${tag}_rep${rep}"
}

echo "[$(date '+%F %T')] START"

for rep in 1 2 3; do run_pacmann pacmann192 192 "$PAC/inputs" $rep; done
for rep in 1 2; do run_pacmann pacmann768 768 "$FU/baselines_v3/inputs" $rep; done

echo "[$(date '+%F %T')] ours SAQ2 p=128 R=32, two public shapes, 30 targets + 1 discarded warmup"
rm -rf "$R/results/ours"
env_snapshot "BEFORE ours"
"$PY" "$R/ours/ours_cpu.py" --out "$R/results/ours" --distinct 30 > "$R/logs/ours.log" 2>&1
env_snapshot "AFTER ours"
echo "[$(date '+%F %T')] done ours"

echo "[$(date '+%F %T')] tiptoe PCA-192 five-bit, 400 queries, full NQ corpus"
rm -rf "$R/results/tiptoe192"
env_snapshot "BEFORE tiptoe192"
/usr/bin/time -v -o "$R/results/tiptoe192_time_v.txt" \
  env $TIMED MATCHED_INPUT="$TIP/inputs" MATCHED_OUTPUT="$R/results/tiptoe192" \
  MATCHED_DIMS=192 MATCHED_BITS=5 \
  taskset -c 24-31 "$R/tiptoe.test" -test.run '^TestMatchedBaseline$' -test.v -test.timeout 4h \
  > "$R/logs/tiptoe192.log" 2>&1
env_snapshot "AFTER tiptoe192"
echo "[$(date '+%F %T')] done tiptoe192"

echo "[$(date '+%F %T')] ALL_DONE"
