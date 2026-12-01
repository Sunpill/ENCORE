#!/bin/bash
# Gate, then plan, then measure, for one exported store set.
# Usage: driver_bench.sh <dataset> <tag> <export-dir> [stages] [nprobes] [budgets]
#   tag      names the results subdirectories, e.g. b1, b2, b2doc
#   stages   "cluster document" | "cluster" | "document"
set -eu
ROOT=/encore/runs/lateon_pir_b_0924
DS=${1:-nq}
TAG=${2:-b1}
EXPDIR=${3:-$ROOT/work/pages_${DS}_b1}
STAGES=${4:-cluster document}
NPROBES=${5:-1 2 4 8}
BUDGETS=${6:-8192 256 32}
PREFIX=${7:-lateon}
PY=/encore/base/micromamba/envs/encbench/bin/python
EXPORT=$EXPDIR/EXPORT_COMPLETE.json
LOG=$ROOT/logs/$DS
mkdir -p "$LOG"
cd "$ROOT/scripts"

HAS_CLUSTER=$($PY -c "import json,sys; print(int('cluster' in json.load(open(sys.argv[1]))['stores']))" "$EXPORT")
HAS_DOC=$($PY -c "import json,sys; print(int('document' in json.load(open(sys.argv[1]))['stores']))" "$EXPORT")

# ---- correctness gates, BEFORE any cost number -------------------------------------------------
if [ "$HAS_CLUSTER" = 1 ]; then
  if [ ! -f "$ROOT/results/gate_$TAG/LAYOUT_GATE.json" ]; then
    echo "[gate] page layout gate $TAG"
    taskset -c 0-47 "$PY" -u layout_gate.py --export "$EXPORT" --out "$ROOT/results/gate_$TAG" \
        --sample-cells 256 --rehash-store > "$LOG/gate_$TAG.log" 2>&1
  fi
fi
if [ "$HAS_DOC" = 1 ]; then
  if [ ! -f "$ROOT/results/docgate_$TAG/DOCUMENT_GATE.json" ]; then
    echo "[gate] document store gate $TAG"
    taskset -c 0-47 "$PY" -u document_gate.py --export "$EXPORT" --out "$ROOT/results/docgate_$TAG" \
        --sample-docs 4096 --rehash-store > "$LOG/docgate_$TAG.log" 2>&1
  fi
fi
"$PY" - "$ROOT/results/gate_$TAG/LAYOUT_GATE.json" "$ROOT/results/docgate_$TAG/DOCUMENT_GATE.json" <<'EOF'
import json, sys, os
for path, kind in zip(sys.argv[1:3], ['page', 'document']):
    if not os.path.exists(path):
        print('no %s gate for this export (store not present)' % kind); continue
    g = json.load(open(path))
    assert g['status'] == 'PASS', g
    for k, v in g.items():
        if isinstance(v, dict):
            for kk, vv in v.items():
                if isinstance(vv, bool):
                    assert vv, (path, k, kk)
                if kk.startswith('nonzero'):
                    assert vv == 0, (path, k, kk, vv)
    print('%s gate PASS: %s' % (kind, json.dumps({k: v for k, v in g.items() if k[1:2] == '_'})))
print('ALL GATES PASS -- cost measurement may proceed')
EOF

echo "[bench] build_plan $TAG"
taskset -c 0-47 "$PY" -u build_plan.py --export "$EXPORT" --out "$ROOT/results/plan_$TAG" \
    --nprobes $NPROBES --budgets $BUDGETS --topk 10 --stages $STAGES --id-prefix "$PREFIX" > "$LOG/plan_$TAG.log" 2>&1
echo "[bench] plan ok"

echo "[bench] run_actor_bench $TAG"
CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 \
  "$PY" -u run_actor_bench.py --execute --plan "$ROOT/results/plan_$TAG/PLAN.json" \
  --out "$ROOT/results/bench_$TAG" > "$LOG/bench_$TAG.log" 2>&1
echo "[bench] measurement COMPLETE $TAG"
