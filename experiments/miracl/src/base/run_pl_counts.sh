#!/bin/bash
# MIRACL-en PILLAR-Tree database row counts for Table V (pillar_cmp's pl_cost_counts.py, as run on the other corpora): the
# DenseOn orders of the three COURIER builds ([7]) and the MiniLM orders (released row). The copy reads the 768-d vectors
# through the memmap, as pl_run.py's denseon192 tree did, instead of loading all 101 GB; the orders are the same.
# usage: setsid nohup bash src/run_pl_counts.sh > /dev/null 2>&1 < /dev/null &   (restart-safe; lib.sh RAM ledger)
set -uo pipefail
source /encore/archive/miracl/base/src/lib.sh
P=$B/pillar
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8
if [ ! -f $P/src/pl_cost_counts.py ]; then
  $PY - <<'EOF'
from pathlib import Path
s = Path("/encore/runs/pillar_cmp_1104/src/pl_cost_counts.py").read_text()
a = "        vec = np.ascontiguousarray(vec_mm)\n        del vec_mm\n"
assert s.count(a) == 1
Path("/encore/archive/miracl/base/pillar/src/pl_cost_counts.py").write_text(s.replace(a, "        vec = vec_mm\n"))
EOF
fi
log "pillar counts launch pid $$"
job pl_counts_denseon 80 $CE -u $P/src/pl_cost_counts.py miracl $P/index/miracl $P/work/miracl &
job pl_counts_minilm 95 $CE -u $P/src/pl_cost_counts.py miracl $P/index/miracl $P/work/miracl minilm &
wait
log "pillar counts ALL DONE"
