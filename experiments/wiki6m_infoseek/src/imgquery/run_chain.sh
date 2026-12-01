#!/bin/bash
# Wiki6M image-query chain, server-side end to end (survives client disconnects under nohup/setsid):
# wait for embedding -> queries -> corpus PCA -> k-means x3 -> prepare -> SAQ2 search x3 -> CE pairs -> CE (GPUs) -> metrics
# -> tiptoe_stage.sh if it exists. Each finished step leaves logs/<step>.ok, so a rerun resumes. IMGQ_DRY=1 + IMGQ_DIR = dry run.
set -uo pipefail
ROOT=/encore/runs/imgquery_infoseek_1103
D=${IMGQ_DIR:-$ROOT}
SRC=$ROOT/src
PY=$ROOT/venv/bin/python
export HF_HOME=/encore/base/hf_cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
export OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 IMGQ_DIR=$D
GPUS=(GPU-044b7ef2-7bca-5f9f-f195-1fe391e7c57b GPU-83e09a0c-9f4d-4c2c-e224-c56893d4796e GPU-2e66e161-cfbb-9bba-06d6-f272f37dbc68
      GPU-5f7b28a5-501a-06c6-f0c2-8deef48d2abe GPU-224a38c7-fbb9-b46a-e2a0-1ecc8926c528 GPU-4ed2b07d-8b87-040c-7d41-069f56a7e760)
[ "${IMGQ_DRY:-0}" = 1 ] && GPUS=(GPU-c31444b5-df45-f5d6-341c-a3a2ba21c625)
mkdir -p $D/logs
L=$D/logs/chain.log
log() { echo "[$(date -Is)] $*" >> $L; }
fail() { log "FAIL $1"; echo "$1" > $D/CHAIN_FAIL; exit 1; }
step() {
  local name=$1; shift
  [ -f $D/logs/$name.ok ] && return 0
  log "start $name"
  "$@" > $D/logs/$name.log 2>&1 || fail $name
  touch $D/logs/$name.ok; log "ok $name"
}
par() {  # par NAME CHECK_GLOB_COUNT cmd-with-{} values...
  local name=$1 want=$2 cmd=$3; shift 3
  [ -f $D/logs/$name.ok ] && return 0
  log "start $name"
  local i=0
  for v in "$@"; do eval "${cmd//\{\}/$v}" > $D/logs/${name}_$v.log 2>&1 & i=$((i+1)); done
  wait
  [ $(eval "ls $want 2>/dev/null | wc -l") -eq $# ] || fail $name
  touch $D/logs/$name.ok; log "ok $name"
}
rm -f $D/CHAIN_FAIL
log "chain launched pid $$ dry=${IMGQ_DRY:-0}"
if [ "${IMGQ_DRY:-0}" != 1 ]; then
  until [ $(ls $D/emb/DONE_*.json 2>/dev/null | wc -l) -eq 6 ]; do sleep 60; done
  log "embedding complete"
fi
cd $SRC
step queries env CUDA_VISIBLE_DEVICES=${GPUS[0]} $PY -u embed_queries.py
step corpus env CUDA_VISIBLE_DEVICES=${GPUS[0]} $PY -u prepare_corpus.py
par kmeans "$D/builds/s*/KMEANS.json" 'taskset -c $((28 + 4*{}))-$((31 + 4*{})) $PY -u kmeans_img.py {}' 1 2 3
step prepare env CUDA_VISIBLE_DEVICES=${GPUS[0]} $PY -u prepare_seed_img.py
par codec "$D/builds/s*/codec_search.done.json" 'taskset -c $((40 + 4*{}))-$((43 + 4*{})) $PY -u codec_search_img.py {}' 1 2 3
step pairs $PY -u score_img.py pairs
N=${#GPUS[@]}
par ce "$D/logs/ce_*.log" 'CUDA_VISIBLE_DEVICES=${GPUS[{}]} $PY -u score_img.py ce {} '$N $(seq 0 $((N-1)))
for k in $(seq 0 $((N-1))); do grep -q "^ce done $k " $D/logs/ce_$k.log || fail ce_$k; done
step metrics $PY -u score_img.py metrics
touch $D/CHAIN_DONE; log "chain done"
if [ -x $SRC/tiptoe_stage.sh ] && [ "${IMGQ_DRY:-0}" != 1 ]; then
  log "start tiptoe_stage"; $SRC/tiptoe_stage.sh >> $D/logs/tiptoe_stage.log 2>&1 && log "ok tiptoe_stage" || log "FAIL tiptoe_stage"
fi
