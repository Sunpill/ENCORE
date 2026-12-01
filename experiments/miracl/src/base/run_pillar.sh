#!/bin/bash
# MIRACL-en Table IV rows of PILLAR (our re-implementation; the row is Tree C3 with q*): released PILLAR (MiniLM-L6-v3
# PCA-192, its own k-means orders, seeds 1-3) and our adaptation (DenseOn PCA-192 over the clustered orders of the three
# COURIER MIRACL builds), with the scripts the other corpora used (src/patch_pillar.py). Tree candidates run one process
# per clustered order, as run_split_tree.sh did for MS MARCO; Bin is not run (Table IV does not use it).
# usage: setsid nohup bash src/run_pillar.sh > /dev/null 2>&1 < /dev/null &   (restart-safe; shares lib.sh's RAM ledger)
set -uo pipefail
source /encore/archive/miracl/base/src/lib.sh
P=$B/pillar
V=$P/views
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8

views() {
  mkdir -p $P/src $V/quality/miracl/ettin-reranker-17m-v1 $V/campaign/fresh_miracl/fp32_prepared $V/seeds/work/builds/miracl
  for f in query_ids query_texts qrels; do ln -sfn $ROOT/prepared/$f.json $V/quality/miracl/$f.json; done
  # pl_score.py reads the 17M scorer's identity from here; MIRACL has no score caches, so only the model fields matter.
  cp -n $R/campaign_0915/quality/nq/ettin-reranker-17m-v1/model_metadata.json $V/quality/miracl/ettin-reranker-17m-v1/
  for f in vectors_pca.f32 queries_pca.f32 doc_ids.json query_ids.json; do ln -sfn $ROOT/prepared/$f $V/campaign/fresh_miracl/fp32_prepared/$f; done
  echo "{\"N\": $N}" > $V/campaign/fresh_miracl/fp32_prepared/prepared.done.json
  ln -sfn $ROOT/builds/L16384/s1 $V/seeds/work/builds/miracl/pub_s1
  ln -sfn $ROOT/builds/L16384/s2 $V/seeds/work/builds/miracl/leg_s2
  ln -sfn $ROOT/builds/L16384/s3 $V/seeds/work/builds/miracl/leg_s3
}

tree() {  # encoder tag...
  local enc=$1 t; shift
  for t in "$@"; do job pl_tree_${enc}_$t 60 $CE -u $P/src/pl_run.py miracl $P/index/miracl $P/work/miracl $enc tree $t & done
  wait
  job pl_merge_$enc 8 $CE $B/src/pl_merge.py $P/work/miracl/CANDIDATES_${enc}_tree "$@"
}

score() {  # encoder
  job pl_score_$1 40 env CUDA_VISIBLE_DEVICES=$(uuid 7) $CE -u $P/src/pl_score.py miracl $P/work $P/results $1 tree
}

log "pillar launch pid $$"
views
job pl_patch 1 $PY $B/src/patch_pillar.py $P/src || exit 1
job pl_index 60 $CE -u $P/src/pl_index.py miracl $P/index/miracl 96 &
( job pl_minilm 50 env CUDA_VISIBLE_DEVICES=$(uuid 7) $CE -u $P/src/pl_minilm.py miracl $P/work/miracl/minilm \
  && wait_done pl_index && tree minilm s1 s2 s3 && score minilm ) &
( job pl_pca192 30 $CE -u $P/src/pl_pca192.py miracl $P/work/miracl/denseon192 && wait_done pl_index \
  && until [ -f $ROOT/builds/L16384/s3/BUILD.json ]; do sleep 60; done && tree denseon192 pub_s1 leg_s2 leg_s3 && score denseon192 ) &
wait
log "pillar ALL DONE"
