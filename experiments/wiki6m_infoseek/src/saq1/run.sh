#!/bin/bash
# (1) The released Tiptoe and PACMANN (TAS-B encoder, released parameters, released batching) on NQ with seeds 2 and 3, so
# Table IV's released rows become 3-run means: Tiptoe k-means seed 1235/1236 (seed 1 = the existing seed-1234 run), PACMANN
# walk seed 2/3 (seed 1 = the existing run), all three scored together. (2) COURIER SAQ1 on the image-query test set: the
# three k-means builds of the image campaign, p=64, jina-reranker-m0 on the top 32.
# Unattended on the server (setsid nohup); writes only under $C; never deletes. These runs share the machine, so timings are not
# cost evidence; quality and communication counters are.
set -uo pipefail
C=/encore/runs/released_saq1img_1103
R=/encore/runs
OLD=$R/followup_0917/baselines
X=$R/baseline_x3_0927
B=$R/beir4_baselines_1103
IMG=$R/imgquery_infoseek_1103
TT=$R/seeds_pacimg_1103/build/tiptoe_ports.test
PY=/encore/base/micromamba/envs/encbench/bin/python
CE=/encore/base/micromamba/envs/ce_eval/bin/python
IPY="env HF_HOME=/encore/base/hf_cache $IMG/venv/bin/python -u"
GPU0=GPU-c31444b5-df45-f5d6-341c-a3a2ba21c625
CEGPUS=(GPU-044b7ef2-7bca-5f9f-f195-1fe391e7c57b GPU-83e09a0c-9f4d-4c2c-e224-c56893d4796e GPU-5f7b28a5-501a-06c6-f0c2-8deef48d2abe GPU-224a38c7-fbb9-b46a-e2a0-1ecc8926c528)
export LD_LIBRARY_PATH=$OLD/prefix/lib:$OLD/prefix/lib64 CUDA_VISIBLE_DEVICES= CUDA_DEVICE_ORDER=PCI_BUS_ID HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
mkdir -p $C/logs $C/released
log() { echo "[$(date '+%F %T')] $*" >> $C/logs/driver.log; }

setup() {  # seed-1 runs linked in; prep copy whose only change is the k-means seed argument
  local r=$C/released
  mkdir -p $r/tiptoe_s1 $r/pacmann_s1
  ln -sfn $OLD/inputs $r/tiptoe_s1/inputs; ln -sfn $OLD/results/tiptoe_nq $r/tiptoe_s1/tiptoe_results
  [ -f $r/tiptoe_s1/rankings.txt ] || $PY $B/tiptoe_rankings.py $r/tiptoe_s1 || return 1
  ln -sfn $OLD/results/pacmann_nq/rankings.txt $r/pacmann_s1/rankings.txt
  ln -sfn $OLD/results/pacmann_nq/cost_report.txt $r/pacmann_s1/cost_report.txt
  sed -e "s/seed=1234, verbose/seed=args.seed, verbose/" -e "/'--clusters'/a\    p.add_argument('--seed', type=int, default=1234)" \
      -e "s/manifest = dict(dataset=/manifest = dict(kmeans_seed=args.seed, dataset=/" $OLD/source_v13/prepare_ann_inputs.py > $C/src/prepare_ann_inputs_seeded.py
  [ "$(grep -c "seed=args.seed, verbose\|'--seed'\|kmeans_seed=args.seed" $C/src/prepare_ann_inputs_seeded.py)" = 3 ] || return 1
  $PY -c "import ast,sys; ast.parse(open(sys.argv[1]).read())" $C/src/prepare_ann_inputs_seeded.py || return 1
  diff $OLD/source_v13/prepare_ann_inputs.py $C/src/prepare_ann_inputs_seeded.py > $C/src/prepare_ann_inputs_seeded.diff
  log "setup done"
}

rel_tiptoe() {  # seed slot: prepare from the released TAS-B encodings, then the released Tiptoe ranking on 8 cores
  local s=$1 root=$C/released/tiptoe_s$1 off=$((20000 + 100 * $2)) cores=$((8 * $2))-$((8 * $2 + 7))
  [ -f $root/tiptoe.done ] && return 0
  mkdir -p $root; ln -sfn $OLD/encodings $root/encodings
  if [ ! -f $root/inputs/nq/COMPLETE.json ]; then
    [ -e $root/inputs ] && mv $root/inputs $root/inputs.partial.$(date +%s)
    log "released tiptoe s$s prepare (k-means seed $((1233 + s)), cores $cores)"
    OMP_NUM_THREADS=8 taskset -c $cores $PY -u $C/src/prepare_ann_inputs_seeded.py --root $root --dataset nq --clusters 1280 \
      --threads 8 --seed $((1233 + s)) > $C/logs/rel_prep_s$s.log 2>&1 || { log "released tiptoe s$s prepare FAIL"; touch $root/FAIL; return 1; }
  fi
  [ -e $root/tiptoe_results ] && mv $root/tiptoe_results $root/tiptoe_results.partial.$(date +%s)
  log "released tiptoe s$s run (cores $cores, port offset $off)"
  ( cd $root && env GOMAXPROCS=8 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 TIPTOE_PORT_OFFSET=$off \
      MATCHED_INPUT=$root/inputs/nq MATCHED_OUTPUT=$root/tiptoe_results \
      taskset -c $cores $TT -test.run '^TestMatchedBaseline$' -test.v -test.timeout 14h ) > $C/logs/rel_tiptoe_s$s.log 2>&1 \
    || { log "released tiptoe s$s run FAIL"; touch $root/FAIL; return 1; }
  $PY $B/tiptoe_rankings.py $root && touch $root/tiptoe.done && log "released tiptoe s$s done" || { log "released tiptoe s$s rankings FAIL"; touch $root/FAIL; return 1; }
}

rel_pacmann() {  # seed: the released binary (released batching) on the released inputs and graph
  local s=$1 out=$C/released/pacmann_s$1 cs=$((16 + 8 * ($1 - 2)))
  [ -f $out/DONE ] && return 0
  mkdir -p $out
  log "released pacmann s$s run (cores $cs-$((cs + 7)))"
  ( cd $out && GOMAXPROCS=8 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 taskset -c $cs-$((cs + 7)) $OLD/bin/pacmann \
      -n 2681468 -d 192 -m 32 -k 100 -q 400 -input $OLD/inputs/nq/pacmann_documents.fvecs -query $OLD/inputs/nq/pacmann_queries.fvecs \
      -output $out/rankings.txt -report $out/cost_report.txt -step 20 -parallel 3 -rtt 0 -seed $s ) > $out/run.log 2>&1 \
    && touch $out/DONE && log "released pacmann s$s done" || { log "released pacmann s$s FAIL"; touch $out/FAIL; return 1; }
}

rel_score() {
  local r=$C/released
  log "released score"
  CUDA_VISIBLE_DEVICES=$GPU0 $CE -u $X/quality/score_x3.py $r/quality \
    $(for s in 1 2 3; do echo tiptoe_s$s=$r/tiptoe_s$s/rankings.txt pacmann_s$s=$r/pacmann_s$s/rankings.txt; done) \
    > $C/logs/rel_score.log 2>&1 && log "released score done" || { log "released score FAIL"; return 1; }
}

img_saq1() {
  local k=0
  for s in 1 2 3; do
    log "image saq1 s$s search"
    taskset -c $((40 + 4 * s))-$((43 + 4 * s)) $IPY $C/src/saq1_img.py search $s > $C/logs/img_search_s$s.log 2>&1 || { log "image saq1 s$s FAIL"; return 1; }
  done
  log "image saq1 pairs"
  $IPY $C/src/saq1_img.py pairs > $C/logs/img_pairs.log 2>&1 || { log "image pairs FAIL"; return 1; }
  for g in ${CEGPUS[@]}; do
    CUDA_VISIBLE_DEVICES=$g $IPY $C/src/saq1_img.py ce $k ${#CEGPUS[@]} > $C/logs/img_ce$k.log 2>&1 &
    k=$((k + 1))
  done
  wait
  for k in $(seq 0 $((${#CEGPUS[@]} - 1))); do grep -q "^ce done $k " $C/logs/img_ce$k.log || { log "image ce$k FAIL"; return 1; }; done
  $IPY $C/src/saq1_img.py metrics > $C/logs/img_metrics.log 2>&1 && log "image saq1 done" || { log "image metrics FAIL"; return 1; }
}

log "launch pid $$"
setup || { log "setup FAIL"; exit 1; }
( rel_tiptoe 2 0 & rel_tiptoe 3 1 & rel_pacmann 2 & rel_pacmann 3 & wait
  [ -f $C/released/tiptoe_s2/tiptoe.done ] && [ -f $C/released/tiptoe_s3/tiptoe.done ] && [ -f $C/released/pacmann_s2/DONE ] \
    && [ -f $C/released/pacmann_s3/DONE ] && rel_score || log "released score skipped" ) &
img_saq1 &
wait
$PY $C/src/agg.py > $C/logs/agg.log 2>&1 || log "aggregate FAIL"
log "ALL DONE"; touch $C/ALL_DONE
