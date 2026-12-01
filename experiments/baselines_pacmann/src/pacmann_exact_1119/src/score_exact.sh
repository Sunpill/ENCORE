#!/bin/bash
# Score the exact-delivery PACMANN rankings of the seven text workloads with each workload's own scorer (own nDCG@10,
# Crecall@32, top 32 reranked by the 17M cross-encoder). The private rankings are scored again in the same call as a
# control: their means must reproduce the PACMANN rows of the quality table. New output folders only.
R=/encore/runs
J=$R/pacmann_exact_1119
CE=/encore/base/micromamba/envs/ce_eval/bin/python
B=$R/beir4_baselines_1103
M=$R/msmarco_baselines_1103
X=$R/baseline_x3_0927
L=$J/logs
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=GPU-044b7ef2-7bca-5f9f-f195-1fe391e7c57b HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
log() { echo "[$(date '+%F %T')] $*" >> $L/score.log; }
log "launch pid $$"
until [ -f $J/out/ALL_DONE ]; do sleep 30; done
mkdir -p $J/quality

score() {  # workload scorer private-rankings-pattern
  local ds=$1 scorer=$2 priv=$3 arms="" s
  [ -f $J/quality/$ds.ok ] && return
  [ -f $J/out/$ds.ok ] || { log "skip $ds (no exact rankings)"; return; }
  for s in 1 2 3; do arms="$arms exact_s$s=$J/out/$ds/s$s/rankings.txt priv_s$s=$(printf "$priv" $s)"; done
  log "start $ds"
  if $CE -u $scorer $J/quality/$ds $arms > $L/score_$ds.log 2>&1 < /dev/null; then touch $J/quality/$ds.ok; log "ok $ds"; else log "FAIL $ds"; fi
}

score nq $X/quality/score_x3.py "$X/pacmann/runs/pac192_s%s_a1/rankings.txt"
for ds in hotpotqa fever climate-fever dbpedia; do score $ds $B/$ds/src/score_x3.py "$B/$ds/pacmann_runs/pac192_s%s/rankings.txt"; done
score msmarco $M/src/score_x3.py "$M/pacmann_runs/pac192_s%s/rankings.txt"
score miracl /encore/archive/miracl/base/src/score_x3_miracl.py "/encore/archive/miracl/base/ad/pacmann_s%s/rankings.txt"
touch $J/quality/TEXT_DONE
log "TEXT_DONE"
