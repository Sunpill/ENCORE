#!/bin/bash
# Remaining corpora, back to back, in the planned order.
# Each corpus is scored and bootstrapped as soon as it finishes, so an interruption leaves every
# completed corpus complete rather than leaving the whole set half-done.
set -u
BASE=/encore/runs/lateon_allcorpora_0923
P=/encore/base/micromamba/envs/encbench/bin/python

run_one () {
  DS=$1; N=$2
  echo "[$(date +%F' '%H:%M:%S)] ==== $DS start ====" >> "$BASE/logs/chain.log"
  if bash "$BASE/scripts/run_corpus.sh" "$DS" "$N" >> "$BASE/logs/${DS}_driver.out" 2>&1; then
    "$P" -u "$BASE/scripts/bootstrap_vs_courier.py" "$DS" "$BASE/results" \
      "$BASE/results/${DS}_bootstrap.json" >> "$BASE/logs/chain.log" 2>&1
    echo "[$(date +%F' '%H:%M:%S)] ==== $DS OK ====" >> "$BASE/logs/chain.log"
  else
    echo "[$(date +%F' '%H:%M:%S)] ==== $DS FAILED, continuing to next ====" >> "$BASE/logs/chain.log"
  fi
  df -h /encore | tail -1 >> "$BASE/logs/chain.log"
}

run_one climate-fever 5416593
run_one fever 5416568
run_one hotpotqa 5233329
run_one msmarco 8841823
echo "[$(date +%F' '%H:%M:%S)] CHAIN COMPLETE" >> "$BASE/logs/chain.log"
