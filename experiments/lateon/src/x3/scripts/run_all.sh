#!/bin/bash
# Master chain: the six corpora in the order NQ, Climate-FEVER, FEVER, HotpotQA, DBpedia, MS MARCO.
# Each corpus is complete (merged and scored per run) before the next starts, so an interruption
# leaves every finished corpus finished. Resumable: finished stages are skipped.
# The B2 codecs are trained by b2_prep.sh; a corpus feeds B2 only if its three codecs exist.
set -u
BASE=/encore/runs/lateon_x3_0930
S=$BASE/scripts
LOG=$BASE/logs
mkdir -p "$LOG"
say () { echo "[$(date '+%F %H:%M:%S')] $*" >> "$LOG/chain.log"; }
prep_running () { pgrep -u "$(id -u)" -f "scripts/b2_prep.sh" > /dev/null; }
codecs_ready () {
  local s
  for s in 20260915 20260916 20260917; do
    [ -f "$BASE/work/b2/$1/codec_s$s/CODEBOOK.json" ] || return 1
  done
  return 0
}

say "==== master chain start (pid $$) ===="
if [ ! -f "$BASE/work/b2/PREP_DONE" ] && ! prep_running; then
  ( cd "$BASE" && setsid nohup bash "$S/b2_prep.sh" >> "$LOG/b2_prep.out" 2>&1 < /dev/null & )
  say "b2 prep launched"
  sleep 5
fi

run_one () {
  local DS=$1 N=$2 B2=$3
  if [ -f "$BASE/work/$DS/CORPUS_DONE" ]; then say "$DS already done"; return 0; fi
  mkdir -p "$BASE/work/$DS"
  if [ -f "$BASE/work/$DS/B2_MODE" ]; then
    B2=$(cat "$BASE/work/$DS/B2_MODE")
  else
    if [ "$B2" = 1 ]; then
      while ! codecs_ready "$DS" && prep_running; do sleep 20; done
      codecs_ready "$DS" || { B2=0; say "$DS: codecs missing, B2 assignment skipped for this corpus"; }
    fi
    echo "$B2" > "$BASE/work/$DS/B2_MODE"
  fi
  say "==== $DS start (b2=$B2) ===="
  if bash "$S/run_corpus_x3.sh" "$DS" "$N" "$B2" >> "$LOG/${DS}_driver.out" 2>&1; then
    say "==== $DS OK ===="
    if [ "$B2" = 1 ]; then
      ( cd "$BASE" && setsid nohup bash "$S/b2_chain.sh" "$DS" >> "$LOG/b2_chain_$DS.out" 2>&1 < /dev/null & )
      say "b2 chain for $DS launched"
    fi
  else
    say "==== $DS FAILED, continuing to next ===="
  fi
  df -h /encore | tail -1 >> "$LOG/chain.log"
}

run_one nq 2681468 1
run_one climate-fever 5416593 1
run_one fever 5416568 0
run_one hotpotqa 5233329 0
run_one dbpedia 4635922 0
run_one msmarco 8841823 0
say "CHAIN COMPLETE"
touch "$BASE/CHAIN_COMPLETE"
