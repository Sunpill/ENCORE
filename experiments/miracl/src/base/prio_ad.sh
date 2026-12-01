#!/bin/bash
# Moves the two adaptation runs still queued, ad_tt_s2 and ad_pac_s2, ahead of the RAM queue (PRIO=1), so that Table IV's
# rows [5] and [6] are complete first. The commands are run_base.sh's; its waiting copies of these two jobs are killed
# before this starts (they hold only their locks), and its score steps wait on done/ files, so they pick these runs up.
# usage: setsid nohup bash src/prio_ad.sh > /dev/null 2>&1 < /dev/null &   (restart-safe)
set -uo pipefail
source /encore/archive/miracl/base/src/lib.sh
TT=$R/seeds_pacimg_1103/build/tiptoe_ports.test
FIXED=$R/baseline_x3_0927/bin/pacmann_fixed

tiptoe() {  # name root inputs port_slot
  local name=$1 root=$2 in=$3
  wait_done ${name/_tt_/_prep_}
  OUT=$root/tiptoe_results job $name 180 bash -c "cd $root && exec env GOMAXPROCS=16 GOMEMLIMIT=170GiB \
    TIPTOE_PORT_OFFSET=$((40000 + 100 * $4)) MATCHED_INPUT=$in MATCHED_OUTPUT=$root/tiptoe_results \
    $TT -test.run '^TestMatchedBaseline\$' -test.v -test.timeout 30h" \
    && job ${name}_rank 2 $PY $B/src/tiptoe_rankings_miracl.py $root $in/tiptoe_plaintext_oracle.json
}

pac_run() {  # name binary inputs_dir out_dir seed
  mkdir -p $4
  job $1 150 bash -c "cd $4 && exec env GOMAXPROCS=8 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 \
    PACMANN_DIAG_REPORT=$4/diag.json PACMANN_CPU_REPORT=$4/cpu_report.json $2 -n $N -d 192 -m 32 -k 100 -q $NQ \
    -input $3/pacmann_documents.fvecs -query $3/pacmann_queries.fvecs -output $4/rankings.txt -report $4/cost_report.txt \
    -step 20 -parallel 3 -rtt 0 -seed $5"
}

log "prio_ad launch pid $$"
export PRIO=1
tiptoe ad_tt_s2 $B/ad/tiptoe_s2 $B/ad/tiptoe_s2/inputs 4 &
pac_run ad_pac_s2 $FIXED $B/ad/pac192 $B/ad/pacmann_s2 2 &
wait
log "prio_ad ALL DONE"
