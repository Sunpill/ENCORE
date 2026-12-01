# Shared by the MIRACL-en baseline drivers: one log, run-once jobs with a per-job lock, a RAM ledger and a disk gate.
B=/encore/archive/miracl/base
ROOT=/encore/archive/miracl
R=/encore/runs
OLD=$R/followup_0917/baselines
DATA=/encore/base/encbench/data
PY=/encore/base/micromamba/envs/encbench/bin/python
CE=/encore/base/micromamba/envs/ce_eval/bin/python
N=32893221
NQ=799
# RAM the ledger hands out: 503 GB less the other users (about 15 GB), headroom, and while the COURIER MIRACL builds run
# (run_ours.sh, outside the ledger) their SAQ encoder's 107 GB, so that no estimate error can reach the OOM killer, which
# would pick other users' processes as readily as ours.
budget() { [ -f $ROOT/OURS_L16384_DONE ] && echo 450 || echo 340; }
mkdir -p $B/logs $B/done $B/locks $B/mem
export LD_LIBRARY_PATH=$OLD/prefix/lib:$OLD/prefix/lib64 CUDA_VISIBLE_DEVICES= HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
log() { echo "[$(date '+%F %T')] $*" >> $B/logs/driver.log; }
uuid() { nvidia-smi --query-gpu=index,uuid --format=csv,noheader | awk -F', ' -v i=$1 '$1 == i {print $2}'; }
free_gb() { df -B1G --output=avail /encore/archive | tail -1 | tr -d ' '; }
wait_disk() { local said=0; while [ "$(free_gb)" -lt $1 ]; do [ $said = 1 ] || log "waiting for $1 GB on /encore/archive ($2)"; said=1; sleep 60; done; }
wait_done() { while [ ! -f $B/done/$1 ]; do sleep 60; done; }

mem_take() {  # name GB: wait until the ledger has room, then reserve
  local said=0
  until flock $B/mem/.lock bash -c "t=\$(cat $B/mem/*.gb 2>/dev/null | awk '{s += \$1} END {print s + 0}'); [ \$((t + $2)) -le $(budget) ] && echo $2 > $B/mem/$1.gb"; do
    [ $said = 1 ] || log "$1 waiting for $2 GB of RAM"; said=1; sleep 60
  done
}

# name GB, ahead of the queue: the reservation is written at once (marked .wait), so no ordinary step (mem_take) starts
# while it waits; it waits only for granted reservations, not for other waiting priority ones, and is granted under the
# ledger lock. A smaller GB for a name already granted shrinks it at once.
mem_prio() {
  local said=0
  if [ -e $B/mem/$1.gb ] && [ ! -e $B/mem/$1.wait ] && [ $2 -le $(cat $B/mem/$1.gb) ]; then
    flock $B/mem/.lock bash -c "echo $2 > $B/mem/$1.gb"; return
  fi
  flock $B/mem/.lock bash -c "touch $B/mem/$1.wait; echo $2 > $B/mem/$1.gb"
  until flock $B/mem/.lock bash -c "cd $B/mem; t=0; for f in *.gb; do n=\${f%.gb}; [ \$n != $1 ] && [ -e \$n.wait ] && continue; t=\$((t + \$(cat \$f))); done; [ \$t -le $(budget) ] && rm $1.wait"; do
    [ $said = 1 ] || log "$1 (priority) waiting for $2 GB of RAM"; said=1; sleep 30
  done
}

# name GB command...: runs once (done/NAME), never twice at a time (locks/NAME, inherited by the command, so a restarted
# driver waits for a step an earlier driver left running), holding GB of the ledger. OUT=dir moves a partial output aside;
# DISK=GB waits for that much free space on /encore/archive first; PRIO=1 reserves with mem_prio.
job() {
  local name=$1 gb=$2; shift 2
  [ -f $B/done/$name ] && return 0
  (
    if ! flock -n 9; then
      log "$name already running; waiting"; flock 9; rm -f $B/mem/$name.gb
      # A driver killed while the step ran never marked it; the step's own exit status is in its time file.
      [ -f $B/done/$name ] || grep -q "Exit status: 0" $B/logs/$name.time 2>/dev/null && touch $B/done/$name
      [ -f $B/done/$name ]; exit
    fi
    [ -n "${OUT:-}" ] && [ -e "$OUT" ] && mv "$OUT" "$OUT.partial.$(date +%s)"
    [ -n "${DISK:-}" ] && wait_disk $DISK $name
    [ -n "${PRIO:-}" ] && mem_prio $name $gb || mem_take $name $gb
    log "$name start ($gb GB)"
    /usr/bin/time -v -o $B/logs/$name.time "$@" > $B/logs/$name.log 2>&1
    rc=$?
    rm -f $B/mem/$name.gb
    [ $rc = 0 ] && touch $B/done/$name && log "$name done" || log "$name FAIL ($rc)"
    exit $rc
  ) 9> $B/locks/$name.lock
}
