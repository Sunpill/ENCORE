#!/bin/bash
# usage: run_tiptoe19.sh ROOT TAG
#   ROOT: local SERVER dir with inputs/ (MATCHED_INPUT format, as tiptoe_pca192_0922/inputs)
#   TAG:  run name on SERVER2, e.g. climate-fever -> USER@SERVER2:/encore/remote/runs/TAG
# Runs the validated SERVER2 Tiptoe rebuild (cores 0-7, GOMAXPROCS=8, -test.timeout 14h) and copies
# runs/TAG/tiptoe_results back to ROOT/tiptoe_results (+ ROOT/tiptoe19.log, ROOT/tiptoe19_run.txt).
# Exit 0 only on success. Re-running with the same TAG after this script died re-attaches to the
# SERVER2 run if the inputs are unchanged.
# A failed SERVER2 run needs a new TAG (or removal of SERVER2 runs/TAG).
# Env (tests only): QUERY_LIMIT=N (MATCHED_QUERY_LIMIT), POLL_S (default 120),
#   TIPTOE19_VALIDATED (default /encore/remote/tiptoe_build/VALIDATED.json on SERVER2).
set -euo pipefail
[ $# -eq 2 ] || { echo "usage: $0 ROOT TAG" >&2; exit 2; }
ROOT=$(realpath -e "$1")
TAG=$2
[[ $TAG =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]] || { echo "bad TAG: $TAG" >&2; exit 2; }
POLL_S=${POLL_S:-120}
LIMIT=${QUERY_LIMIT:-}
[[ -z $LIMIT || $LIMIT =~ ^[0-9]+$ ]] || { echo "bad QUERY_LIMIT: $LIMIT" >&2; exit 2; }
R=USER@SERVER2
C=/encore/remote
D=$C/tiptoe_build
W=$C/runs/$TAG
VAL=${TIPTOE19_VALIDATED:-$D/VALIDATED.json}
SSH=(ssh -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=30 -o ServerAliveCountMax=6 -o LogLevel=ERROR "$R")
log() { echo "[$(date '+%F %T')] run_tiptoe19 $TAG: $*" >&2; }
die() { log "FAIL: $2"; exit "$1"; }
rsh1() { timeout "${T:-600}" "${SSH[@]}" -n "$@"; }
# Idempotent remote commands: retry on ssh failure (255) or timeout (124), keep other exit codes.
rsh() {
  local i rc
  for i in 1 2 3 4 5; do
    rsh1 "$@" && return 0 || rc=$?
    [ $rc = 255 ] || [ $rc = 124 ] || return $rc
    log "ssh failed (rc=$rc), retry $i/5"; sleep 30
  done
  return $rc
}

for f in tiptoe_rows.u32 tiptoe_queries.json tiptoe_records.i8 tiptoe_bounds.json; do
  [ -f "$ROOT/inputs/$f" ] || die 2 "missing $ROOT/inputs/$f"
done
[ ! -e "$ROOT/tiptoe_results" ] || die 2 "$ROOT/tiptoe_results already exists"

# The binary and SEAL/HEXL libs must be the ones recorded by the validation.
rsh "test -f $VAL && python3 -I -c '
import hashlib, json, sys
v = json.load(open(\"$VAL\"))
assert v[\"PASS\"] is True
for p, h in v[\"sha256\"].items():
    assert hashlib.sha256(open(p, \"rb\").read()).hexdigest() == h, p
'" || die 3 "VALIDATED.json missing or binary/libs changed since validation on SERVER2"

manifest_local=$(cd "$ROOT/inputs" && find . -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum)
remote_manifest() { T=1800 rsh "cd $W/inputs && find . -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum"; }

if rsh "test -f $W/runner.pid"; then
  [ "$(remote_manifest)" = "$manifest_local" ] || die 4 "$W already holds a run with different inputs; use a new TAG"
  log "attaching to existing run in $W"
else
  rsh "test ! -e $W/tiptoe_results" || die 4 "$W/tiptoe_results exists without a runner; use a new TAG"
  for i in 1 2 3; do
    log "copy $ROOT/inputs -> $R:$W/inputs (attempt $i)"
    rsh "rm -rf $W/inputs && mkdir -p $W" || die 4 "cannot prepare $W"
    tar -C "$ROOT" -cf - inputs | timeout 7200 "${SSH[@]}" "tar -C $W -xf -" && [ "$(remote_manifest)" = "$manifest_local" ] && break
    [ $i -lt 3 ] || die 4 "input copy failed or sha256 mismatch"
    sleep 60
  done
  log "launch (waits on $C/ports.lock if another run holds it)"
  # Single attempt: a retried launch could start a second runner.
  rsh1 "setsid -f $D/run_job.sh $W $LIMIT > $W/runner.out 2>&1 < /dev/null
        for i in \$(seq 30); do [ -s $W/runner.pid ] && exit 0; sleep 1; done; exit 1" \
    || rsh "test -s $W/runner.pid" || die 5 "launch failed"
fi

fails=0
while :; do
  st=$(T=60 rsh1 "cd $W && if [ -f EXIT ]; then echo done; elif [ -f runner.pid ] && grep -qs run_job.sh /proc/\$(cat runner.pid)/cmdline; then echo running; elif [ -f EXIT ]; then echo done; else echo dead; fi") || st=sshfail
  case $st in
    done) break ;;
    running) fails=0 ;;
    dead) die 6 "runner on SERVER2 ended without writing EXIT (see $W/runner.out)" ;;
    *) fails=$((fails + 1)); log "ssh poll failed ($fails/30)"; [ $fails -lt 30 ] || die 8 "lost contact with SERVER2" ;;
  esac
  sleep "$POLL_S"
done

rc=$(rsh "cat $W/EXIT") || die 6 "cannot read $W/EXIT"
rsh "grep -qx PASS $W/tiptoe.log && grep -q '^--- PASS: TestMatchedBaseline' $W/tiptoe.log && test -f $W/tiptoe_results/COMPLETE.json" \
  || die 6 "tiptoe run failed (EXIT=$rc, no PASS line); see $R:$W/tiptoe.log"
[ "$rc" = 0 ] || die 6 "tiptoe exited $rc"

remote=$(rsh "cd $W/tiptoe_results && sha256sum * | LC_ALL=C sort") || die 7 "cannot hash results on SERVER2"
tmp=$(mktemp -d "$ROOT/.tiptoe19.XXXXXX")
for i in 1 2 3; do
  log "copy results back (attempt $i)"
  rm -rf "${tmp:?}"/*
  T=7200 rsh1 "tar -C $W -cf - tiptoe_results tiptoe.log run_info.txt" | tar -C "$tmp" -xf - \
    && [ "$(cd "$tmp/tiptoe_results" && sha256sum * | LC_ALL=C sort)" = "$remote" ] && break
  [ $i -lt 3 ] || die 7 "result copy failed or sha256 mismatch; SERVER2 results stay in $W"
  sleep 60
done
[ ! -e "$ROOT/tiptoe_results" ] || die 7 "$ROOT/tiptoe_results appeared during the run; results left in $tmp"
mv "$tmp/tiptoe.log" "$ROOT/tiptoe19.log"
mv "$tmp/run_info.txt" "$ROOT/tiptoe19_run.txt"
mv "$tmp/tiptoe_results" "$ROOT/tiptoe_results"
rmdir "$tmp"
log "OK -> $ROOT/tiptoe_results ($(wc -l < "$ROOT/tiptoe_results/queries.jsonl") queries)"
