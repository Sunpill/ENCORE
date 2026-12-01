#!/bin/bash
# Both binaries read config.txt from the working directory, so run inside the gate directory.
set -u
BASE=/encore/runs/misc_0923/ragtime
D=$1
N=$2
PORT=${3:-50077}
cd "$BASE/$D"
nohup /tmp/piano_server -port "$PORT" -database "$PWD/db.txt" -num-entries "$N" > server.log 2>&1 &
SPID=$!
sleep 10
if ! kill -0 $SPID 2>/dev/null; then echo "server died"; tail -3 server.log; exit 1; fi
echo "server pid $SPID up"
/tmp/piano_client -ip "localhost:$PORT" -thread 8 -input "$PWD/gate_list.json" -numEntries "$N" > client.log 2>&1
echo "client exit $?"
kill $SPID 2>/dev/null
