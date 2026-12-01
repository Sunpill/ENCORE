#!/bin/bash
# NQ scale with the two-line transport change: gRPC message limit 12 MiB -> 96 MiB.
# Nothing else differs from the released code. The released build cannot get past its own limit
# here: it tries to send a 16,471,425-byte setup chunk.
set -u
BASE=/encore/runs/misc_0923
cd "$BASE/ragtime/nqscale"
rm -f client.log server.log
nohup /tmp/piano_server_mod -port 50085 -database "$PWD/db.txt" -num-entries 2681468 > server.log 2>&1 &
SPID=$!
sleep 100
kill -0 $SPID 2>/dev/null || { echo "server died"; tail -3 server.log; exit 1; }
echo "server up"
/tmp/piano_client_mod -ip localhost:50085 -thread 16 -input "$PWD/gate_list.json" -numEntries 2681468 > client.log 2>&1
echo "client exit $?"
kill $SPID 2>/dev/null
