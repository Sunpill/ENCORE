#!/bin/bash
set -u
BASE=/encore/runs/misc_0923
cd "$BASE"
python3 ragtime_gate.py make ragtime/n1m 1048576 20
cp ragtime/Piano-PIR-RAG-MODIFIED/config.txt ragtime/n1m/
cd ragtime/n1m
nohup /tmp/piano_server -port 50083 -database "$PWD/db.txt" -num-entries 1048576 > server.log 2>&1 &
SPID=$!
sleep 45
kill -0 $SPID 2>/dev/null || { echo "server died"; tail -3 server.log; exit 1; }
echo "server up"
/tmp/piano_client -ip localhost:50083 -thread 16 -input "$PWD/gate_list.json" -numEntries 1048576 > client.log 2>&1
echo "client exit $?"
kill $SPID 2>/dev/null
