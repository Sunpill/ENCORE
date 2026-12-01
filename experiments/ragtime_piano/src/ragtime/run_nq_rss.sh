#!/bin/bash
set -u
cd /encore/runs/misc_0923/ragtime/nqscale
nohup /tmp/piano_server_mod -port 50087 -database "$PWD/db.txt" -num-entries 2681468 > server_rss.log 2>&1 &
SPID=$!
sleep 100
kill -0 $SPID 2>/dev/null || { echo "server died"; exit 1; }
/usr/bin/time -v /tmp/piano_client_mod -ip localhost:50087 -thread 16 -input "$PWD/gate_list.json" -numEntries 2681468 > client_rss.log 2> time_rss.log
echo "client exit $?"
kill $SPID 2>/dev/null
