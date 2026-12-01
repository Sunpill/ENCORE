#!/bin/bash
# RAGtime Piano backend at NQ scale: one entry per vector, 2,681,468 entries at the released
# 8,192-byte entry width. A short index list keeps the online phase small; what we want from this
# run is the hint composition, the epoch budget and the setup cost the client reports itself.
set -u
BASE=/encore/runs/misc_0923
cd "$BASE"
python3 ragtime_gate.py make ragtime/nqscale 2681468 20
cp ragtime/Piano-PIR-RAG-MODIFIED/config.txt ragtime/nqscale/
cd ragtime/nqscale
nohup /tmp/piano_server -port 50081 -database "$PWD/db.txt" -num-entries 2681468 > server.log 2>&1 &
SPID=$!
sleep 90
if ! kill -0 $SPID 2>/dev/null; then echo "server died"; tail -5 server.log; exit 1; fi
echo "server up, pid $SPID"
/usr/bin/time -v /tmp/piano_client -ip localhost:50081 -thread 16 -input "$PWD/gate_list.json" -numEntries 2681468 > client.log 2>&1
echo "client exit $?"
kill $SPID 2>/dev/null
