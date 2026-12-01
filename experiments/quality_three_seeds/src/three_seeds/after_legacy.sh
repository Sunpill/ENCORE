#!/bin/bash
# One-shot: when the NQ legacy FP16 regeneration has finished, train the three k-means on it and run the
# NQ chain for the builds leg_s1..3. Exits when done. Not a periodic monitor.
set -u
R=/encore/runs/quality_seeds_0930
cd "$R" || exit 10
while [ ! -e work/legacy_fp16/nq/COMPLETE.json ]; do sleep 10; done
echo "legacy encode finished $(date +%FT%T)"
cat work/legacy_fp16/nq/COMPLETE.json
/usr/bin/python3 -u src/run_queue.py work/queues/kmeans_legacy_nq.json logs/kmeans
echo "legacy k-means queue finished $(date +%FT%T)"
/usr/bin/python3 -u src/run_queue.py work/queues/chain_leg.json logs/chains
echo "legacy chain finished $(date +%FT%T)"
