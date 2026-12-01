#!/bin/bash
# Wait for a marker file, then run one queue. One-shot, exits when the queue ends. Not a periodic monitor.
# usage: after.sh MARKER QUEUE.json LOGDIR
set -u
R=/encore/runs/quality_seeds_0930
cd "$R" || exit 10
while [ ! -e "$1" ]; do sleep 10; done
echo "marker $1 present $(date +%FT%T); starting $2"
exec /usr/bin/python3 -u src/run_queue.py "$2" "$3"
