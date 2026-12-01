#!/bin/bash
# (Re)start stage 1 detached from the ssh session. usage: GPUS="0" src/start.sh
cd /encore/archive/miracl
GPUS="${GPUS:-0}" setsid nohup bash src/run_stage1.sh >> logs/stage1_driver.log 2>&1 < /dev/null &
echo "started pid $!"
