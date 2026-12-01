#!/bin/bash
# Gate, then the three L builds in parallel (GPU phases serialized by the shared gpu.lock) next to the InsPIRe shape
# measurements, then Ettin 17M scoring.
C=/encore/runs/lsweep_msmarco_1104
cd $C
PY=/encore/base/micromamba/envs/ce_eval/bin/python
export CUDA_VISIBLE_DEVICES=GPU-4ed2b07d-8b87-040c-7d41-069f56a7e760
BUILD_CPUS=60-63 $PY -u src/gate.py $C/work/gate > logs/gate.log 2>&1
if [ $? -ne 0 ]; then echo "gate FAIL $(date)" >> logs/STATUS; exit 1; fi
echo "gate PASS $(date)" >> logs/STATUS
RLIMIT_AS_GB=240 START_TIMEOUT_S=10800 SERVER_CPUS=100-107 CLIENT_CPUS=108-111 $PY -u src/lshapes.py $C/results/shapes > logs/shapes.log 2>&1 &
BUILD_CPUS=64-67 $PY -u src/lbuild.py 65536 $C/work > logs/L65536.log 2>&1 &
BUILD_CPUS=68-71 $PY -u src/lbuild.py 16384 $C/work > logs/L16384.log 2>&1 &
BUILD_CPUS=72-75 $PY -u src/lbuild.py 4096 $C/work > logs/L4096.log 2>&1 &
wait
echo "builds+shapes done $(date)" >> logs/STATUS
$PY -u src/lscore.py $C/work $C/results > logs/score.log 2>&1
echo "score exit $? $(date)" >> logs/STATUS
echo ALLDONE >> logs/STATUS
