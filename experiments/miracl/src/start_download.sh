#!/bin/bash
cd /encore/archive/miracl
setsid nohup python3 src/download.py /encore/archive/miracl >> logs/download.log 2>&1 < /dev/null &
