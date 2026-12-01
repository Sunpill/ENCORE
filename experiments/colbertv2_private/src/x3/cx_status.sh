#!/bin/bash
# One-screen status of the job (read-only).
cd /encore/runs/colbert_x3_0930
date
echo "--- chains"; ps -eo pid,etime,args | grep -E "cx_chain_(encode|post|geometry)" | grep -v grep | cut -c1-120
echo "--- markers"; for d in nq climate-fever fever hotpotqa dbpedia msmarco; do echo "$d: $(ls work/$d/markers 2>/dev/null | grep -v encode_tags | tr '\n' ' ')"; done
ls work/ENCODE_ALL_DONE work/POST_ALL_DONE 2>/dev/null
echo "--- encode log"; tail -n 4 logs/chain_encode.log
echo "--- post log"; tail -n 4 logs/chain_post.log
echo "--- progress"; for d in climate-fever fever hotpotqa dbpedia msmarco; do [ -d work/$d/r1/index/chunks ] && echo "$d chunks: $(ls work/$d/r1/index/chunks | grep -v tmp | wc -l) / $(($(python3 -c "import numpy as np; print(len(np.load('work/$d/chunk_offsets.npy'))-1)" 2>/dev/null)))  equal_published false: $(grep -h equal_published logs/${d}_enc_*.log 2>/dev/null | grep -c '"equal_published": false')"; done
echo "--- results"; ls results/*/run*/SEARCH_COMPLETE.json 2>/dev/null | sed 's|results/||' | tr '\n' ' '; echo
echo "--- gpu"; nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader | sed -n '6,8p'
echo "--- disk"; df -h /encore | tail -1; uptime
echo "--- failures"; ls work/*/markers/*FAILED 2>/dev/null; grep -l "Traceback" logs/*.log 2>/dev/null | head
