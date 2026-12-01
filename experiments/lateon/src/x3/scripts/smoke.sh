#!/bin/bash
# Smoke test of every adapted script on the first 3000 NQ documents. GPU 3, CPUs 16-31.
set -u
BASE=/encore/runs/lateon_x3_0930
S=$BASE/scripts
P=/encore/base/micromamba/envs/encbench/bin/python
export HF_HOME=/encore/base/hf_cache
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES=GPU-2e66e161-cfbb-9bba-06d6-f272f37dbc68
T=$BASE/work/smoke
PUB=/encore/runs/lateon_pir_b_0924/work/codec/codec.npz
rm -rf "$T"
mkdir -p "$T/chunks" "$T/run1" "$T/run2" "$T/runX"
cd "$S"
set -e
echo "== encode 3000"
taskset -c 16-31 "$P" -u lateon_encode_shard.py nq "$T/chunks" --shard 0 --shards 1 --limit 3000 \
  --consumed-dir "$T/consumed" 2>&1 | tail -3
echo "== b2 assign (published codec as a full codec and as codes-only)"
taskset -c 16-31 "$P" -u b2_assign.py --chunks "$T/chunks" --out "$T/b2" --chunk-count 1 \
  --documents 3000 --shard 0 --shards 1 --codec "pubfull=$PUB" --codes-only "pub=$PUB" 2>&1 | tail -4
echo "== build run1 (no seed passed) b2"
taskset -c 16-31 "$P" -u build_shard.py "$T/chunks" "$T/idx_r1" "$T/run1/shardinfo_b2_00.json" \
  --chunk-count 1 --shards 1 --shard 0 --nbits 2 --threads 16 --run 1 2>&1 | tail -1
taskset -c 16-31 "$P" -u shard_search.py nq "$T/idx_r1" "$T/run1/hits_b2_shard_00.json" --nbits 2 2>&1 | tail -1
echo "== build run1 again (no seed passed) b2 -> same-seed reproducibility at this size"
taskset -c 16-31 "$P" -u build_shard.py "$T/chunks" "$T/idx_rX" "$T/runX/shardinfo_b2_00.json" \
  --chunk-count 1 --shards 1 --shard 0 --nbits 2 --threads 16 --run 1 2>&1 | tail -1
taskset -c 16-31 "$P" -u shard_search.py nq "$T/idx_rX" "$T/runX/hits_b2_shard_00.json" --nbits 2 2>&1 | tail -1
echo "== build run2 (seed 43) b2"
taskset -c 16-31 "$P" -u build_shard.py "$T/chunks" "$T/idx_r2" "$T/run2/shardinfo_b2_00.json" \
  --chunk-count 1 --shards 1 --shard 0 --nbits 2 --threads 16 --run 2 --seed 43 2>&1 | tail -1
taskset -c 16-31 "$P" -u shard_search.py nq "$T/idx_r2" "$T/run2/hits_b2_shard_00.json" --nbits 2 2>&1 | tail -1
echo "== index file hashes"
for d in idx_r1 idx_rX idx_r2; do
  ( cd "$T/$d" && find . -type f | sort | xargs sha256sum | sha256sum | sed "s/-/$d (all files)/" )
done
( cd "$T/idx_r1" && find . -type f | sort | xargs ls -la | awk '{print $5, $9}' )
for f in $(cd "$T/idx_r1" && find . -type f | sort); do
  a=$(sha256sum "$T/idx_r1/$f" | cut -c1-16); b=$(sha256sum "$T/idx_rX/$f" | cut -c1-16); c=$(sha256sum "$T/idx_r2/$f" | cut -c1-16)
  echo "$f r1=$a rX=$b r2=$c $([ "$a" = "$b" ] && echo same-seed-EQUAL || echo same-seed-DIFF) $([ "$a" = "$c" ] && echo seed43-EQUAL || echo seed43-DIFF)"
done
echo "== merge"
CUDA_VISIBLE_DEVICES= "$P" -u merge_score.py nq "$T/run1" "$T/nq_b2_run1.json" --nbits 2 --shards 1 --assert-nq | head -30
echo "== token control against the published per-document counts"
CUDA_VISIBLE_DEVICES= "$P" - <<'EOF'
import json, numpy as np
from pathlib import Path
T = Path('/encore/runs/lateon_x3_0930/work/smoke')
ref = np.load('/encore/runs/lateon_pir_b_0924/work/index_nq/doclens.npy')
z = np.load(T / 'chunks/chunk_000000.npz')
print('docs', len(z['lens']), 'tokens', int(z['lens'].sum()), 'equal to published doclens[:3000]:',
      bool(np.array_equal(z['lens'], ref[:3000])), 'dtype', z['flat'].dtype, z['flat'].shape)
norms = np.linalg.norm(z['flat'].astype(np.float32), axis=1)
print('token norm min/mean/max', float(norms.min()), float(norms.mean()), float(norms.max()))
a = json.loads((T / 'run1/shardinfo_b2_00.json').read_text())
b = json.loads((T / 'run2/shardinfo_b2_00.json').read_text())
for k in ('run', 'seed_passed', 'seed_effective', 'use_triton_setting', 'n_samples_kmeans_setting', 'index_bytes', 'gpu', 'threads'):
    print(k, a[k], b[k])
h1 = json.loads((T / 'run1/hits_b2_shard_00.json').read_text())
hX = json.loads((T / 'runX/hits_b2_shard_00.json').read_text())
h2 = json.loads((T / 'run2/hits_b2_shard_00.json').read_text())
same = sum([d for d, _ in h1[q]][:10] == [d for d, _ in hX[q]][:10] for q in h1)
diff = sum([d for d, _ in h1[q]][:10] == [d for d, _ in h2[q]][:10] for q in h1)
print('queries', len(h1), 'top10 identical run1 vs run1-again', same, ' run1 vs seed43', diff)
m = json.loads((T / 'b2/assign_done/000000.json').read_text())
print(json.dumps(m['codecs']))
EOF
ls -la "$T/b2/pubfull/chunks/000000" "$T/b2/pub/codes"
cmp "$T/b2/pubfull/chunks/000000/codes.u32" "$T/b2/pub/codes/000000.u32" && echo "codes of the two codec entries identical"
echo "SMOKE_OK"
