"""Build ONE PLAID shard from a contiguous chunk range and record its measured size.

Copied from lateon_allcorpora_0923/scripts/build_shard.py. The build call is the published
one: indexes.PLAID(index_folder, index_name='lateon', override=True, nbits, kmeans_niters,
low_memory=True) followed by add_documents, threads capped at --threads.

Additions:
  --seed   passed to indexes.PLAID ONLY when given. Run 1 omits it, so the published call is
           unchanged and the library default (42) applies. Runs 2 and 3 pass 43 and 44.
  --run    recorded in the shardinfo file.
  GPU placement is asserted before any work, and the free-space floor before any write.
use_triton is never passed, so the library default stays in force.
"""
import argparse, json, math, os, shutil, time
from pathlib import Path

GIB = 1024 ** 3


def tree_bytes(path):
    total = 0
    for root, _, files in os.walk(path):
        for name in files:
            p = Path(root) / name
            if p.is_file():
                total += p.stat().st_size
    return total


def chunk_range(shard, shards, chunk_count):
    per = math.ceil(chunk_count / shards)
    return shard * per, min((shard + 1) * per, chunk_count)


ap = argparse.ArgumentParser()
ap.add_argument('chunks', type=Path)
ap.add_argument('folder', type=Path, help='index folder for this shard')
ap.add_argument('info', type=Path, help='shardinfo json to write')
ap.add_argument('--chunk-count', type=int, required=True)
ap.add_argument('--shards', type=int, required=True)
ap.add_argument('--shard', type=int, required=True)
ap.add_argument('--nbits', type=int, required=True)
ap.add_argument('--kmeans-niters', type=int, default=4)
ap.add_argument('--threads', type=int, default=32)
ap.add_argument('--seed', type=int)
ap.add_argument('--run', type=int, required=True)
ap.add_argument('--floor-gib', type=float, default=80.0)
ap.add_argument('--worker', default='A')
a = ap.parse_args()

for var in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[var] = str(a.threads)

import numpy as np
import torch
from pylate import indexes

from gpu_check import assert_placement

torch.set_num_threads(a.threads)
placement = assert_placement()
a.folder.parent.mkdir(parents=True, exist_ok=True)
free = shutil.disk_usage(a.folder.parent).free
assert free >= (a.floor_gib + 6) * GIB, 'free space %.1f GiB is below the floor' % (free / GIB)

t0 = time.time()
lo, hi = chunk_range(a.shard, a.shards, a.chunk_count)
ids, emb, tokens = [], [], 0
for c in range(lo, hi):
    with np.load(a.chunks / ('chunk_%06d.npz' % c)) as data:
        cids = [str(x) for x in data['ids']]
        lens = data['lens']
        flat = data['flat']
    offsets = np.concatenate([[0], np.cumsum(lens)])
    ids.extend(cids)
    emb.extend(flat[offsets[i]:offsets[i + 1]].astype(np.float32) for i in range(len(cids)))
    tokens += int(lens.sum())
loaded = time.time()
print(json.dumps(dict(phase='loaded', run=a.run, shard=a.shard, chunks=[lo, hi], documents=len(ids),
                      tokens=tokens, seconds=round(loaded - t0, 1))), flush=True)

kwargs = dict(index_folder=str(a.folder), index_name='lateon', override=True,
              nbits=a.nbits, kmeans_niters=a.kmeans_niters, low_memory=True)
if a.seed is not None:
    kwargs['seed'] = a.seed
index = indexes.PLAID(**kwargs)
index.add_documents(documents_ids=ids, documents_embeddings=emb)

result = dict(run=a.run, shard=a.shard, chunk_lo=lo, chunk_hi=hi, documents=len(ids), tokens=tokens,
              index_bytes=tree_bytes(a.folder), nbits=a.nbits, threads=a.threads,
              seed_passed=a.seed, seed_effective=index._index.seed,
              use_triton_setting=index._index.use_triton,
              n_samples_kmeans_setting=index._index.n_samples_kmeans,
              kmeans_niters=index._index.kmeans_niters,
              max_points_per_centroid=index._index.max_points_per_centroid,
              worker=a.worker, gpu=placement, cpu_affinity=sorted(os.sched_getaffinity(0)),
              load_seconds=loaded - t0, build_seconds=time.time() - loaded,
              seconds=time.time() - t0)
tmp = a.info.with_name(a.info.name + '.tmp')
tmp.write_text(json.dumps(result, indent=2))
tmp.replace(a.info)
print(json.dumps(result), flush=True)
