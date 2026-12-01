"""Build ONE PLAID shard from a contiguous chunk range and record its measured size.

Same build path as misc_0923/lateon_index_shards.py build mode; only the output
file naming differs so merge_score.py can pick shards up. Thread count is capped explicitly: six
concurrent builds each spawning 192 threads on 128 cores once stalled a shard for 35 minutes, so
builds run one at a time and each is held to --threads.
"""
import argparse, json, math, os, time
from pathlib import Path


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
a = ap.parse_args()

for var in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[var] = str(a.threads)

import numpy as np
import torch
from pylate import indexes

torch.set_num_threads(a.threads)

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
print(json.dumps(dict(phase='loaded', shard=a.shard, chunks=[lo, hi], documents=len(ids),
                      tokens=tokens, seconds=round(loaded - t0, 1))), flush=True)

index = indexes.PLAID(index_folder=str(a.folder), index_name='lateon', override=True,
                      nbits=a.nbits, kmeans_niters=a.kmeans_niters, low_memory=True)
index.add_documents(documents_ids=ids, documents_embeddings=emb)

result = dict(shard=a.shard, chunk_lo=lo, chunk_hi=hi, documents=len(ids), tokens=tokens,
              index_bytes=tree_bytes(a.folder), nbits=a.nbits, threads=a.threads,
              load_seconds=loaded - t0, build_seconds=time.time() - loaded,
              seconds=time.time() - t0)
tmp = a.info.with_name(a.info.name + '.tmp')
tmp.write_text(json.dumps(result, indent=2))
tmp.replace(a.info)
print(json.dumps(result), flush=True)
