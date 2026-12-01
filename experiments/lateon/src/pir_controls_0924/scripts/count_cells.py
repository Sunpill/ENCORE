"""Accumulate per-cell token counts for one shard window, against THIS session's codebook.

Why this exists. The two sessions trained the LateOn NQ codebook from the same sample rows
(sample_doc_rows.npy sha256 218a5332..., identical in both), with the same recipe, seed 20260915,
20 iterations, faiss 1.14.3 -- and got DIFFERENT centroid tables (mean absolute component
difference 0.0230; for a sample of this session's centroids the cosine to the nearest of the other
session's is 0.9963 on average, 0.9640 at worst). faiss spherical k-means at 131,072 centroids on
a GPU is not bit-reproducible.

The public padded-page geometry is a function of the per-cell token counts, so the Stage-1 bucket
count the paper will print inherits that nondeterminism. cell_token_counts is all the geometry
needs -- 131,072 int64, one megabyte, no store, no residuals -- so accumulating it here gives a
second independent page directory and turns "is 3,3xx buckets a property of LateOn or of one
k-means run?" into a measured range instead of an open question.

Assignment is faiss GpuIndexFlatIP(useFloat16=True) argmax, the same call build_native_index.py
uses.
"""
import argparse, json, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from native_codec import gpu_flat, nearest

ap = argparse.ArgumentParser()
ap.add_argument('emb', type=Path)
ap.add_argument('codec', type=Path)
ap.add_argument('out', type=Path, help='npy to write for this shard window')
ap.add_argument('--lo', type=int, required=True)
ap.add_argument('--hi', type=int, required=True)
a = ap.parse_args()

if a.out.exists():
    print(json.dumps(dict(skipped=True, out=str(a.out))), flush=True)
    raise SystemExit(0)

centroids = np.load(a.codec)['centroids']
cells = len(centroids)
index, resource = gpu_flat(centroids)
counts = np.zeros(cells, dtype=np.int64)
doclens = []
t0 = time.time()
for c in range(a.lo, a.hi):
    with np.load(a.emb / ('chunk_%06d.npz' % c)) as data:
        lens = data['lens'].astype(np.int64)
        vectors = data['flat'].astype(np.float32)
    assert len(vectors) == int(lens.sum())
    assert lens.min() > 0 and lens.max() <= 300
    codes = nearest(index, vectors)
    assert codes.max() < cells
    counts += np.bincount(codes, minlength=cells)
    doclens.append(lens.astype(np.uint16))
    print(json.dumps(dict(chunk=c, tokens=len(vectors), elapsed_s=round(time.time() - t0, 1))), flush=True)

tmp = a.out.with_suffix('.tmp.npy')
np.save(tmp, counts)
tmp.replace(a.out)
np.save(a.out.with_name(a.out.stem + '_doclens.npy'), np.concatenate(doclens))
print(json.dumps(dict(lo=a.lo, hi=a.hi, tokens=int(counts.sum()), cells=cells,
                      nonempty_cells=int((counts > 0).sum()), max_cell=int(counts.max()),
                      seconds=round(time.time() - t0, 1))), flush=True)
