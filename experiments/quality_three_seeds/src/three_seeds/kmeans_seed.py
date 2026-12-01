"""Deployed k-means under a system seed s (s=1 is the published configuration).

Published call (quality/build_routes.py, sha256 b27f9847...; timed copy 20260925 src/kmeans_faiss.py):
    D = float32(legacy FP16 chunks); faiss.normalize_L2(D)
    sample = D[np.random.RandomState(0).choice(N, 400000, False)]
    faiss.Kmeans(768, 4096, niter=20, seed=1, max_points_per_centroid=10000).train(sample), 4 threads
Here: RandomState(0 + s - 1), seed = 1 + s - 1. normalize_L2 is row-wise, so only the sampled rows
are read and normalized; the sample array is the same as D[idx] of the published code.

INPUT = legacy : regenerated legacy FP16 chunks (each chunk sha256-equal to the published manifest)
INPUT = sub    : substitute, float16(fresh FP32 chunk of encoder_full_run) because the legacy chunks
                 were deleted on 2026-09-28; NOT the published training input.
usage: kmeans_seed.py DATASET S INPUT OUTDIR [LEGACY_DIR]
"""
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

import faiss
import numpy as np

Q = Path('/encore/runs/campaign_0915/quality')
E = Path('/encore/runs/eval_0916/encoder_full_run_1789486361')
CHUNK = 25000
FLOOR = 80 << 30
THREADS = 4


def main():
    ds, s, mode, out = sys.argv[1], int(sys.argv[2]), sys.argv[3], Path(sys.argv[4])
    assert s >= 1 and mode in ('legacy', 'sub')
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'KMEANS.json').exists():
        print('already done', out)
        return
    sample_seed, kmeans_seed = 0 + s - 1, 1 + s - 1
    faiss.omp_set_num_threads(THREADS)
    man = json.loads((Q / ds / 'input_manifest.json').read_text())
    n = man['N']
    if mode == 'legacy':
        legacy = Path(sys.argv[5])
        done = json.loads((legacy / 'COMPLETE.json').read_text())
        assert done['status'] == 'PASS' and done['identical_chunks'] == len(man['chunks'])
        paths = [legacy / f'emb_{c:06d}.npy' for c in range(len(man['chunks']))]
    else:
        enc = json.loads((E / ds / 'COMPLETE.json').read_text())
        assert enc['N'] == n and enc['output_dtype'] == 'float32'
        paths = [Path(c['path']) for c in enc['chunks']]
    t = dict(start=time.time())
    idx = np.random.RandomState(sample_seed).choice(n, min(400000, n), False)
    sample = np.empty((len(idx), 768), dtype=np.float32)
    order = np.argsort(idx, kind='stable')
    chunk_of = idx[order] // CHUNK
    bounds = np.searchsorted(chunk_of, np.arange(len(paths) + 1))
    for c, path in enumerate(paths):
        where = order[bounds[c]:bounds[c + 1]]
        if not len(where):
            continue
        arr = np.load(path, mmap_mode='r')
        rows = np.asarray(arr[idx[where] - c * CHUNK])
        if mode == 'legacy':
            assert rows.dtype == np.float16
        else:
            assert rows.dtype == np.float32
            rows = rows.astype(np.float16)
        sample[where] = rows
    t['loaded'] = time.time()
    faiss.normalize_L2(sample)
    km = faiss.Kmeans(768, 4096, niter=20, seed=kmeans_seed, verbose=False, max_points_per_centroid=10000)
    km.train(sample)
    t['trained'] = time.time()
    c = km.centroids.reshape(4096, 768).astype(np.float32)
    ref = np.load(Q / ds / 'quantizer_raw.npz')['centroids'].astype(np.float32)
    assert shutil.disk_usage(out).free > FLOOR, 'free space below the 80 GiB floor'
    np.save(out / 'centroids.npy', c)
    cos = np.sum(c * ref, axis=1) / (np.linalg.norm(c, axis=1) * np.linalg.norm(ref, axis=1))
    result = dict(
        dataset=ds, system_seed=s, input=mode, N=n, training_points=len(idx), sample_seed=sample_seed,
        kmeans_seed=kmeans_seed, niter=20, L=4096, threads=THREADS, max_points_per_centroid=10000,
        faiss=faiss.__version__, numpy=np.__version__,
        sample_index_sha256=hashlib.sha256(idx.astype(np.int64).tobytes()).hexdigest(),
        sample_sha256=hashlib.sha256(sample.tobytes()).hexdigest(),
        centroids_sha256=hashlib.sha256(c.tobytes()).hexdigest(),
        published_centroids_sha256=hashlib.sha256(ref.tobytes()).hexdigest(),
        identical_to_published=bool(np.array_equal(c, ref)),
        rows_identical_to_published=int(np.all(c == ref, axis=1).sum()),
        max_abs_diff_vs_published=float(np.max(np.abs(c - ref))),
        same_index_cosine_min=float(cos.min()), same_index_cosine_mean=float(cos.mean()),
        obj_final=float(km.obj[-1]) if len(km.obj) else None,
        load_s=t['loaded'] - t['start'], train_s=t['trained'] - t['loaded'], finished=time.time(),
        note='timings are contended and are not a cost claim')
    (out / 'KMEANS.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
