"""Phase 2: train the global residual codec (faiss GPU env).

Verbatim recipe from build_native_index.make_codebook: spherical faiss k-means on a GPU flat IP
index, fp16-rounded centroids, then global held-out residual quantiles for the 1-bit and 2-bit
cutoffs/weights. Only the sample arrives from disk instead of from an in-process encoder.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import time

import faiss
import numpy as np


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 22), b''):
            h.update(block)
    return h.hexdigest()


def save(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False))


def gpu_flat(centroids):
    resource = faiss.StandardGpuResources()
    resource.setTempMemory(256 << 20)
    config = faiss.GpuIndexFlatConfig()
    config.device = 0
    config.useFloat16 = True
    index = faiss.GpuIndexFlatIP(resource, 128, config)
    index.add(np.ascontiguousarray(centroids, dtype=np.float32))
    return index, resource


def nearest(index, vectors):
    codes = []
    for start in range(0, len(vectors), 4096):
        _, found = index.search(np.ascontiguousarray(vectors[start:start + 4096], dtype=np.float32), 1)
        codes.append(found[:, 0].astype(np.uint32))
    return np.concatenate(codes)


def placement(out):
    """Record where CUDA actually put us; the broken GPU4 makes index arithmetic untrustworthy."""
    want = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    rows = subprocess.run(['nvidia-smi', '--query-compute-apps=pid,gpu_uuid',
                           '--format=csv,noheader'], capture_output=True, text=True).stdout
    mine = [r for r in rows.splitlines() if r.strip().startswith(str(os.getpid()))]
    save(Path(out) / 'GPU_PLACEMENT.json', dict(requested=want, pid=os.getpid(), rows=mine,
                                                all_compute_apps=rows.splitlines()))
    assert mine and want and want in mine[0], (want, mine, rows)
    return mine


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--sample-dir', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--seed', type=int, default=20260915)
    p.add_argument('--kmeans-iters', type=int, default=20)
    p.add_argument('--centroids', type=int, default=0)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    faiss.omp_set_num_threads(16)
    info = json.loads((args.sample_dir / 'SAMPLE_COMPLETE.json').read_text())
    assert sha(args.sample_dir / 'sample_tokens_fp16.npy') == info['sample_tokens_sha256']
    started = time.time()
    sample = np.load(args.sample_dir / 'sample_tokens_fp16.npy').astype(np.float32)
    lengths = np.load(args.sample_dir / 'sample_doclens.npy')
    n_docs, rng = info['n_docs'], np.random.default_rng(args.seed)
    estimate = n_docs * float(np.mean(lengths))
    heldout_n = min(50000, max(1, len(sample) // 20))
    count = args.centroids or 2 ** int(math.floor(math.log2(16 * math.sqrt(estimate))))
    count = min(count, 2 ** int(math.floor(math.log2(max(1, len(sample) - heldout_n)))))
    permutation = rng.permutation(len(sample))
    heldout = sample[permutation[:heldout_n]]
    training = np.ascontiguousarray(sample[permutation[heldout_n:]])
    clustering = faiss.Clustering(128, count)
    clustering.niter, clustering.seed = args.kmeans_iters, args.seed
    clustering.verbose, clustering.spherical = True, True
    empty_index, resource = gpu_flat(np.empty((0, 128), np.float32))
    place = placement(args.out)
    clustering.train(training, empty_index)
    centroids = faiss.vector_to_array(clustering.centroids).reshape(count, 128).astype(np.float16).astype(np.float32)
    del empty_index, resource
    index, resource = gpu_flat(centroids)
    codes = nearest(index, heldout)
    residual = heldout - centroids[codes]
    codec = {'centroids': centroids}
    for bits in (1, 2):
        levels = 2 ** bits
        codec[f'cutoffs_b{bits}'] = np.quantile(residual, np.arange(1, levels) / levels).astype(np.float32)
        codec[f'weights_b{bits}'] = np.quantile(residual, (np.arange(levels) + .5) / levels).astype(np.float16).astype(np.float32)
    np.savez(args.out / 'codec.npz', **codec)
    del index, resource
    save(args.out / 'CODEBOOK.json', dict(
        sample_docs=info['sample_docs'], sample_tokens=len(sample), heldout_tokens=heldout_n,
        estimated_total_tokens=estimate, centroids=count,
        formula='floor power of two of 16 * sqrt(estimated corpus tokens)',
        kmeans_iterations=args.kmeans_iters, seed=args.seed,
        codec_sha256=sha(args.out / 'codec.npz'),
        dtype='normalized fp16 document input, fp16 centroids, fp16 reconstruction weights',
        cutoffs='global heldout residual quantiles, np.searchsorted side=left',
        sample_doc_rows_sha256=info['sample_doc_rows_sha256'],
        sample_source=str(args.sample_dir), gpu_placement=place,
        faiss_version=faiss.__version__, elapsed_s=time.time() - started,
        recipe_source='campaign_0915/.../quality/build_native_index.py make_codebook, verbatim'))
    print(json.dumps(dict(centroids=count, sample_tokens=len(sample),
                          estimate=estimate, seconds=round(time.time() - started, 1))))


if __name__ == '__main__':
    main()
