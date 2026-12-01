"""Train the LateOn NQ codebook with the ColBERTv2 native recipe.

Verbatim from build_native_index.make_codebook: the same rng draw order (choice for the sample
rows, then permutation for the heldout split), faiss spherical Clustering on a GPU flat index,
fp16-rounded centroids, and residual cutoffs/weights as global heldout residual quantiles.

--centroids is PINNED to 131072, which is what the published rule
  'floor power of two of 16 * sqrt(estimated corpus tokens)'
returns at LateOn NQ's measured token count (16*sqrt(266_464_562) = 261_179 -> 2**17).
The value the rule returns from the SAMPLE estimate is recorded as centroids_auto so any
disagreement with the pin is visible rather than hidden.
"""
import argparse, json, math, sys, time
from pathlib import Path

import numpy as np
import faiss

sys.path.insert(0, str(Path(__file__).resolve().parent))
from native_codec import gpu_flat, nearest, sha

DATA = Path('/encore/base/encbench/data')

ap = argparse.ArgumentParser()
ap.add_argument('dataset')
ap.add_argument('sample', type=Path, help='directory holding sample.npz and sample_doc_rows.npy')
ap.add_argument('out', type=Path, help='index root to write codec.npz / CODEBOOK.json into')
ap.add_argument('--seed', type=int, default=20260915)
ap.add_argument('--kmeans-iters', type=int, default=20)
ap.add_argument('--centroids', type=int, default=131072)
a = ap.parse_args()

t0 = time.time()
a.out.mkdir(parents=True, exist_ok=True)
stats = json.loads((DATA / a.dataset / '_stats.json').read_text())
n_docs = stats['n_docs']
rng = np.random.default_rng(a.seed)
size = min(n_docs, int(16 * math.sqrt(n_docs)))
rows = np.sort(rng.choice(n_docs, size, replace=False))
saved = np.load(a.sample / 'sample_doc_rows.npy')
assert np.array_equal(rows, saved), 'sample rows disagree with the encoder run'

with np.load(a.sample / 'sample.npz') as data:
    lengths = data['lens']
    sample = data['flat'].astype(np.float32)
assert len(lengths) == size and len(sample) == int(lengths.sum())
estimate = n_docs * float(np.mean(lengths))
heldout_n = min(50000, max(1, len(sample) // 20))
auto = 2 ** int(math.floor(math.log2(16 * math.sqrt(estimate))))
auto = min(auto, 2 ** int(math.floor(math.log2(max(1, len(sample) - heldout_n)))))
count = a.centroids or auto

permutation = rng.permutation(len(sample))
heldout = sample[permutation[:heldout_n]]
training = np.ascontiguousarray(sample[permutation[heldout_n:]])
print(json.dumps(dict(phase='kmeans', sample_tokens=len(sample), centroids=count,
                      centroids_auto=auto, estimate=estimate)), flush=True)

clustering = faiss.Clustering(128, count)
clustering.niter, clustering.seed = a.kmeans_iters, a.seed
clustering.verbose, clustering.spherical = True, True
empty_index, resource = gpu_flat(np.empty((0, 128), np.float32))
clustering.train(training, empty_index)
centroids = faiss.vector_to_array(clustering.centroids).reshape(count, 128).astype(np.float16).astype(np.float32)
del empty_index, resource

index, resource = gpu_flat(centroids)
codes = nearest(index, heldout)
residual = heldout - centroids[codes]
codec = {'centroids': centroids}
for bits in (1, 2):
    levels = 2 ** bits
    codec['cutoffs_b%d' % bits] = np.quantile(residual, np.arange(1, levels) / levels).astype(np.float32)
    codec['weights_b%d' % bits] = np.quantile(residual, (np.arange(levels) + .5) / levels).astype(np.float16).astype(np.float32)
np.savez(a.out / 'codec.npz', **codec)
np.save(a.out / 'sample_doc_rows.npy', rows)
record = dict(sample_docs=size, sample_tokens=len(sample), heldout_tokens=heldout_n,
              estimated_total_tokens=estimate, centroids=count, centroids_auto=auto,
              centroids_pinned=bool(a.centroids), formula='floor power of two of 16 * sqrt(estimated corpus tokens)',
              kmeans_iterations=a.kmeans_iters, seed=a.seed, codec_sha256=sha(a.out / 'codec.npz'),
              dtype='normalized fp16 document input, fp16 centroids, fp16 reconstruction weights',
              cutoffs='global heldout residual quantiles, np.searchsorted side=left',
              sample_doc_rows_sha256=sha(a.out / 'sample_doc_rows.npy'),
              seconds=time.time() - t0)
(a.out / 'CODEBOOK.json').write_text(json.dumps(record, indent=2) + '\n')
print(json.dumps(record), flush=True)
