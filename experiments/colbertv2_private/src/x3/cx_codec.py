"""Codebook of one (dataset, run): the published make_codebook, called unmodified.

Randomness that enters here, all driven by --run (seed = 20260915 + run - 1):
  1. rng = default_rng(seed); rng.choice picks the sample documents
  2. the same rng then draws the permutation that splits held-out / training tokens
  3. faiss.Clustering.seed = seed picks the initial centroids
The encoder is wrapped only to hash what the published code receives.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import numpy as np

from cx_common import (DATA, PUBLISHED_INDEX, QUERY_DIR, SEEDS, assert_floor, doc_maxlen, gpu_placement,
                       numerics, published_modules, query_maxlen, read, save, sha)


class HashingEncoder:
    def __init__(self, inner):
        self.inner, self.digest, self.docs, self.tokens = inner, hashlib.sha256(), 0, 0

    def encode(self, texts, query=False):
        out = self.inner.encode(texts, query=query)
        if not query:
            for x in out:
                self.digest.update(np.ascontiguousarray(x).tobytes())
                self.docs += 1
                self.tokens += len(x)
        return out


def compare_codecs(mine, other):
    a, b = dict(np.load(mine)), dict(np.load(other))
    out = dict(keys_equal=sorted(a) == sorted(b))
    for key in sorted(a):
        if key not in b or a[key].shape != b[key].shape:
            out[key] = dict(shape_mine=list(a[key].shape), shape_other=list(b.get(key, np.empty(0)).shape))
            continue
        diff = np.abs(a[key].astype(np.float64) - b[key].astype(np.float64))
        out[key] = dict(identical=bool(np.array_equal(a[key], b[key])), max_abs=float(diff.max()),
                        mean_abs=float(diff.mean()), values_mine=a[key].tolist() if a[key].size <= 8 else None,
                        values_other=b[key].tolist() if b[key].size <= 8 else None)
    if 'centroids' in b and a['centroids'].shape == b['centroids'].shape:
        rows_equal = np.all(a['centroids'] == b['centroids'], axis=1)
        out['centroid_rows_identical'] = int(rows_equal.sum())
        out['centroid_rows'] = int(len(rows_equal))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--dataset', required=True)
    p.add_argument('--run', type=int, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--queries', action='store_true')
    p.add_argument('--compare', type=Path, nargs='*', default=[])
    args = p.parse_args()
    import faiss
    import torch
    B, N = published_modules()
    numerics(4)
    torch.cuda.set_per_process_memory_fraction(.20)
    assert_floor()
    seed = SEEDS[args.run]
    args.out.mkdir(parents=True, exist_ok=False)
    started = time.time()
    stats = read(DATA / args.dataset / '_stats.json')
    n_docs = stats['n_docs']
    encoder = N.Encoder(doc_maxlen=doc_maxlen(args.dataset), query_maxlen=query_maxlen(args.dataset))
    gpu_placement(args.out, 'codec')
    extra = dict(dataset=args.dataset, run=args.run, seed=seed, n_docs=n_docs,
                 torch=torch.__version__, faiss=faiss.__version__, numpy=np.__version__,
                 sources={name: sha(Path(B.__file__).with_name(name))
                          for name in ['build_native_index.py', 'native_common.py']})
    if args.queries:
        qdir = QUERY_DIR / args.dataset / 'prepared'
        qids, qtexts, qrels = (read(qdir / n) for n in ['query_ids.json', 'query_texts.json', 'qrels.json'])
        assert len(qids) == len(set(qids)) == 400 and set(qids) == set(qtexts) == set(qrels)
        q = np.concatenate([encoder.encode([qtexts[k] for k in qids[i:i + 32]], query=True)
                            for i in range(0, len(qids), 32)])
        np.save(args.out / 'query_vectors.npy', q)
        theirs = PUBLISHED_INDEX[args.dataset] / 'query_vectors.npy'
        old = np.load(theirs)
        extra['queries'] = dict(shape=list(q.shape), sha256=sha(args.out / 'query_vectors.npy'),
                                published_sha256=sha(theirs), identical=bool(np.array_equal(q, old)),
                                max_abs_diff=float(np.abs(q.astype(np.float64) - old).max()),
                                source=str(qdir))
        print(json.dumps(extra['queries']), flush=True)
    wrapped = HashingEncoder(encoder)
    ns = SimpleNamespace(output=args.out, seed=seed, sample_docs=0, dataset=args.dataset, batch_size=32,
                         limit_docs=None, centroids=0, kmeans_iters=20)
    codec, index, resource = B.make_codebook(ns, wrapped, n_docs)
    del index, resource
    book = read(args.out / 'CODEBOOK.json')
    extra.update(sample_embeddings_sha256=wrapped.digest.hexdigest(), sample_docs=wrapped.docs,
                 sample_tokens=wrapped.tokens, codebook=book, elapsed_s=time.time() - started,
                 published=None, comparisons={})
    theirs = PUBLISHED_INDEX[args.dataset]
    old = read(theirs / 'CODEBOOK.json')
    extra['published'] = old
    if args.run == 1:
        extra['comparisons']['published'] = compare_codecs(args.out / 'codec.npz', theirs / 'codec.npz')
        extra['comparisons']['published'].update(
            codec_sha256_equal=book['codec_sha256'] == old['codec_sha256'],
            sample_rows_sha256_equal=book['sample_doc_rows_sha256'] == old['sample_doc_rows_sha256'],
            sample_tokens_equal=book['sample_tokens'] == old['sample_tokens'],
            estimate_equal=book['estimated_total_tokens'] == old['estimated_total_tokens'],
            centroids_equal=book['centroids'] == old['centroids'])
    for other in args.compare:
        extra['comparisons'][str(other)] = compare_codecs(args.out / 'codec.npz', other)
    save(args.out / 'CODEC_EXTRA.json', extra)
    print(json.dumps({k: v for k, v in extra.items() if k not in ('published', 'codebook')}), flush=True)
    (args.out / 'CODEC_DONE').write_text(str(time.time()))


if __name__ == '__main__':
    main()
