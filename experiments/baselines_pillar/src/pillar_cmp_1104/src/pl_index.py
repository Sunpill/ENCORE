"""BM25 term-frequency index of one corpus for our PILLAR re-implementation: analyzed docs_ordered.jsonl texts (row i =
DenseOn vector row i) -> CSR doc x term tf (uint16), doc lengths, document frequencies, vocabulary; plus the analyzed
terms of the 400 evaluation queries in query order. ANALYZER = lucene (ours, default) or bluge (PILLAR-Bin's released
analyzer, pl_common.analyze_bluge).
usage: pl_index.py DATASET OUTDIR [WORKERS] [ANALYZER]
"""
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import scipy.sparse as sp

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pl_common import CORPUS, Porter, analyze, analyze_bluge, dense, queries  # noqa: E402

ANALYZE = {'lucene': analyze, 'bluge': analyze_bluge}


def work(args):
    path, lo, hi, analyzer = args
    porter, vocab, indptr, indices, tfs, dl = Porter(), {}, [0], [], [], []
    with open(path, 'rb') as f:
        f.seek(lo)
        while f.tell() < hi:
            line = f.readline()
            if not line:
                break
            row = json.loads(line)
            counts = {}
            terms = ANALYZE[analyzer](row['t'], porter)
            for t in terms:
                counts[t] = counts.get(t, 0) + 1
            for t, c in counts.items():
                indices.append(vocab.setdefault(t, len(vocab)))
                tfs.append(min(c, 65535))
            indptr.append(len(indices))
            dl.append(len(terms))
    words = [None] * len(vocab)
    for w, i in vocab.items():
        words[i] = w
    return words, np.array(indptr, np.int64), np.array(indices, np.int32), np.array(tfs, np.uint16), np.array(dl, np.int32)


def main():
    ds, out = sys.argv[1], Path(sys.argv[2])
    workers = int(sys.argv[3]) if len(sys.argv) > 3 else 64
    analyzer = sys.argv[4] if len(sys.argv) > 4 else 'lucene'
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    path = CORPUS / ds / 'docs_ordered.jsonl'
    size = path.stat().st_size
    bounds = [0]
    with open(path, 'rb') as f:
        for k in range(1, workers * 4):
            f.seek(size * k // (workers * 4))
            f.readline()
            bounds.append(f.tell())
    bounds.append(size)
    spans = [(str(path), a, b, analyzer) for a, b in zip(bounds, bounds[1:]) if b > a]
    with Pool(workers) as pool:
        parts = pool.map(work, spans, chunksize=1)
    vocab, words = {}, []
    remapped, dls = [], []
    for local_words, indptr, indices, tfs, dl in parts:
        remap = np.empty(len(local_words), np.int32)
        for i, w in enumerate(local_words):
            g = vocab.get(w)
            if g is None:
                g = vocab[w] = len(words)
                words.append(w)
            remap[i] = g
        remapped.append((indptr, remap[indices], tfs))
        dls.append(dl)
    width = len(words)
    tf = sp.vstack([sp.csr_matrix((tfs, idx, indptr), shape=(len(indptr) - 1, width)) for indptr, idx, tfs in remapped],
                   format='csr')
    tf.sort_indices()
    dl = np.concatenate(dls)
    n, _, _, ids, _ = dense(ds)
    assert tf.shape[0] == n == len(dl), (tf.shape, n, len(dl))
    with open(path) as f:
        first = json.loads(f.readline())
    assert first['id'] == ids[0]
    df = np.bincount(tf.indices, minlength=width).astype(np.int64)
    sp.save_npz(out / 'tf_csr.npz', tf, compressed=False)
    np.save(out / 'dl.npy', dl)
    np.save(out / 'df.npy', df)
    (out / 'vocab.json').write_text(json.dumps(words))
    qids, qtext, _ = queries(ds)
    porter = Porter()
    (out / 'query_terms.json').write_text(json.dumps({q: ANALYZE[analyzer](qtext[q], porter) for q in qids}))
    meta = dict(dataset=ds, analyzer=analyzer, N=int(n), vocab=width, nnz=int(tf.nnz), avgdl=float(dl.mean()), workers=workers,
                seconds=time.time() - t0)
    (out / 'INDEX.json').write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta), flush=True)


if __name__ == '__main__':
    main()
