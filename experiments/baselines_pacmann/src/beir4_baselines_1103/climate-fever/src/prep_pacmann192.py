"""Pacmann inputs from the common DenseOn768 embeddings with Pacmann's own transform: PCA to 192
dimensions, as its paper's embedding pipeline and its MS-MARCO reproduction script do
("apply the paper's supplied 768-to-192 PCA transform").

The source vectors are the same unit-normalized DenseOn embeddings, under the same orthogonal
rotation, that every other system in the comparison receives. PCA is fitted on the corpus and
applied to documents and queries alike; centering is a common translation, so it leaves the
L2 ordering that Pacmann's graph search uses unchanged.
"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

BASE = Path('/encore/runs/eval_0916/quality_campaign_1789487160/fresh_climate-fever/sweep_prepared')
DIM = 192
CHUNK = 8192


def fvecs(path, x, dim):
    with path.open('xb') as f:
        for i in range(0, len(x), CHUNK):
            block = np.asarray(x[i:i + CHUNK], dtype='<f4')
            a = np.empty((len(block), dim + 1), dtype='<u4')
            a[:, 0] = dim
            a[:, 1:] = block.view('<u4')
            a.tofile(f)


def pca(x):
    d = x.shape[1]
    total = np.zeros(d, dtype=np.float64)
    gram = np.zeros((d, d), dtype=np.float64)
    for i in range(0, len(x), CHUNK):
        z = np.asarray(x[i:i + CHUNK], dtype=np.float64)
        total += z.sum(0)
        gram += z.T @ z
    mean = total / len(x)
    cov = gram / len(x) - np.outer(mean, mean)
    eigenvalues, vectors = np.linalg.eigh(cov)
    order = np.argsort(eigenvalues)[::-1]
    components = vectors[:, order[:DIM]]
    signs = np.sign(components[np.abs(components).argmax(0), np.arange(DIM)])
    return mean, components * signs, eigenvalues[order]


def project(x, mean, components):
    out = np.empty((len(x), DIM), dtype=np.float32)
    for i in range(0, len(x), CHUNK):
        z = np.asarray(x[i:i + CHUNK], dtype=np.float64) - mean
        out[i:i + CHUNK] = (z @ components).astype(np.float32)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out', type=Path)
    a = ap.parse_args()
    out = a.out
    out.mkdir(parents=True, exist_ok=False)
    start = time.time()
    meta = json.loads((BASE / 'prepared.done.json').read_text())
    n = meta['N']
    x = np.memmap(BASE / 'vectors_pca.f32', dtype='<f4', mode='r').reshape(n, 768)
    q = np.fromfile(BASE / 'queries_pca.f32', dtype='<f4').reshape(400, 768)
    assert np.allclose(np.linalg.norm(q, axis=1), 1, atol=2e-5)
    print('fitting PCA on %d x 768' % n, flush=True)
    mean, components, eigenvalues = pca(x)
    kept = float(eigenvalues[:DIM].sum() / eigenvalues.sum())
    print('variance kept by %d components: %.4f (%.0fs)' % (DIM, kept, time.time() - start), flush=True)
    xp = project(x, mean, components)
    qp = project(q, mean, components)
    print('projected in %.0fs; writing fvecs' % (time.time() - start), flush=True)
    fvecs(out / 'pacmann_documents.fvecs', xp, DIM)
    fvecs(out / 'pacmann_queries.fvecs', qp, DIM)
    np.save(out / 'pca_components.npy', components.astype(np.float32))
    np.save(out / 'pca_mean.npy', mean.astype(np.float32))
    manifest = dict(documents=n, queries=len(q), dimension=DIM, source=str(BASE),
                    transform='PCA 768->192 fitted on the corpus and applied to documents and queries, '
                              'as in Pacmann\'s own embedding pipeline; no quantization',
                    variance_kept=kept,
                    doc_norm_mean=float(np.linalg.norm(xp[:10000], axis=1).mean()),
                    query_norm_mean=float(np.linalg.norm(qp, axis=1).mean()),
                    files={p.name: dict(bytes=p.stat().st_size,
                                        sha256=hashlib.file_digest(open(p, 'rb'), 'sha256').hexdigest())
                           for p in sorted(out.iterdir()) if p.is_file()},
                    elapsed_s=time.time() - start)
    (out / 'COMPLETE.json').write_text(json.dumps(manifest, indent=2))
    print('DONE in %.0fs' % (time.time() - start), flush=True)


if __name__ == '__main__':
    main()
