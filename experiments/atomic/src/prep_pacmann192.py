"""PACMANN inputs for the AToMiC run with PACMANN's own transform, as the Wiki6M prep_pacmann192.py: PCA to 192 dimensions
fitted on the corpus (the same rotated, unit-norm jina-clip-v2 vectors every system receives) and applied to documents and
queries alike; no quantization. usage: prep_pacmann192.py OUT"""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
from common import BUILDS, QSET

BASE = BUILDS / "s1" / f"prepared_{QSET}"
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
    eigenvalues, vectors = np.linalg.eigh(gram / len(x) - np.outer(mean, mean))
    order = np.argsort(eigenvalues)[::-1]
    components = vectors[:, order[:DIM]]
    signs = np.sign(components[np.abs(components).argmax(0), np.arange(DIM)])
    return mean, components * signs, eigenvalues[order]


def project(x, mean, components):
    out = np.empty((len(x), DIM), dtype=np.float32)
    for i in range(0, len(x), CHUNK):
        out[i:i + CHUNK] = ((np.asarray(x[i:i + CHUNK], dtype=np.float64) - mean) @ components).astype(np.float32)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out', type=Path)
    out = ap.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    start = time.time()
    meta = json.loads((BASE / 'prepared.done.json').read_text())
    n, nq = meta['N'], meta['NQ']
    x = np.memmap(BASE / 'vectors_pca.f32', dtype='<f4', mode='r').reshape(n, 768)
    q = np.fromfile(BASE / 'queries_pca.f32', dtype='<f4').reshape(nq, 768)
    mean, components, eigenvalues = pca(x)
    kept = float(eigenvalues[:DIM].sum() / eigenvalues.sum())
    xp, qp = project(x, mean, components), project(q, mean, components)
    fvecs(out / 'pacmann_documents.fvecs', xp, DIM)
    fvecs(out / 'pacmann_queries.fvecs', qp, DIM)
    np.save(out / 'pca_components.npy', components.astype(np.float32))
    np.save(out / 'pca_mean.npy', mean.astype(np.float32))
    manifest = dict(documents=n, queries=nq, dimension=DIM, source=str(BASE), variance_kept=kept,
                    transform="PCA 768->192 fitted on the corpus and applied to documents and queries, as in PACMANN's own pipeline",
                    files={p.name: dict(bytes=p.stat().st_size) for p in sorted(out.iterdir()) if p.is_file()},
                    script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), elapsed_s=time.time() - start)
    (out / 'COMPLETE.json').write_text(json.dumps(manifest, indent=2))
    print('DONE', json.dumps(manifest), flush=True)


if __name__ == '__main__':
    main()
