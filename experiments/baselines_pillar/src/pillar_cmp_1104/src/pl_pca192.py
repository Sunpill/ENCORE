"""DenseOn at PILLAR's embedding width: PCA 768 -> 192 fitted on the whole corpus (centered, no whitening, as PILLAR and
PACMANN reduce their encoder), applied to every document and our 400 queries, then normalized for cosine.
usage: pl_pca192.py DATASET OUTDIR
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pl_common import dense  # noqa: E402

DIM, CHUNK = 192, 1 << 18


def main():
    ds, out = sys.argv[1], Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    n, x, q, _, qids = dense(ds)
    total = np.zeros(768)
    gram = np.zeros((768, 768))
    for lo in range(0, n, CHUNK):
        c = np.asarray(x[lo:lo + CHUNK], dtype=np.float64)
        total += c.sum(0)
        gram += c.T @ c
    mean = total / n
    cov = gram / n - np.outer(mean, mean)
    w, v = np.linalg.eigh(cov)
    keep = np.argsort(w)[::-1][:DIM]
    basis = v[:, keep].astype(np.float32)
    mu = mean.astype(np.float32)

    def project(a):
        y = (np.asarray(a, dtype=np.float32) - mu) @ basis
        return (y / np.maximum(np.linalg.norm(y, axis=1, keepdims=True), 1e-12)).astype(np.float32)
    docs = np.lib.format.open_memmap(out / 'docs192.npy', mode='w+', dtype=np.float32, shape=(n, DIM))
    for lo in range(0, n, CHUNK):
        docs[lo:lo + CHUNK] = project(x[lo:lo + CHUNK])
    docs.flush()
    np.save(out / 'queries192.npy', project(q))
    (out / 'query_ids.json').write_text(json.dumps(qids))
    np.savez(out / 'pca.npz', mean=mu, basis=basis, eigenvalues=w[keep])
    meta = dict(dataset=ds, N=n, dim=DIM, variance_kept=float(w[keep].sum() / w.sum()), seconds=time.time() - t0)
    (out / 'PCA192.json').write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta), flush=True)


if __name__ == '__main__':
    main()
