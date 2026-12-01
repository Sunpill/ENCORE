import argparse
import hashlib
import json
from pathlib import Path
import time

import faiss
import numpy as np

BASE = Path('/encore/runs/eval_0916/quality_campaign_1789487160/fresh_nq/sweep_prepared')


def fvecs(path, x):
    with path.open('xb') as f:
        for i in range(0, len(x), 8192):
            a = np.empty((len(x[i:i+8192]), 769), dtype='<u4')
            a[:, 0] = 768
            a[:, 1:] = np.asarray(x[i:i+8192], dtype='<f4').view('<u4')
            a.tofile(f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out', type=Path)
    ap.add_argument('--smoke', action='store_true')
    a = ap.parse_args()
    out = a.out
    out.mkdir(parents=True, exist_ok=False)
    start = time.time()
    meta = json.loads((BASE/'prepared.done.json').read_text())
    x = np.memmap(BASE/'vectors_pca.f32', dtype='<f4', mode='r').reshape(meta['N'], 768)
    q = np.fromfile(BASE/'queries_pca.f32', dtype='<f4').reshape(400, 768)
    if a.smoke:
        x = x[:64]
        q = q[:3]
    assert np.allclose(np.linalg.norm(q, axis=1), 1, atol=2e-5)
    faiss.omp_set_num_threads(16)
    k = 8 if a.smoke else 1280
    route = np.rint(x*32).astype('float32')
    km = faiss.Kmeans(768, k, nredo=3, niter=25, seed=1234, verbose=True)
    km.train(route)
    dist, cells = km.index.search(route, 2)
    duplicate = dist[:, 1]-dist[:, 0] < np.percentile(dist[:, 1]-dist[:, 0], 20)
    owner = np.concatenate([np.arange(len(x)), np.flatnonzero(duplicate)])
    assigned = np.concatenate([cells[:, 0], cells[duplicate, 1]])
    owner = owner[np.argsort(assigned, kind='stable')].astype('<u4')
    bounds = np.r_[0, np.cumsum(np.bincount(assigned, minlength=k))]
    assert np.all(np.diff(bounds)>0)
    z = np.clip(route, -8, 7).astype('int8')
    zq = np.clip(np.rint(q*32), -8, 7).astype('int8')
    z[owner].tofile(out/'tiptoe_records.i8')
    owner.tofile(out/'tiptoe_rows.u32')
    (out/'tiptoe_bounds.json').write_text(json.dumps(bounds.tolist()))
    qi = faiss.IndexFlatIP(768)
    qi.add(km.centroids)
    _, qc = qi.search(np.rint(q*32), 1)
    (out/'tiptoe_queries.json').write_text(json.dumps([dict(cluster=int(c), embedding=v.astype(int).tolist()) for c, v in zip(qc[:,0], zq)]))
    oracle = []
    for c, v in zip(qc[:,0], zq):
        rows = owner[bounds[c]:bounds[c+1]]
        scores = z[rows].astype('int32')@v.astype('int32')
        oracle.append(rows[np.lexsort((rows,-scores))[:100]].astype(int).tolist())
    (out/'tiptoe_plaintext_oracle.json').write_text(json.dumps(oracle))
    np.save(out/'tiptoe_centroids.npy', km.centroids)
    fvecs(out/'pacmann_documents.fvecs', x)
    fvecs(out/'pacmann_queries.fvecs', q)
    manifest = dict(documents=len(x), queries=len(q), dimension=768, source=str(BASE),
        encoder='Same normalized DenseOn FP32 embeddings and full orthogonal rotation as COURIER; no dimensionality reduction',
        tiptoe_quantization='clip(round(32*x),-8,7); signed four-bit full768 adaptation; not original PCA192 transform',
        tiptoe_clip_fraction=float(np.mean((route < -8)|(route>7))),
        pacmann_metric='Native L2; common unit-normalized inputs preserve cosine ordering',
        prepared_sha256=hashlib.file_digest(open(BASE/'prepared.done.json','rb'),'sha256').hexdigest(),
        files={p.name:dict(bytes=p.stat().st_size,sha256=hashlib.file_digest(open(p,'rb'),'sha256').hexdigest()) for p in out.iterdir() if p.is_file()},
        elapsed_s=time.time()-start)
    (out/'COMPLETE.json').write_text(json.dumps(manifest, indent=2))


if __name__ == '__main__':
    main()
