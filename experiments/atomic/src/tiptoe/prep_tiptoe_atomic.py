"""Tiptoe inputs for the AToMiC text-to-image run: the Wiki6M prep_tiptoe_img.py (itself the MS MARCO prep_tiptoe.py)
with this run's corpus/ and qsets/test/ (common.py), the query count read from the query set, and the k-means seed as an
argument (1234 + seed - 1 for seeds 1-3, as the seeds campaign).

The transform is Tiptoe's own and unchanged: PCA to 192 dimensions and five signed bits, single-cluster routing
with 20% boundary duplication, exact plaintext oracle; s0 = round(32 * rms(TAS-B) / rms(ours)), t by bisection to the
native record rms 1.33, clusters = NQ's mean cluster size rounded to a multiple of 64.
usage: prep_tiptoe_atomic.py OUT [--seed 1234] [--smoke]"""
import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import faiss
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import CORPUS, QSET, QSETS  # noqa: E402
from score_atomic import metric  # noqa: E402

DIM = 192
TASB_RMS = 0.3992
NQ_DOCS, NQ_CLUSTERS = 2681468, 1280


def pca_components(x, s0):
    d = x.shape[1]
    total = np.zeros(d, dtype=np.float64)
    gram = np.zeros((d, d), dtype=np.float64)
    for i in range(0, len(x), 8192):
        z = np.rint(np.asarray(x[i:i + 8192], dtype=np.float64) * s0)
        total += z.sum(0)
        gram += z.T @ z
    mean = total / len(x)
    eigenvalues, vectors = np.linalg.eigh(gram / len(x) - np.outer(mean, mean))
    order = np.argsort(eigenvalues)[::-1]
    components = vectors[:, order[:DIM]]
    signs = np.sign(components[np.abs(components).argmax(0), np.arange(DIM)])
    return components * signs, eigenvalues[order]


def project(x, s0, components):
    out = np.empty((len(x), DIM), dtype=np.float64)
    for i in range(0, len(x), 8192):
        out[i:i + 8192] = np.rint(np.asarray(x[i:i + 8192], dtype=np.float64) * s0) @ components
    return out


def quantize(projection, t):
    return np.clip(np.rint(projection / t), -16, 15).astype(np.int8)


def rms(z):
    return math.sqrt(float((z.astype(np.float64) ** 2).mean()))


def metrics(ranks, ids, qids, rels):
    per = [metric([ids[i] for i in rank], rels[q], [ids[i] for i in rank]) for q, rank in zip(qids, ranks)]
    return {k: float(np.mean([p[k] for p in per])) for k in per[0]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out', type=Path)
    ap.add_argument('--seed', type=int, default=1234)
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--rms-target', type=float, default=1.33)
    ap.add_argument('--threads', type=int, default=16)
    a = ap.parse_args()
    out = a.out
    out.mkdir(parents=True, exist_ok=True)
    faiss.omp_set_num_threads(a.threads)
    start = time.time()
    meta = json.loads((CORPUS / 'prepared.done.json').read_text())
    qdir = QSETS / QSET
    qids = json.loads((qdir / 'query_ids.json').read_text())
    x = np.memmap(CORPUS / 'vectors_pca.f32', dtype='<f4', mode='r').reshape(meta['N'], 768)
    q = np.fromfile(qdir / 'queries_pca.f32', dtype='<f4').reshape(len(qids), 768)
    rms_ours = rms(x[:200000])
    s0 = float(round(32 * TASB_RMS / rms_ours))
    clusters = max(64, 64 * round(NQ_CLUSTERS * meta['N'] / NQ_DOCS / 64))
    print(json.dumps(dict(N=meta['N'], rms_ours=rms_ours, s0=s0, clusters=clusters, seed=a.seed)), flush=True)
    if a.smoke:
        x = x[:64]
        q = q[:3]
    k = 8 if a.smoke else clusters

    components, eigenvalues = pca_components(x, s0)
    np.save(out / 'tiptoe_pca.npy', components)
    projection = project(x, s0, components)
    qprojection = project(q, s0, components)

    sample = projection[:200000]
    lo, hi = 1e-3, 1e6
    for _ in range(80):
        mid = math.sqrt(lo * hi)
        if rms(quantize(sample, mid)) > a.rms_target:
            lo = mid
        else:
            hi = mid
    t_native = math.sqrt(lo * hi)
    z = quantize(projection, t_native)
    zq = quantize(qprojection, t_native)

    route = np.rint(np.asarray(x, dtype=np.float32) * s0).astype(np.float32)
    km = faiss.Kmeans(768, k, nredo=3, niter=25, seed=a.seed, verbose=True)
    km.train(route)
    dist, cells = km.index.search(route, 2)
    gap = dist[:, 1] - dist[:, 0]
    duplicate = gap < np.percentile(gap, 20)
    owner = np.concatenate([np.arange(len(x)), np.flatnonzero(duplicate)])
    assigned = np.concatenate([cells[:, 0], cells[duplicate, 1]])
    owner = owner[np.argsort(assigned, kind='stable')].astype('<u4')
    bounds = np.r_[0, np.cumsum(np.bincount(assigned, minlength=k))]
    assert np.all(np.diff(bounds) > 0)
    z[owner].tofile(out / 'tiptoe_records.i8')
    owner.tofile(out / 'tiptoe_rows.u32')
    (out / 'tiptoe_bounds.json').write_text(json.dumps(bounds.tolist()))
    np.save(out / 'tiptoe_centroids.npy', km.centroids)
    qi = faiss.IndexFlatIP(768)
    qi.add(km.centroids)
    _, qc = qi.search(np.rint(q * s0).astype(np.float32), 1)
    qcells = qc[:, 0]
    (out / 'tiptoe_queries.json').write_text(json.dumps(
        [dict(cluster=int(c), embedding=v.astype(int).tolist()) for c, v in zip(qcells, zq)]))
    oracle = []
    for c, v in zip(qcells, zq):
        rows = owner[bounds[c]:bounds[c + 1]]
        scores = z[rows].astype(np.int32) @ v.astype(np.int32)
        oracle.append(rows[np.lexsort((rows, -scores))[:100]].astype(int).tolist())
    (out / 'tiptoe_plaintext_oracle.json').write_text(json.dumps(oracle))
    quality = {}
    if not a.smoke:
        ids = json.loads((CORPUS / 'doc_ids.json').read_text())
        rels = json.loads((qdir / 'qrels.json').read_text())
        quality['pca192_5bit_native_rms'] = dict(t=t_native, rms=rms(z), **metrics(oracle, ids, qids, rels))
        (out / 'quality_plaintext.json').write_text(json.dumps(quality, indent=2))
    sizes = np.diff(bounds)
    manifest = dict(kmeans_seed=a.seed, documents=int(len(x)), queries=int(len(q)), dimension=DIM, slot_bits=5, clusters=k,
                    probes=1, duplicate_percentile=20, source=str(CORPUS), qset=str(qdir), s0=s0, t_native=t_native,
                    rms_target=a.rms_target, records_rms=rms(z), records_clip_fraction=float(((z == -16) | (z == 15)).mean()),
                    variance_kept_by_192=float(eigenvalues[:DIM].sum() / eigenvalues.sum()),
                    cluster_rule=dict(rule='64 * round(1280 * N / 2681468 / 64)', N=int(meta['N']), records=int(len(owner)),
                                      largest_cluster_records=int(sizes.max()), smallest_cluster_records=int(sizes.min())),
                    encoder='jina-clip-v2 Matryoshka-768 image tower (corpus) and text tower (queries), full orthogonal rotation',
                    quality_plaintext=quality, elapsed_s=time.time() - start,
                    script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (out / 'COMPLETE.json').write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest), flush=True)


if __name__ == '__main__':
    main()
