"""Tiptoe inputs from the common DenseOn768 embeddings with Tiptoe's own transform: PCA to 192
dimensions and five signed bits, single-cluster routing with 20% boundary duplication.

Differences from the 768/4-bit adaptation (prepare_denseon.py) are confined to the transform:
  * PCA-192 fitted on precision-reduced vectors and applied uncentered, as in dim-reduce/pca.py.
  * Tiptoe's constants (x32 before rounding, /10 after projection) are tuned to TAS-B, whose
    coordinates are 11x larger than DenseOn768's unit-norm ones. The two constants are therefore
    re-derived for this encoder instead of copied:
      s0  = 32 * rms(TAS-B) / rms(DenseOn768) = 32 * 0.3992 / 0.0361 = 354  (same rounding
            precision relative to the vector norm as Tiptoe applies to TAS-B),
      t   = the divisor at which the five-bit records have the same rms as Tiptoe's own native
            records (1.33 for TAS-B), i.e. the same precision point as the official pipeline.
    A range-filling alternative (t at the 99.99th percentile of |projection| / 15) is evaluated in
    plaintext only, so that the choice of t is visible.
The plaintext oracle is exact: Tiptoe's decrypted integer scores must reproduce it.
"""
import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import faiss
import numpy as np

BASE = Path('/encore/runs/eval_0916/quality_campaign_1789487160/fresh_climate-fever/sweep_prepared')
DIM = 192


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
    per = []
    for q, rank in zip(qids, ranks):
        truth = rels[q]
        grades = [float(truth.get(str(ids[i]), 0)) for i in rank[:10]]
        ideal = sum(v / math.log2(i + 2) for i, v in enumerate(sorted(map(float, truth.values()), reverse=True)[:10]))
        per.append(dict(mrr_at10=next((1 / (i + 1) for i, v in enumerate(grades) if v > 0), 0),
                        ndcg_at10=sum(v / math.log2(i + 2) for i, v in enumerate(grades)) / ideal if ideal else 0))
    return {k: float(np.mean([p[k] for p in per])) for k in ['mrr_at10', 'ndcg_at10']}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out', type=Path)
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--s0', type=float, default=354.0)
    ap.add_argument('--rms-target', type=float, default=1.33)
    ap.add_argument('--clusters', type=int, default=1280)
    ap.add_argument('--seed', type=int, default=1234)
    ap.add_argument('--threads', type=int, default=16)
    a = ap.parse_args()
    out = a.out
    out.mkdir(parents=True, exist_ok=False)
    faiss.omp_set_num_threads(a.threads)
    start = time.time()
    meta = json.loads((BASE / 'prepared.done.json').read_text())
    x = np.memmap(BASE / 'vectors_pca.f32', dtype='<f4', mode='r').reshape(meta['N'], 768)
    q = np.fromfile(BASE / 'queries_pca.f32', dtype='<f4').reshape(400, 768)
    if a.smoke:
        x = x[:64]
        q = q[:3]
    k = 8 if a.smoke else a.clusters

    # 1. PCA to 192 dimensions on precision-reduced vectors; uncentered projection (official formula).
    components, eigenvalues = pca_components(x, a.s0)
    np.save(out / 'tiptoe_pca.npy', components)
    projection = project(x, a.s0, components)
    qprojection = project(q, a.s0, components)

    # 2. Divisor t: same rms as Tiptoe's own native five-bit records.
    sample = projection[:200000]
    lo, hi = 1e-3, 1e6
    for _ in range(80):
        mid = math.sqrt(lo * hi)
        if rms(quantize(sample, mid)) > a.rms_target:
            lo = mid
        else:
            hi = mid
    t_native = math.sqrt(lo * hi)
    t_range = float(np.percentile(np.abs(sample), 99.99) / 15.0)
    z = quantize(projection, t_native)
    zq = quantize(qprojection, t_native)

    # 3. Routing structure as in the official pipeline: k-means on precision-reduced 768-d vectors,
    #    20th-percentile boundary duplication, one highest-inner-product centroid per query.
    route = np.rint(np.asarray(x, dtype=np.float32) * a.s0).astype(np.float32)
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
    _, qc = qi.search(np.rint(q * a.s0).astype(np.float32), 1)
    qcells = qc[:, 0]
    (out / 'tiptoe_queries.json').write_text(json.dumps(
        [dict(cluster=int(c), embedding=v.astype(int).tolist()) for c, v in zip(qcells, zq)]))

    def oracle_int(zz, zzq):
        res = []
        for c, v in zip(qcells, zzq):
            rows = owner[bounds[c]:bounds[c + 1]]
            scores = zz[rows].astype(np.int32) @ v.astype(np.int32)
            res.append(rows[np.lexsort((rows, -scores))[:100]].astype(int).tolist())
        return res

    def oracle_float(xx, xxq):
        res = []
        for c, v in zip(qcells, xxq):
            rows = owner[bounds[c]:bounds[c + 1]]
            scores = np.asarray(xx[np.sort(rows)], dtype=np.float64) @ np.asarray(v, dtype=np.float64)
            srows = np.sort(rows)
            res.append(srows[np.lexsort((srows, -scores))[:100]].astype(int).tolist())
        return res

    oracle = oracle_int(z, zq)
    (out / 'tiptoe_plaintext_oracle.json').write_text(json.dumps(oracle))

    quality = {}
    if not a.smoke:
        ids = json.loads((BASE / 'doc_ids.json').read_text())
        qids = json.loads((BASE / 'query_ids.json').read_text())
        rels = json.loads((BASE / 'qrels.json').read_text())
        clip = lambda zz: float(((zz == -16) | (zz == 15)).mean())
        quality['pca192_5bit_native_rms'] = dict(t=t_native, rms=rms(z), clip_fraction=clip(z), **metrics(oracle, ids, qids, rels))
        z2, zq2 = quantize(projection, t_range), quantize(qprojection, t_range)
        quality['pca192_5bit_range_filling'] = dict(t=t_range, rms=rms(z2), clip_fraction=clip(z2), **metrics(oracle_int(z2, zq2), ids, qids, rels))
        quality['pca192_float'] = metrics(oracle_float(projection, qprojection), ids, qids, rels)
        quality['full768_float_same_routing'] = metrics(oracle_float(x, q), ids, qids, rels)
        (out / 'quality_plaintext.json').write_text(json.dumps(quality, indent=2))

    manifest = dict(kmeans_seed=a.seed, documents=int(len(x)), queries=int(len(q)), dimension=DIM, slot_bits=5, clusters=k, probes=1,
                    duplicate_percentile=20, source=str(BASE), s0=a.s0, t_native=t_native, t_range=t_range,
                    rms_target=a.rms_target, records_rms=rms(z), records_clip_fraction=float(((z == -16) | (z == 15)).mean()),
                    variance_kept_by_192=float(eigenvalues[:DIM].sum() / eigenvalues.sum()),
                    encoder='Same normalized DenseOn FP32 embeddings as COURIER (fresh_climate-fever sweep_prepared, full orthogonal rotation)',
                    transform='rint(x*s0) @ PCA192 (fitted on rint(x*s0), uncentered), / t, clip [-16,15]; routing k-means on rint(x*s0)',
                    quality_plaintext=quality, elapsed_s=time.time() - start,
                    script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    files={p.name: dict(bytes=p.stat().st_size, sha256=hashlib.sha256(p.read_bytes()).hexdigest())
                           for p in out.iterdir() if p.is_file() and p.stat().st_size < (1 << 31)})
    (out / 'COMPLETE.json').write_text(json.dumps(manifest, indent=2))
    print(json.dumps({k: v for k, v in manifest.items() if k != 'files'}), flush=True)


if __name__ == '__main__':
    main()
