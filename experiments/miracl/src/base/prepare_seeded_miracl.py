import argparse
import hashlib
import json
from pathlib import Path
import time

import faiss
import numpy as np


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 22), b''):
            h.update(block)
    return h.hexdigest()


def pca_components(x, rounded):
    total = np.zeros(768, dtype=np.float64)
    gram = np.zeros((768, 768), dtype=np.float64)
    for i in range(0, len(x), 8192):
        z = np.asarray(x[i:i+8192], dtype=np.float64)
        if rounded:
            z = np.rint(z * 32)
        total += z.sum(0)
        gram += z.T @ z
    mean = total / len(x)
    eigenvalues, vectors = np.linalg.eigh(gram / len(x) - np.outer(mean, mean))
    components = vectors[:, np.argsort(eigenvalues)[::-1][:192]]
    # Match the deterministic sign convention used for PCA components.
    signs = np.sign(components[np.abs(components).argmax(0), np.arange(192)])
    return components * signs, mean


def fvecs(path, x, components, mean):
    with path.open('xb') as f:
        for i in range(0, len(x), 8192):
            z = ((np.asarray(x[i:i+8192]) - mean) @ components).astype('<f4')
            records = np.empty((len(z), 193), dtype='<u4')
            records[:, 0] = 192
            records[:, 1:] = z.view('<u4')
            records.tofile(f)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--dataset', required=True)
    p.add_argument('--group', default='encodings')
    p.add_argument('--out-group', default='inputs')
    p.add_argument('--clusters', type=int, default=1280)
    p.add_argument('--seed', type=int, default=1234)
    p.add_argument('--tiptoe-only', action='store_true')
    p.add_argument('--threads', type=int, default=16)
    args = p.parse_args()
    faiss.omp_set_num_threads(args.threads)
    source = args.root / args.group / args.dataset
    shards = sorted(source.glob('shard*'), key=lambda p: int(p.name[5:]))
    metas = [json.loads((s/'COMPLETE.json').read_text()) for s in shards]
    assert [m['row_start'] for m in metas] == [0] + [m['row_end'] for m in metas[:-1]]
    x = np.concatenate([np.load(s/'documents.npy', mmap_mode='r') for s in shards])
    q = np.load(shards[0]/'queries.npy')
    assert x.shape[1] == 768 and q.shape == (799, 768)
    out = args.root / args.out_group / args.dataset
    out.mkdir(parents=True, exist_ok=False)
    start = time.time()
    pc, mean = pca_components(x, rounded=True)
    np.save(out/'tiptoe_pca.npy', pc)
    z = np.empty((len(x), 192), dtype=np.int8)
    for i in range(0, len(x), 8192):
        z[i:i+8192] = np.clip(np.rint(np.rint(x[i:i+8192].astype(np.float64)*32) @ pc / 10), -16, 15).astype(np.int8)
    qz = np.clip(np.rint(np.rint(q.astype(np.float64)*32) @ pc / 10), -16, 15).astype(np.int8)
    # Native Tiptoe quantized embedding coordinate system, with 20% boundary duplication.
    route_x = np.empty(x.shape, dtype=np.float32)
    for i in range(0, len(x), 1 << 20):
        route_x[i:i + (1 << 20)] = np.rint(x[i:i + (1 << 20)]*32)
    kmeans = faiss.Kmeans(768, args.clusters, nredo=3, niter=25, seed=args.seed, verbose=True)
    kmeans.train(route_x)
    distances, assignments = kmeans.index.search(route_x, 2)
    threshold = np.percentile(distances[:, 1]-distances[:, 0], 20)
    second = (distances[:, 1]-distances[:, 0]) < threshold
    owner = np.concatenate([np.arange(len(x)), np.flatnonzero(second)])
    cells = np.concatenate([assignments[:, 0], assignments[second, 1]])
    order = np.argsort(cells, kind='stable')
    owner = owner[order].astype(np.uint32)
    bounds = np.r_[0, np.cumsum(np.bincount(cells, minlength=args.clusters))]
    assert np.all(np.diff(bounds) > 0), 'Empty clusters require explicit handling before private setup'
    np.save(out/'tiptoe_centroids.npy', kmeans.centroids)
    z[owner].tofile(out/'tiptoe_records.i8')
    owner.tofile(out/'tiptoe_rows.u32')
    (out/'tiptoe_bounds.json').write_text(json.dumps(bounds.astype(int).tolist()))
    query_index = faiss.IndexFlatIP(768)
    query_index.add(kmeans.centroids)
    _, qcells = query_index.search(np.rint(q*32).astype(np.float32), 1)
    queries = [dict(cluster=int(cell), embedding=row.astype(int).tolist()) for cell, row in zip(qcells[:, 0], qz)]
    (out/'tiptoe_queries.json').write_text(json.dumps(queries))
    top = []
    for qi, cell in enumerate(qcells[:, 0]):
        rows = owner[bounds[cell]:bounds[cell+1]]
        scores = z[rows].astype(np.int32) @ qz[qi].astype(np.int32)
        top.append(rows[np.lexsort((rows, -scores))[:100]].astype(int).tolist())
    (out/'tiptoe_plaintext_oracle.json').write_text(json.dumps(top))
    if not args.tiptoe_only:
        pc_float, mean_float = pca_components(x, rounded=False)
        np.savez(out/'pacmann_pca.npz', components=pc_float, mean=mean_float)
        fvecs(out/'pacmann_documents.fvecs', x, pc_float, mean_float)
        fvecs(out/'pacmann_queries.fvecs', q, pc_float, mean_float)
    manifest = dict(kmeans_seed=args.seed, tiptoe_only=args.tiptoe_only, dataset=args.dataset, documents=len(x), query_count=len(q), sampled=metas[0]['sampled'],
        encoder=metas[0]['model'], encoder_revision=metas[0]['model_revision'], source_shards=metas,
        tiptoe=dict(dim=192, slot_bits=5, clusters=args.clusters, probes=1, duplicate_percentile=20, query_routing_metric='inner_product',
                    quantization='clip(round(round(x*32)@P/10),-16,15)', pca='Population covariance of rounded32 vectors; uncentered projection, matching official formula',
                    adaptation='New BEIR corpus and new 1280-cluster index; precision-adjusted coordinate system consistent for corpus and query; native LHE+underhood ranking, no URL payload stage'),
        pacmann=dict(dim=192, precision='float32', pca='Centered PCA of native TAS-B float32 vectors',
                     metric='Native unmodified L2', graph_degree=32, hops=20, parallel=3, rtt_ms=0,
                     adaptation='New BEIR corpus with refitted PCA; native NGT graph and Piano; no claim to reproduce original 3.2M-document MS MARCO corpus'),
        elapsed_s=time.time()-start, script_sha256=sha(Path(__file__)),
        files={p.name:dict(bytes=p.stat().st_size, sha256=sha(p)) for p in out.iterdir() if p.is_file()})
    (out/'COMPLETE.json').write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest), flush=True)


if __name__ == '__main__':
    main()
