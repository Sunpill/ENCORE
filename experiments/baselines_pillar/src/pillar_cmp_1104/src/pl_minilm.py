"""Released-PILLAR embeddings for one corpus: sentence-transformers/msmarco-MiniLM-L-6-v3 (the paper's MS MARCO encoder,
"the same as PACMANN"), normalized, PCA 384 -> 192 fitted on the first 100,000 documents (the released make_pca; FAISS
PCAMatrix without whitening, in numpy), applied to every document and our 400 queries, then renormalized for cosine.
The clustered order of PILLAR-Tree uses k-means on these vectors: L = 4,096, the seeds campaign's seeds (sample
RandomState(s-1), k-means seed s), nearest-centroid assignment.
usage: pl_minilm.py DATASET OUTDIR       (one visible GPU)
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, '/encore/runs/lsweep_msmarco_1104/src')
from pl_common import CORPUS, queries  # noqa: E402
from lbuild import kmeans  # noqa: E402

SNAP = Path('/encore/base/hf_cache/hub/models--sentence-transformers--msmarco-MiniLM-L-6-v3/snapshots/'
            'fea93b3df3924e5649a4e322c345f951239d2c13')
L, PCA_FIT, DIM = 4096, 100_000, 192


def main():
    ds, out = sys.argv[1], Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    torch.backends.cuda.matmul.allow_tf32 = False
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(str(SNAP), device='cuda:0')
    model.eval()
    texts = [json.loads(line)['t'] for line in (CORPUS / ds / 'docs_ordered.jsonl').open()]
    n = len(texts)

    def encode(batch):
        return model.encode(batch, batch_size=512, convert_to_numpy=True, normalize_embeddings=True,
                            show_progress_bar=False).astype(np.float32)
    fit = encode(texts[:PCA_FIT])
    mu = fit.mean(0)
    cov = np.cov((fit - mu).T, bias=True)
    w, v = np.linalg.eigh(cov)
    basis = v[:, np.argsort(w)[::-1][:DIM]].astype(np.float32)
    np.savez(out / 'pca.npz', mean=mu, basis=basis, eigenvalues=np.sort(w)[::-1][:DIM])

    def project(x):
        y = (x - mu) @ basis
        return (y / np.maximum(np.linalg.norm(y, axis=1, keepdims=True), 1e-12)).astype(np.float32)
    vec = np.lib.format.open_memmap(out / 'docs192.npy', mode='w+', dtype=np.float32, shape=(n, DIM))
    vec[:PCA_FIT] = project(fit)
    del fit
    for lo in range(PCA_FIT, n, 262144):
        vec[lo:lo + 262144] = project(encode(texts[lo:lo + 262144]))
    vec.flush()
    qids, qtext, _ = queries(ds)
    np.save(out / 'queries192.npy', project(encode([qtext[q] for q in qids])))
    (out / 'query_ids.json').write_text(json.dumps(qids))
    enc_s = time.time() - t0
    del texts
    x = np.load(out / 'docs192.npy', mmap_mode='r')
    stats = {}
    for s in (1, 2, 3):
        idx = np.sort(np.random.RandomState(s - 1).choice(n, min(n, 400000), False))
        c, obj, splits = kmeans(torch.from_numpy(np.ascontiguousarray(x[idx])).cuda(), L, seed=s)
        cn = torch.from_numpy(c / np.linalg.norm(c, axis=1, keepdims=True)).cuda()
        assign = np.empty(n, np.uint32)
        for lo in range(0, n, 1 << 18):
            assign[lo:lo + (1 << 18)] = (torch.from_numpy(np.ascontiguousarray(x[lo:lo + (1 << 18)])).cuda() @ cn.T).argmax(1).cpu().numpy()
        assign.tofile(out / f'assign_s{s}.u32')
        occ = np.bincount(assign, minlength=L)
        stats[s] = dict(obj=obj[-1], splits=splits, max=int(occ.max()), empty=int((occ == 0).sum()))
    (out / 'MINILM.json').write_text(json.dumps(dict(dataset=ds, N=n, model=str(SNAP), pca_fit=PCA_FIT, dim=DIM,
                                                     encode_s=enc_s, kmeans=stats, seconds=time.time() - t0), indent=1))
    print(json.dumps(dict(dataset=ds, N=n, encode_s=round(enc_s), seconds=round(time.time() - t0), kmeans=stats)), flush=True)


if __name__ == '__main__':
    main()
