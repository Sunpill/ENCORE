"""Sketch-in-the-loop realized eval, generalized (env-parametrized).

Encodes any missing chunks (optionally a mod/rem slice, for multi-GPU splits),
then rebuilds route_sim's cells (same seed), selects top-R with the deployed
saqres_96B sketch, and dumps a ce_routed-compatible routed.json.

Env: SK_DS (dataset), SK_RES (chunk dir), SK_OUT (routed.json path),
     CHUNK_MOD/CHUNK_REM (encode only chunks with c % MOD == REM),
     ENCODE_ONLY=1 (stop after encoding).
"""
import os, sys, json, time, logging

BASE = "/encore/base/encbench"
sys.path.insert(0, BASE)
import numpy as np

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
log = logging.getLogger("sk_any")

from bench import data, registry

DS = os.environ.get("SK_DS", "hotpotqa")
RES = os.environ.get("SK_RES", "/encore/base/hotpotqa_chunks")
OUT = os.environ.get("SK_OUT",
                     f"/encore/base/route_results/sketchloop__{DS}.routed.json")
CHUNK = 25000
P, R = 64, 256
PLAN = ((32, 5), (64, 3), (160, 2), (96, 1))     # saqres_96B
MOD = int(os.environ.get("CHUNK_MOD", "1"))
REM = int(os.environ.get("CHUNK_REM", "0"))

os.makedirs(RES, exist_ok=True)
import torch
import faiss

spec = registry.ENCODERS["denseon"]
all_ids = data.doc_ids(DS)
N = len(all_ids)
n_ch = (N + CHUNK - 1) // CHUNK
missing = [c for c in range(n_ch)
           if c % MOD == REM
           and not os.path.exists(os.path.join(RES, f"emb_{c:06d}.npy"))]
log.info(f"ds={DS} N={N} n_ch={n_ch} my_missing={len(missing)}")

if missing:
    need = set()
    for c in missing:
        need.update(range(c * CHUNK, min(N, (c + 1) * CHUNK)))
    lo = min(need)
    texts = {}
    with open(os.path.join(BASE, "data", DS, "docs_ordered.jsonl"),
              encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i < lo:
                continue
            if i in need:
                texts[i] = json.loads(line)["t"]
    log.info(f"loaded {len(texts)} doc texts")
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(spec["hf"], device="cuda:0")
    d_prefix = ((model.prompts or {}).get("document")
                or (model.prompts or {}).get("passage") or spec.get("d_prefix", ""))
    for c in missing:
        rows = list(range(c * CHUNK, min(N, (c + 1) * CHUNK)))
        t0 = time.time()
        E = model.encode([texts[i] for i in rows], prompt=d_prefix or None,
                         batch_size=256, show_progress_bar=False,
                         convert_to_numpy=True, normalize_embeddings=True)
        np.save(os.path.join(RES, f"emb_{c:06d}.npy"), E.astype(np.float16))
        log.info(f"chunk {c} encoded ({time.time()-t0:.0f}s)")
    del model
    torch.cuda.empty_cache()

if os.environ.get("ENCODE_ONLY") == "1":
    log.info("ENCODE_ONLY done")
    sys.exit(0)

for c in range(n_ch):
    while not os.path.exists(os.path.join(RES, f"emb_{c:06d}.npy")):
        log.info(f"waiting for chunk {c} (other worker)")
        time.sleep(60)

embs = [np.load(os.path.join(RES, f"emb_{c:06d}.npy")) for c in range(n_ch)]
D = np.ascontiguousarray(np.concatenate(embs, 0).astype(np.float32))
del embs
assert D.shape[0] == N, (D.shape, N)
faiss.normalize_L2(D)
log.info(f"embeddings {D.shape}")

queries, qrels = data.load_queries_qrels(DS)
qtext = dict(queries) if not isinstance(queries, dict) else queries
qids = list(qtext)
from sentence_transformers import SentenceTransformer
qm = SentenceTransformer(spec["hf"], device="cuda:0")
q_prefix = (qm.prompts or {}).get("query") or spec.get("q_prefix", "")
Q = qm.encode([qtext[q] for q in qids], prompt=q_prefix or None, batch_size=256,
              show_progress_bar=False, convert_to_numpy=True,
              normalize_embeddings=True).astype(np.float32)
del qm
torch.cuda.empty_cache()

device = "cuda:0"
Dt = torch.from_numpy(D).to(device)
Qt = torch.from_numpy(Q).to(device)

km = faiss.Kmeans(768, 4096, niter=20, seed=1, verbose=False,
                  max_points_per_centroid=10_000)
sub = D[np.random.RandomState(0).choice(N, 400_000, False)]
km.train(sub)
C = torch.from_numpy(km.centroids.reshape(4096, 768)).to(device)
cell = torch.empty(N, dtype=torch.long, device=device)
for s in range(0, N, 200_000):
    e = min(s + 200_000, N)
    cell[s:e] = (Dt[s:e] @ C.T).argmax(1)
order = torch.argsort(cell)
bnd = torch.searchsorted(cell[order], torch.arange(4097, device=device))
qcell = Qt @ C.T
top_cells = torch.topk(qcell, P, dim=1).indices
log.info("cells built")

mu = torch.zeros(768, device=device)
for s in range(0, N, 200_000):
    e = min(s + 200_000, N)
    mu += (Dt[s:e] - C[cell[s:e]]).sum(0)
mu /= N
cov = torch.zeros(768, 768, device=device)
for s in range(0, N, 200_000):
    e = min(s + 200_000, N)
    v = Dt[s:e] - C[cell[s:e]] - mu
    cov += v.T @ v
cov /= N
w, V = torch.linalg.eigh(cov)
V = V.flip(1); w = w.flip(0).clamp(min=1e-12)
keep = sum(nd for nd, _ in PLAN)
Vk = V[:, :keep]
sig = w[:keep].sqrt()
Yhat = torch.empty((N, keep), dtype=torch.float16, device=device)
for s in range(0, N, 200_000):
    e = min(s + 200_000, N)
    Y = (Dt[s:e] - C[cell[s:e]] - mu) @ Vk
    o = 0
    for nd, b in PLAN:
        if b == 1:
            Y[:, o:o + nd] = torch.sign(Y[:, o:o + nd]) * (sig[o:o + nd] * 0.7979)
        else:
            step = (4.0 * sig[o:o + nd]) / (2 ** (b - 1))
            loq, hiq = -(2 ** (b - 1)), 2 ** (b - 1) - 1
            Y[:, o:o + nd] = torch.clamp(torch.round(Y[:, o:o + nd] / step), loq, hiq) * step
        o += nd
    Yhat[s:e] = Y.half()
log.info("saqres_96B encoded")

routed, recs = {}, []
for i, q in enumerate(qids):
    docs = [order[bnd[cc]:bnd[cc + 1]] for cc in top_cells[i].tolist()]
    cand = torch.cat(docs)
    qy = ((Qt[i] - mu) @ Vk).half()
    est = (Yhat[cand] @ qy).float() + qcell[i][cell[cand]]
    k = min(R, cand.numel())
    sel = cand[torch.topk(est, k).indices].tolist()
    routed[q] = [[all_ids[int(d)], 0.0] for d in sel]
    rel = {d_ for d_, v_ in (qrels.get(q) or {}).items() if v_ > 0}
    if rel:
        recs.append(len(rel & {x[0] for x in routed[q]}) / len(rel))
rec = float(np.mean(recs))
log.info(f"sketch-in-loop {DS} recall@R={rec:.4f}")
json.dump({"N": N, "dim": 768, "R": R,
           "configs": [{"L_d": 4096, "p": P, "avg_cands": float(R),
                        "recall_at_R_vs_qrels": rec, "routed": routed}]},
          open(OUT, "w"))
log.info(f"wrote {OUT}; SKETCHLOOP ROUTE DONE")
