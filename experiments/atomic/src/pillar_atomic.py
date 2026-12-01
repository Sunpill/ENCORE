"""PILLAR-Tree at its paper settings on AToMiC with our encoder, as the Table IV adaptation: the lexical stage indexes each
image's Wikipedia captions (reference, alt-text and attribution descriptions; images carry no other text) with our
Lucene-like analyzer and BM25 (k1 0.9, b 0.4); Tree configuration C3 (B 16, r 128, q* 8, W 400, s 8, k_s 256), uint8
block-max bounds (scale 10); clustered order = the COURIER build's strict-cap IVF clusters, each split by recursive PCA
bisection; the pool is ranked by cosine of jina-clip-v2 reduced to 192 dimensions by PCA (centered, renormalized).
usage: pillar_atomic.py index WORKERS | pca192 | tree S          (writes D/pillar/...)"""
import json, math, sys, time
from multiprocessing import Pool
from pathlib import Path
import numpy as np
import scipy.sparse as sp

sys.path.insert(0, "/encore/runs/pillar_cmp_1104/src")
from pl_common import B as BM25_B, K1, Porter, analyze  # noqa: E402
from common import BUILDS, CORPUS, D, QSET, QSETS, ROW_STRIDE, SHARDS, save  # noqa: E402

P = D / "pillar"
BSZ, R_ARY, QSTAR, WIDTH, SUB, KS = 16, 128, 8, 400, 8, 256
SCALE, KEEP = 10.0, 100
CAPTIONS = ("caption_reference_description", "caption_alt_text_description", "caption_attribution_description")


def shard_tf(args):
    si, rows = args
    import pyarrow.parquet as pq
    t = pq.read_table(SHARDS[si], columns=["image_id", *CAPTIONS]).to_pydict()
    porter, vocab, indptr, indices, tfs, dl = Porter(), {}, [0], [], [], []
    for r in rows:
        text = " ".join(s for c in CAPTIONS for s in (t[c][r] or []) if s)
        counts = {}
        terms = analyze(text, porter)
        for w in terms:
            counts[w] = counts.get(w, 0) + 1
        for w, c in counts.items():
            indices.append(vocab.setdefault(w, len(vocab)))
            tfs.append(min(c, 65535))
        indptr.append(len(indices))
        dl.append(len(terms))
    words = [None] * len(vocab)
    for w, i in vocab.items():
        words[i] = w
    return si, words, np.array(indptr, np.int64), np.array(indices, np.int32), np.array(tfs, np.uint16), np.array(dl, np.int32)


def index(workers):
    P.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    kept = np.load(CORPUS / "rows_kept.npy")
    jobs = {}
    for g in kept.tolist():
        jobs.setdefault(g // ROW_STRIDE, []).append(g % ROW_STRIDE)
    assert all(np.all(np.diff(v) > 0) for v in jobs.values())
    with Pool(workers) as pool:
        parts = sorted(pool.map(shard_tf, sorted(jobs.items()), chunksize=1))
    vocab, words, mats, dls = {}, [], [], []
    for _, local, indptr, idx, tfs, dl in parts:
        remap = np.empty(len(local), np.int32)
        for i, w in enumerate(local):
            g = vocab.get(w)
            if g is None:
                g = vocab[w] = len(words)
                words.append(w)
            remap[i] = g
        mats.append((indptr, remap[idx], tfs))
        dls.append(dl)
    width = len(words)
    tf = sp.vstack([sp.csr_matrix((v, i, p), shape=(len(p) - 1, width)) for p, i, v in mats], format="csr")
    tf.sort_indices()
    dl = np.concatenate(dls)
    assert tf.shape[0] == len(kept) == len(dl)
    df = np.bincount(tf.indices, minlength=width).astype(np.int64)
    sp.save_npz(P / "tf_csr.npz", tf, compressed=False)
    np.save(P / "dl.npy", dl)
    np.save(P / "df.npy", df)
    (P / "vocab.json").write_text(json.dumps(words))
    qids = json.loads((QSETS / QSET / "query_ids.json").read_text())
    texts = json.loads((QSETS / QSET / "query_texts.json").read_text())
    porter = Porter()
    save(P / "query_terms.json", {q: analyze(t, porter) for q, t in zip(qids, texts)})
    save(P / "INDEX.json", dict(N=int(len(kept)), vocab=width, nnz=int(tf.nnz), avgdl=float(dl.mean()),
                                empty_docs=int((dl == 0).sum()), fields=list(CAPTIONS), seconds=time.time() - t0))
    print("index done", len(kept), width, tf.nnz, int((dl == 0).sum()), flush=True)


def pca192():
    meta = json.loads((CORPUS / "prepared.done.json").read_text())
    n = meta["N"]
    x = np.memmap(CORPUS / "vectors_pca.f32", dtype=np.float32, mode="r", shape=(n, 768))
    total, gram = np.zeros(768), np.zeros((768, 768))
    for lo in range(0, n, 1 << 18):
        c = np.asarray(x[lo:lo + (1 << 18)], dtype=np.float64)
        total += c.sum(0); gram += c.T @ c
    mean = total / n
    w, v = np.linalg.eigh(gram / n - np.outer(mean, mean))
    keep = np.argsort(w)[::-1][:192]
    basis, mu = v[:, keep].astype(np.float32), mean.astype(np.float32)

    def project(a):
        y = (np.asarray(a, dtype=np.float32) - mu) @ basis
        return (y / np.maximum(np.linalg.norm(y, axis=1, keepdims=True), 1e-12)).astype(np.float32)
    P.mkdir(parents=True, exist_ok=True)
    docs = np.lib.format.open_memmap(P / "docs192.npy", mode="w+", dtype=np.float32, shape=(n, 192))
    for lo in range(0, n, 1 << 18):
        docs[lo:lo + (1 << 18)] = project(x[lo:lo + (1 << 18)])
    docs.flush()
    nq = len(json.loads((QSETS / QSET / "query_ids.json").read_text()))
    np.save(P / "queries192.npy", project(np.fromfile(QSETS / QSET / "queries_pca.f32", dtype=np.float32).reshape(nq, 768)))
    save(P / "PCA192.json", dict(N=n, variance_kept=float(w[keep].sum() / w.sum())))
    print("pca192 done", float(w[keep].sum() / w.sum()), flush=True)


def pca_order(rows, x):
    out, stack = [], [rows]
    while stack:
        r = stack.pop()
        if len(r) <= 4:
            out.extend(r.tolist())
            continue
        v = np.asarray(x[r])
        v = v - v.mean(0)
        u = np.random.RandomState(len(r)).standard_normal(v.shape[1]).astype(np.float32)
        for _ in range(8):
            u = v.T @ (v @ u)
            u /= np.linalg.norm(u) + 1e-12
        order = np.argsort(v @ u, kind="stable")
        half = len(r) // 2
        stack.append(r[order[half:]])
        stack.append(r[order[:half]])
    return out


def tf_part(tf, dl, avgdl):
    return tf * (K1 + 1) / (tf + K1 * (1 - BM25_B + BM25_B * dl / avgdl))


def tree(s):
    t0 = time.time()
    csc = sp.load_npz(P / "tf_csr.npz").tocsc()
    n = csc.shape[0]
    dl = np.load(P / "dl.npy").astype(np.float32)
    df = np.load(P / "df.npy")
    words = json.loads((P / "vocab.json").read_text())
    term_id = {w: i for i, w in enumerate(words)}
    idf = np.log1p((n - df + 0.5) / (df + 0.5)).astype(np.float32)
    avgdl = float(dl.mean())
    qterms = json.loads((P / "query_terms.json").read_text())
    qids = json.loads((QSETS / QSET / "query_ids.json").read_text())
    vec = np.load(P / "docs192.npy", mmap_mode="r")
    qv = np.load(P / "queries192.npy")
    xr = np.memmap(CORPUS / "vectors_pca.f32", dtype=np.float32, mode="r", shape=(n, 768))
    assign = np.fromfile(BUILDS / f"s{s}" / "assignment_strict_cap1.5.u32", dtype=np.uint32)
    by_cluster = np.argsort(assign, kind="stable")
    bounds = np.searchsorted(assign[by_cluster], np.arange(int(assign.max()) + 2))
    order = []
    for c in range(len(bounds) - 1):
        members = by_cluster[bounds[c]:bounds[c + 1]]
        if len(members):
            order.extend(pca_order(members, xr))
    order = np.asarray(order, dtype=np.int64)
    assert len(order) == n and len(np.unique(order)) == n
    pos = np.empty(n, np.int64)
    pos[order] = np.arange(n)
    print(json.dumps(dict(phase="order", seed=s, s=round(time.time() - t0))), flush=True)
    leaves = math.ceil(n / BSZ)
    height = math.ceil(math.log(leaves, R_ARY)) if leaves > 1 else 0
    leaf_mindl = np.full(leaves, np.inf, np.float32)
    np.minimum.at(leaf_mindl, pos // BSZ, dl)
    mindl = [leaf_mindl]
    for _ in range(height):
        prev = mindl[-1]
        mindl.append(np.concatenate([prev, np.full((-len(prev)) % R_ARY, np.inf, np.float32)]).reshape(-1, R_ARY).min(1))
    mindl = mindl[::-1]
    sub_mindl = np.full(math.ceil(n / SUB), np.inf, np.float32)
    np.minimum.at(sub_mindl, pos // SUB, dl)

    def ub(w_idf, mtf, mdl):
        val = np.where(mtf > 0, w_idf * tf_part(mtf, np.where(np.isfinite(mdl), mdl, avgdl), avgdl), 0.0)
        return np.clip(np.round(val * SCALE), 0, 255)

    def search(per_term):
        frontier = np.array([0], np.int64)
        for level in range(1, height + 1):
            kids = (frontier[:, None] * R_ARY + np.arange(R_ARY)[None, :]).ravel()
            kids = kids[kids < len(mindl[level])]
            score = np.zeros(len(kids))
            for w_idf, levels, _ in per_term:
                score += ub(w_idf, levels[level][kids], mindl[level][kids])
            frontier = kids[np.lexsort((kids, -score))[:WIDTH]]
        subs = (frontier[:, None] * (BSZ // SUB) + np.arange(BSZ // SUB)[None, :]).ravel()
        subs = subs[subs < len(sub_mindl)]
        score = np.zeros(len(subs))
        for w_idf, _, sub_max in per_term:
            score += ub(w_idf, sub_max[subs], sub_mindl[subs])
        chosen = subs[np.lexsort((subs, -score))[:KS]]
        doc_pos = (chosen[:, None] * SUB + np.arange(SUB)[None, :]).ravel()
        return order[doc_pos[doc_pos < n]]

    out = {m: [] for m in ("qstar", "allterms")}
    pools = {m: [] for m in out}
    for qi, q in enumerate(qids):
        seen, terms = set(), []
        for w in qterms[q]:
            if w not in seen:
                seen.add(w); terms.append(w)
        per_term = []
        for w in terms:
            k = term_id.get(w)
            if k is None:
                per_term.append(None); continue
            rows = csc.indices[csc.indptr[k]:csc.indptr[k + 1]].astype(np.int64)
            tfs = csc.data[csc.indptr[k]:csc.indptr[k + 1]].astype(np.float32)
            p = pos[rows]
            leaf_max = np.zeros(leaves, np.float32)
            np.maximum.at(leaf_max, p // BSZ, tfs)
            levels = [leaf_max]
            for _ in range(height):
                prev = levels[-1]
                levels.append(np.concatenate([prev, np.zeros((-len(prev)) % R_ARY, np.float32)]).reshape(-1, R_ARY).max(1))
            sub_max = np.zeros(len(sub_mindl), np.float32)
            np.maximum.at(sub_max, p // SUB, tfs)
            per_term.append((float(idf[k]), levels[::-1], sub_max))
        for mode, chosen in (("qstar", per_term[:QSTAR]), ("allterms", per_term)):
            pool = np.unique(search([x for x in chosen if x is not None]))
            s_ = np.asarray(vec[pool]) @ qv[qi] if len(pool) else np.empty(0)
            ranked = pool[np.lexsort((pool, -s_))[:KEEP]] if len(pool) else pool
            out[mode].append(" ".join(map(str, ranked.tolist())))
            pools[mode].append(int(len(pool)))
    for mode, lines in out.items():
        (P / f"rankings_c3_{mode}_s{s}.txt").write_text("\n".join(lines) + "\n")
    save(P / f"TREE_s{s}.json", dict(seed=s, N=n, height=height, mean_pool={m: float(np.mean(v)) for m, v in pools.items()},
                                     seconds=time.time() - t0))
    print("tree done", s, {m: float(np.mean(v)) for m, v in pools.items()}, flush=True)


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "index":
        index(int(sys.argv[2]))
    elif mode == "pca192":
        pca192()
    else:
        tree(int(sys.argv[2]))
