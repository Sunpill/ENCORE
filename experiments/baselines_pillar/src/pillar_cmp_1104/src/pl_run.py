"""Our re-implementation of PILLAR's two retrieval structures (Nguyen et al., arXiv 2609.36326v2) in plaintext, on one
corpus and our 400 queries. PIR only transports rows, so the candidate pools are those the protocol would decode.

Bin (paper Sec. 4.1, Fig. 12; merge rule of the released mergeIntoBin): R rows, term w -> row SHA-256(w || 0)[0:8] mod R;
each term's top-t documents by single-term BM25; colliding terms merged in sorted order, de-duplicated, truncated to t.
The client reads the rows of the first beta = 3 distinct query rows (paper) or of every query term (released code).
Tree (paper Sec. 4.2, Fig. 15; upper bound of the released prepare_data.py): documents in clustered order, leaves of B,
r-ary levels; a node's bound for w is the uint8 quantum (scale 10) of idf(w) * BM25-tf(max tf in node, min dl in node);
beam of width W from the root, then sub-blocks of s documents inside the W leaves, top k_s of them; query = first q*
distinct terms (paper) or all of them (released code). Clustered order: our IVF clusters (the three paper builds) in
cluster order, each cluster split recursively along its first principal direction (PILLAR does not say how it clusters).
Both rank the pool by cosine with our DenseOn vectors; every variant keeps its top 256. With ENCODER = minilm (released
PILLAR) the cosine uses pl_minilm.py's MiniLM-L6-v3 PCA-192 vectors and the clustered order its k-means assignments;
with ENCODER = denseon192 (PILLAR's settings, our encoder) the cosine uses pl_pca192.py's DenseOn PCA-192 vectors over
the same clustered orders as denseon. An index built with the bluge analyzer (PILLAR-Bin's) scores the Bin lists with
bluge's BM25 defaults (k1 1.2, b 0.75) and caps the code variant at the released batch of 14 rows. PART = all, bin or tree.
usage: pl_run.py DATASET INDEXDIR OUTDIR [ENCODER] [PART] [TAG]     (TAG: one clustered order only)
"""
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pl_common import B as BM25_B, K1, SEEDS, TAGS, dense, queries  # noqa: E402

R_ROWS = 1_000_000
BIN_T = [250, 1000, 1500, 2000, 2500]
BETA = 3
TREE = {'C1': (64, 128, 2, 50, 16, 32), 'C2': (64, 128, 4, 50, 16, 64), 'C3': (16, 128, 8, 400, 8, 256),
        'C4': (64, 128, 8, 400, 4, 256), 'C5': (16, 8, 8, 400, 16, 256)}   # B, r, q*, W, s, k_s (paper Table 3)
SCALE = 10.0
KEEP = 256


def log(**kv):
    print(json.dumps(dict(t=round(time.time()), **kv)), flush=True)


def row_of(term):
    return int.from_bytes(hashlib.sha256(term.encode() + (0).to_bytes(4, 'big')).digest()[:8], 'big') % R_ROWS


def tf_part(tf, dl, avgdl, k1=K1, b=BM25_B):
    return tf * (k1 + 1) / (tf + k1 * (1 - b + b * dl / avgdl))


def merge(existing, incoming, hits, t):
    keep, seen, merged = hits - 1, set(), []
    i = j = 0

    def push(d):
        if d not in seen:
            seen.add(d)
            merged.append(d)
    while len(merged) < t and (i < len(existing) or j < len(incoming)):
        k = 0
        while k < keep and i < len(existing) and len(merged) < t:
            push(existing[i])
            i += 1
            k += 1
        if j < len(incoming):
            push(incoming[j])
            j += 1
        elif i < len(existing):
            push(existing[i])
            i += 1
        else:
            break
    return merged


def rank_pool(pool, qvec, vec, ids):
    pool = np.unique(np.asarray(pool, dtype=np.int64))
    if len(pool) == 0:
        return [], 0
    s = vec[pool] @ qvec
    order = np.lexsort((pool, -s))[:KEEP]
    return [ids[i] for i in pool[order]], len(pool)


def pca_order(rows, x):
    """Recursive bisection along the first principal direction (power iteration), leaves of <= 4 documents."""
    out, stack = [], [rows]
    while stack:
        r = stack.pop()
        if len(r) <= 4:
            out.extend(r.tolist())
            continue
        v = x[r] - x[r].mean(0)
        u = np.random.RandomState(len(r)).standard_normal(v.shape[1]).astype(np.float32)
        for _ in range(8):
            u = v.T @ (v @ u)
            u /= np.linalg.norm(u) + 1e-12
        p = v @ u
        order = np.argsort(p, kind='stable')
        half = len(r) // 2
        stack.append(r[order[half:]])
        stack.append(r[order[:half]])
    return out


def main():
    ds, index_dir, out = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
    encoder = sys.argv[4] if len(sys.argv) > 4 else 'denseon'
    part = sys.argv[5] if len(sys.argv) > 5 else 'all'
    out.mkdir(parents=True, exist_ok=True)
    bluge = json.loads((index_dir / 'INDEX.json').read_text()).get('analyzer') == 'bluge'
    bin_k1, bin_b = (1.2, 0.75) if bluge else (K1, BM25_B)
    t0 = time.time()
    tf = sp.load_npz(index_dir / 'tf_csr.npz')
    dl = np.load(index_dir / 'dl.npy').astype(np.float32)
    df = np.load(index_dir / 'df.npy')
    words = json.loads((index_dir / 'vocab.json').read_text())
    qterms = json.loads((index_dir / 'query_terms.json').read_text())
    n = tf.shape[0]
    avgdl = float(dl.mean())
    idf = np.log1p((n - df + 0.5) / (df + 0.5)).astype(np.float32)
    term_id = {w: i for i, w in enumerate(words)}
    csc = tf.tocsc()
    del tf
    n_dense, vec_mm, qv, ids, dense_qids = dense(ds)
    assert n_dense == n
    qids, _, qrels = queries(ds)
    assert dense_qids == qids
    if encoder == 'minilm':
        mini = out / 'minilm'
        vec = np.load(mini / 'docs192.npy')
        qv = np.load(mini / 'queries192.npy')
        assert json.loads((mini / 'query_ids.json').read_text()) == qids and vec.shape[0] == n
        tree_orders = [(f's{s}', mini / f'assign_s{s}.u32') for s in (1, 2, 3)]
        order_vec = vec
    elif encoder == 'denseon192':
        sub = out / 'denseon192'
        vec = np.load(sub / 'docs192.npy')
        qv = np.load(sub / 'queries192.npy')
        assert json.loads((sub / 'query_ids.json').read_text()) == qids and vec.shape[0] == n
        tree_orders = [(tag, SEEDS / 'work/builds' / ds / tag / 'prepared' / 'assignment_strict_cap1.5.u32') for tag in TAGS]
        order_vec = vec_mm
    else:
        vec = np.ascontiguousarray(vec_mm)
        tree_orders = [(tag, SEEDS / 'work/builds' / ds / tag / 'prepared' / 'assignment_strict_cap1.5.u32') for tag in TAGS]
        order_vec = vec
    only = sys.argv[6] if len(sys.argv) > 6 else None
    if only:
        tree_orders = [o for o in tree_orders if o[0] == only]
    qrow = {q: i for i, q in enumerate(qids)}
    log(phase='loaded', dataset=ds, N=n, vocab=len(words), s=round(time.time() - t0))

    def postings(w):
        k = term_id.get(w)
        if k is None:
            return np.empty(0, np.int64), np.empty(0, np.float32), 0.0
        a, b = csc.indptr[k], csc.indptr[k + 1]
        return csc.indices[a:b].astype(np.int64), csc.data[a:b].astype(np.float32), float(idf[k])

    def distinct(terms):
        seen, outl = set(), []
        for t in terms:
            if t not in seen:
                seen.add(t)
                outl.append(t)
        return outl

    results = {}
    # BM25 alone (sanity of the analyzer and the scorer)
    bm = {}
    for q in (qids if encoder == 'denseon' else []):
        acc = np.zeros(n, np.float32)
        for w in distinct(qterms[q]):
            rows, tfs, w_idf = postings(w)
            acc[rows] += w_idf * tf_part(tfs, dl[rows], avgdl)
        top = np.argpartition(-acc, 1000)[:1000]
        top = top[np.lexsort((top, -acc[top]))]
        bm[q] = [ids[i] for i in top[:KEEP]]
    if bm:
        results['bm25'] = dict(ranked=bm)
        log(phase='bm25', dataset=ds)

    # Bin
    vocab_rows = {}
    for w in words:
        vocab_rows.setdefault(row_of(w), []).append(w)
    bin_variants = (('beta3', BETA), ('code14', 14)) if bluge else (('beta3', BETA), ('allterms', None))
    for name, cap in (bin_variants if part in ('all', 'bin') else ()):
        wanted_rows = {}
        for q in qids:
            rows_q = []
            for w in qterms[q]:
                r = row_of(w)
                if r not in rows_q:
                    rows_q.append(r)
            wanted_rows[q] = rows_q[:cap] if cap else rows_q
        need = sorted({r for v in wanted_rows.values() for r in v})
        top_cache = {}
        for t in BIN_T:
            content = {}
            for r in need:
                existing, hits = [], 0
                for w in sorted(vocab_rows.get(r, [])):
                    key = (w, t)
                    if key not in top_cache:
                        rows, tfs, _ = postings(w)
                        s = tf_part(tfs, dl[rows], avgdl, bin_k1, bin_b)
                        o = np.lexsort((rows, -s))[:t]
                        top_cache[key] = rows[o].tolist()
                    hits += 1
                    existing = merge(existing, top_cache[key], hits, t)
                content[r] = existing
            ranked, pools, prec = {}, {}, {}
            for q in qids:
                pool = [d for r in wanted_rows[q] for d in content[r]]
                ranked[q], pools[q] = rank_pool(pool, qv[qrow[q]], vec, ids)
            results[f'bin_{name}_t{t}'] = dict(ranked=ranked, pool=pools, rows_per_query={q: len(v) for q, v in wanted_rows.items()})
            log(phase='bin', variant=f'{name}_t{t}', mean_pool=float(np.mean(list(pools.values()))))
            del top_cache
            top_cache = {}

    # Tree
    for tag, assign_path in (tree_orders if part in ('all', 'tree') else ()):
        assign = np.fromfile(assign_path, dtype=np.uint32)
        assert len(assign) == n
        order = []
        by_cluster = np.argsort(assign, kind='stable')
        bounds = np.searchsorted(assign[by_cluster], np.arange(int(assign.max()) + 2))
        for c in range(len(bounds) - 1):
            members = by_cluster[bounds[c]:bounds[c + 1]]
            if len(members):
                order.extend(pca_order(members, order_vec))
        order = np.asarray(order, dtype=np.int64)
        assert len(order) == n and len(np.unique(order)) == n
        pos = np.empty(n, np.int64)
        pos[order] = np.arange(n)
        log(phase='tree_order', tag=tag)
        for cname, (bsz, r, qstar, width, s, ks) in TREE.items():
            leaves = math.ceil(n / bsz)
            height = math.ceil(math.log(leaves, r)) if leaves > 1 else 0
            # min dl per node, bottom-up (leaves = blocks of bsz in clustered order)
            leaf_mindl = np.full(leaves, np.inf, np.float32)
            np.minimum.at(leaf_mindl, pos // bsz, dl)
            mindl = [leaf_mindl]
            for _ in range(height):
                prev = mindl[-1]
                pad = (-len(prev)) % r
                mindl.append(np.concatenate([prev, np.full(pad, np.inf, np.float32)]).reshape(-1, r).min(1))
            mindl = mindl[::-1]                       # mindl[level], level 0 = root
            sub_mindl = np.full(math.ceil(n / s), np.inf, np.float32)
            np.minimum.at(sub_mindl, pos // s, dl)

            def ub(w_idf, mtf, mdl):
                val = np.where(mtf > 0, w_idf * tf_part(mtf, np.where(np.isfinite(mdl), mdl, avgdl), avgdl), 0.0)
                return np.clip(np.round(val * SCALE), 0, 255)

            def search(per_term):
                frontier = np.array([0], np.int64)
                for level in range(1, height + 1):
                    kids = (frontier[:, None] * r + np.arange(r)[None, :]).ravel()
                    kids = kids[kids < len(mindl[level])]
                    score = np.zeros(len(kids), np.float64)
                    for w_idf, levels, _ in per_term:
                        score += ub(w_idf, levels[level][kids], mindl[level][kids])
                    frontier = kids[np.lexsort((kids, -score))[:width]]
                per_leaf = bsz // s
                subs = (frontier[:, None] * per_leaf + np.arange(per_leaf)[None, :]).ravel()
                subs = subs[subs < len(sub_mindl)]
                score = np.zeros(len(subs), np.float64)
                for w_idf, _, sub_max in per_term:
                    score += ub(w_idf, sub_max[subs], sub_mindl[subs])
                chosen = subs[np.lexsort((subs, -score))[:ks]]
                doc_pos = (chosen[:, None] * s + np.arange(s)[None, :]).ravel()
                return order[doc_pos[doc_pos < n]]

            out_modes = {m: ({}, {}) for m in ('qstar', 'allterms')}
            for q in qids:
                terms = distinct(qterms[q])
                per_term = []
                for k, w in enumerate(terms):
                    rows, tfs, w_idf = postings(w)
                    if len(rows) == 0:
                        per_term.append(None)
                        continue
                    p = pos[rows]
                    leaf_max = np.zeros(leaves, np.float32)
                    np.maximum.at(leaf_max, p // bsz, tfs)
                    levels = [leaf_max]
                    for _ in range(height):
                        prev = levels[-1]
                        pad = (-len(prev)) % r
                        levels.append(np.concatenate([prev, np.zeros(pad, np.float32)]).reshape(-1, r).max(1))
                    sub_max = np.zeros(len(sub_mindl), np.float32)
                    np.maximum.at(sub_max, p // s, tfs)
                    per_term.append((w_idf, levels[::-1], sub_max))
                for mode, chosen_terms in (('qstar', per_term[:qstar]), ('allterms', per_term)):
                    ranked, pools = out_modes[mode]
                    ranked[q], pools[q] = rank_pool(search([x for x in chosen_terms if x is not None]),
                                                    qv[qrow[q]], vec, ids)
            for mode, (ranked, pools) in out_modes.items():
                results[f'tree_{cname}_{mode}_{tag}'] = dict(ranked=ranked, pool=pools)
                log(phase='tree', variant=f'{cname}_{mode}_{tag}', mean_pool=float(np.mean(list(pools.values()))))
    name = 'CANDIDATES' + ('' if encoder == 'denseon' else f'_{encoder}') + ('' if part == 'all' else f'_{part}') + (f'_{only}' if only else '') + '.json'
    (out / name).write_text(json.dumps(dict(dataset=ds, N=n, R_rows=R_ROWS, beta=BETA, tree=TREE, encoder=encoder,
                                            variants=results)))
    log(phase='complete', dataset=ds, seconds=round(time.time() - t0))


if __name__ == '__main__':
    main()
