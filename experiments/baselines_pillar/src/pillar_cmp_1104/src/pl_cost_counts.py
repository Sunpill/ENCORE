"""Rows of every PILLAR-Tree PIR database on our clustered orders: for each tree shape (B, r) and level, the number of
nodes and of distinct (term, node) pairs, i.e. the dictionary entries N_l of the paper's App. H before cuckoo expansion
(the leaf level is the sub-block database). Orders are rebuilt exactly as pl_run.py builds them.
usage: pl_cost_counts.py DATASET INDEXDIR WORKDIR [ENCODER]
"""
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pl_common import SEEDS, TAGS, dense  # noqa: E402
from pl_run import pca_order  # noqa: E402

SHAPES = [(64, 128), (16, 128), (16, 8)]   # (B, r): C1/C2/C4, C3, C5


def main():
    ds, index_dir, work = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
    encoder = sys.argv[4] if len(sys.argv) > 4 else 'denseon'
    t0 = time.time()
    csc = sp.load_npz(index_dir / 'tf_csr.npz').tocsc()
    n = csc.shape[0]
    df = np.diff(csc.indptr)
    term = np.repeat(np.arange(csc.shape[1], dtype=np.int64), df)
    doc = csc.indices.astype(np.int64)
    del csc
    if encoder == 'minilm':
        vec = np.load(work / 'minilm' / 'docs192.npy')
        orders = [(f's{s}', work / 'minilm' / f'assign_s{s}.u32') for s in (1, 2, 3)]
    else:
        _, vec_mm, _, _, _ = dense(ds)
        vec = np.ascontiguousarray(vec_mm)
        del vec_mm
        orders = [(tag, SEEDS / 'work/builds' / ds / tag / 'prepared' / 'assignment_strict_cap1.5.u32') for tag in TAGS]
    shapes = {}
    for tag, path in orders:
        assign = np.fromfile(path, dtype=np.uint32)
        assert len(assign) == n
        order = []
        by_cluster = np.argsort(assign, kind='stable')
        bounds = np.searchsorted(assign[by_cluster], np.arange(int(assign.max()) + 2))
        for c in range(len(bounds) - 1):
            members = by_cluster[bounds[c]:bounds[c + 1]]
            if len(members):
                order.extend(pca_order(members, vec))
        order = np.asarray(order, dtype=np.int64)
        assert len(order) == n and len(np.unique(order)) == n
        pos = np.empty(n, np.int64)
        pos[order] = np.arange(n)
        key = term * n + pos[doc]
        key.sort()
        t_sorted, p_sorted = key // n, key % n
        del key
        first = np.ones(len(t_sorted), bool)
        first[1:] = t_sorted[1:] != t_sorted[:-1]
        for bsz, r in SHAPES:
            leaves = math.ceil(n / bsz)
            height = math.ceil(math.log(leaves, r)) if leaves > 1 else 0
            levels = []
            for lvl in range(height + 1):
                span = bsz * r ** (height - lvl)
                node = p_sorted // span
                change = first.copy()
                change[1:] |= node[1:] != node[:-1]
                levels.append(dict(nodes=math.ceil(n / span), pairs=int(change.sum())))
            shapes[f'{tag}_B{bsz}_r{r}'] = dict(tag=tag, B=bsz, r=r, H=height, levels=levels)
        print(json.dumps(dict(dataset=ds, encoder=encoder, tag=tag, s=round(time.time() - t0),
                              leaf_pairs={k: v['levels'][-1]['pairs'] for k, v in shapes.items() if v['tag'] == tag})), flush=True)
        del t_sorted, p_sorted, first
    suffix = '' if encoder == 'denseon' else f'_{encoder}'
    (work / f'COST_COUNTS{suffix}.json').write_text(json.dumps(dict(dataset=ds, encoder=encoder, N=n, terms=int((df > 0).sum()),
                                                                    nnz=len(term), shapes=shapes, seconds=time.time() - t0), indent=1))


if __name__ == '__main__':
    main()
