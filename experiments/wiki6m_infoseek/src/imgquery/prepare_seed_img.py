"""Index-side preparation of prepare_seed.py for the three Wiki6M builds and the dev/test query sets.
Same operations: cosine top-64 on the normalized centroids (blocks of 8192), strict cap-and-spill with
c = ceil(1.5 N / 4096) in the order RandomState(perm_seed).permutation(N), rotated centroids, 512 probes per query,
exact FP32 masked top-256 at every p of the grid, pool metrics, exhaustive top-10 (and top-32 for the reranked control).
Only the strict_cap1.5 policy is swept. Exact scores are taken in PCA space with vectors_pca resident on the GPU."""
import json, os, time
import numpy as np, torch
from common import BUILDS, CORPUS, GRID, QSETS, SEEDS, load_x, save

CORPUS_LINKS = ["vectors_pca.f32", "variance.f32", "pca.npz", "doc_ids.json", "global_row_ids.npy"]
QSET_LINKS = ["queries.npy", "queries_pca.f32", "query_ids.json", "query_texts.json", "qrels.json"]
BUILD_LINKS = ["assignment_raw.u32", "assignment_strict_cap1.5.u32", "centroids.npy", "centroids_pca.f32"]
POLICY = "strict_cap1.5"


def link(dst, src):
    if not dst.exists():
        dst.symlink_to(src)


def main():
    torch.backends.cuda.matmul.allow_tf32 = False
    t0 = time.time()
    log = lambda **k: print(json.dumps(dict(elapsed=round(time.time() - t0, 1), **k)), flush=True)
    x = load_x()
    n = len(x)
    ids = json.loads((CORPUS / "doc_ids.json").read_text())
    assert len(ids) == n
    basis = torch.from_numpy(np.load(CORPUS / "pca.npz")["basis"]).cuda()
    capacity = int(np.ceil(1.5 * n / 4096))
    assign = {}
    for s in SEEDS:
        out = BUILDS / f"s{s}"
        c = np.load(out / "centroids.npy").astype(np.float32)
        c_unit = c / np.linalg.norm(c, axis=1)[:, None]
        cg = torch.from_numpy(c_unit).cuda()
        near = np.empty((n, 64), dtype=np.int32)
        for start in range(0, n, 8192):
            block = torch.from_numpy(x[start:start + 8192]).cuda()
            near[start:start + len(block)] = torch.topk(block @ cg.T, 64, dim=1).indices.cpu().numpy()
        log(phase="near", seed=s)
        raw = near[:, 0].copy()
        occupancy = np.zeros(4096, dtype=np.int64)
        strict = np.empty(n, dtype=np.int32)
        fallbacks = 0
        for row in np.random.RandomState(s - 1).permutation(n):
            eligible = near[row][occupancy[near[row]] < capacity]
            if len(eligible):
                cluster = eligible[0]
            else:
                available = np.flatnonzero(occupancy < capacity)
                cluster = available[int(np.argmax(c_unit[available] @ x[row]))]
                fallbacks += 1
            strict[row] = cluster
            occupancy[cluster] += 1
        assert occupancy.max() <= capacity
        del near
        stats = {}
        for policy, a in (("raw", raw), (POLICY, strict)):
            a.astype(np.uint32).tofile(out / f"assignment_{policy}.u32")
            occ = np.bincount(a, minlength=4096)
            stats[policy] = dict(N=n, L=4096, max=int(occ.max()), min=int(occ.min()), mean=float(occ.mean()),
                                 cap=capacity if policy != "raw" else None, spill_fraction=float(np.mean(a != raw)),
                                 fallback_count=fallbacks if policy != "raw" else 0, max_over_mean=float(occ.max() / occ.mean()))
        (torch.from_numpy(c).cuda() @ basis).cpu().numpy().tofile(out / "centroids_pca.f32")
        check = torch.from_numpy(x[np.random.RandomState(20260915 + s - 1).choice(n, 32, False)]).cuda()
        q0 = torch.from_numpy(np.load(QSETS / "dev/queries.npy")[0]).cuda()
        d2 = ((check - q0) ** 2).sum(1)
        stats["rotation_check"] = dict(cosine_error=float(((1 - 0.5 * d2) - check @ q0).abs().max()),
                                       distance_error=float((d2 - (((check - q0) @ basis) ** 2).sum(1)).abs().max()))
        assert max(stats["rotation_check"].values()) < 1e-5
        save(out / "assignment_stats.json", stats)
        assign[s] = (strict, c_unit)
        log(phase="assignment", seed=s, spill=stats[POLICY]["spill_fraction"], fallbacks=fallbacks)
    del x

    xp = torch.from_numpy(np.fromfile(CORPUS / "vectors_pca.f32", dtype=np.float32).reshape(n, 768)).cuda()
    for qset in ("dev", "test"):
        qdir = QSETS / qset
        qids = json.loads((qdir / "query_ids.json").read_text())
        rels = json.loads((qdir / "qrels.json").read_text())
        assert len(qids) == 400
        q = torch.from_numpy(np.load(qdir / "queries.npy")).cuda()
        qp = torch.from_numpy(np.fromfile(qdir / "queries_pca.f32", dtype=np.float32).reshape(400, 768)).cuda()
        row_for = {d: i for i, d in enumerate(ids)}
        exact10, exact32 = {}, {}
        builds = {}
        for s in SEEDS:
            strict, c_unit = assign[s]
            pdir = BUILDS / f"s{s}" / f"prepared_{qset}"
            pdir.mkdir(parents=True, exist_ok=True)
            for f in CORPUS_LINKS: link(pdir / f, CORPUS / f)
            for f in QSET_LINKS: link(pdir / f, qdir / f)
            for f in BUILD_LINKS: link(pdir / f, BUILDS / f"s{s}" / f)
            probes = torch.topk(q @ torch.from_numpy(c_unit).cuda().T, 512, dim=1).indices.cpu().numpy().astype(np.uint32)
            probes.tofile(pdir / "probes.u32")
            np.save(pdir / "qcells.npy", probes)
            ranks_of = np.full((400, 4096), 4096, dtype=np.int64)
            for qi in range(400):
                ranks_of[qi, probes[qi]] = np.arange(512)
            builds[s] = dict(pdir=pdir, probes=probes, ranks=ranks_of, assign=torch.from_numpy(strict.astype(np.int64)).cuda(),
                             occ=np.bincount(strict, minlength=4096), strict=strict,
                             configs={p: dict(name=f"{POLICY}__exact_fp32__p{p}", policy=POLICY, selector="exact_fp32", p=p, routed={}) for p in GRID},
                             pools={})
        for qi, qid in enumerate(qids):
            scores = qp[qi] @ xp.T
            top = torch.topk(scores, 32)
            pairs = sorted(zip(top.values.cpu().tolist(), top.indices.cpu().tolist()), key=lambda v: (-v[0], v[1]))
            exact32[qid] = [ids[r] for _, r in pairs]
            exact10[qid] = exact32[qid][:10]
            positive = [d for d, g in rels[qid].items() if g > 0]
            for s, b in builds.items():
                doc_rank = torch.from_numpy(b["ranks"][qi]).cuda()[b["assign"]]
                rel_cells = b["strict"][[row_for[d] for d in positive if d in row_for]]
                b["pools"][qid] = {}
                for p in GRID:
                    pool = int(b["occ"][b["probes"][qi, :p]].sum())
                    values, rows = torch.topk(scores.masked_fill(doc_rank >= p, -torch.inf), min(256, pool))
                    ranked = sorted(zip(values.cpu().tolist(), rows.cpu().tolist()), key=lambda v: (-v[0], v[1]))
                    b["configs"][p]["routed"][qid] = [ids[r] for _, r in ranked]
                    b["pools"][qid][str(p)] = dict(size=pool, qrels_recall=float(np.isin(rel_cells, b["probes"][qi, :p]).sum() / len(positive)))
            if qi % 100 == 0:
                log(phase="sweep", qset=qset, done=qi + 1)
        for s, b in builds.items():
            pdir = b["pdir"]
            save(pdir / "exact_top10.json", exact10)
            save(pdir / "exact_top32.json", exact32)
            save(pdir / "pool_metrics.json", {POLICY: b["pools"]})
            save(pdir / "exact_candidates.json", dict(qids=qids, configs=[b["configs"][p] for p in GRID]))
            save(pdir / "prepared.done.json", dict(qset=qset, seed=s, N=n, NQ=400, D=768, L=4096, capacity=capacity,
                                                   perm_seed=s - 1, probe_stride=512, grid=GRID, finished=time.time(), pid=os.getpid()))
        log(phase="qset_done", qset=qset)


if __name__ == "__main__":
    main()
