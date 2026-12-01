"""One COURIER first stage over MIRACL-en with L centroids, as lbuild.py (MS MARCO L-sweep) builds it, in the rotated space
of prepare.py, where cosine and distance equal those of the original space. Per system seed s: GPU k-means with FAISS
semantics on 400,000 L / 4,096 rows of RandomState(s-1) (float16 copies, renormalized), seed s, 20 iterations; strict cap
ceil(1.5 N / L) in RandomState(s-1).permutation order over each row's 64 nearest centroids by cosine; probes by cosine;
SAQ1 and SAQ2 codes with COURIER_SAQ_SEED = 20260915 + s - 1; search over probe chunks of 128 merged by estimate (ties:
row) into the top 256 at each p of GRID, p = 64 as one call; and the exact FP32 top 256 within the first p probes, for the
dev queries and for the 400 train queries that choose p (train_queries.py).
usage: build.py ROOT L S        (CUDA_VISIBLE_DEVICES = one GPU, BUILD_CPUS = four cores)"""
import csv, hashlib, json, os, shutil, subprocess, sys, time
from pathlib import Path

import numpy as np
import torch

SAQ = Path("/encore/runs/quality_seeds_0930/bin/saq_aligned_seed")
LIB = "/encore/runs/campaign_0915/codec_deps/usr/lib/x86_64-linux-gnu"
GRID = (64, 128, 256)
STRIDE = 128
EPS = 1 / 1024
FLOOR = 30 << 30
CPUS = os.environ.get("BUILD_CPUS", "40-43")


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def save(path, value):
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(value, indent=1, ensure_ascii=False))
    tmp.replace(path)


def log(**kv):
    print(json.dumps(dict(t=round(time.time()), **kv)), flush=True)


def kmeans(sample, k, seed, niter=20):
    n = len(sample)
    init = torch.randperm(n, generator=torch.Generator().manual_seed(seed))[:k]
    c = sample[init.cuda()].clone()
    sign = torch.ones(sample.shape[1], device="cuda")
    sign[1::2] = -1
    rng = np.random.RandomState(seed)
    rows = max(1, (1 << 32) // (4 * k))
    assign = torch.empty(n, dtype=torch.int64, device="cuda")
    obj, splits = [], 0
    for _ in range(niter):
        cn = (c * c).sum(1)
        total = 0.
        for lo in range(0, n, rows):
            xb = sample[lo:lo + rows]
            v, a = torch.addmm(cn[None, :], xb, c.T, alpha=-2).min(1)
            assign[lo:lo + rows] = a
            total += float((v + (xb * xb).sum(1)).double().sum())
        obj.append(total)
        counts = torch.bincount(assign, minlength=k)
        sums = torch.zeros(c.shape, dtype=torch.float64, device="cuda")
        for lo in range(0, n, 1 << 18):
            sums.index_add_(0, assign[lo:lo + (1 << 18)], sample[lo:lo + (1 << 18)].double())
        full = counts > 0
        c[full] = (sums[full] / counts[full, None].double()).float()
        h = counts.cpu().numpy().astype(np.float64)
        for ci in np.flatnonzero(h == 0):
            w = np.maximum(h - 1, 0)
            cj = rng.choice(k, p=w / w.sum())
            base = c[cj].clone()
            c[ci] = base * (1 + EPS * sign)
            c[cj] = base * (1 - EPS * sign)
            h[ci] = h[cj] / 2
            h[cj] -= h[ci]
            splits += 1
    return c.cpu().numpy(), obj, splits


def strict_cap(x, c_unit, near, cap, perm_seed):
    occupancy = np.zeros(len(c_unit), dtype=np.int64)
    strict = np.empty(len(near), dtype=np.int32)
    fallbacks = 0
    for row in np.random.RandomState(perm_seed).permutation(len(near)):
        cells = near[row]
        eligible = cells[occupancy[cells] < cap]
        if len(eligible):
            cluster = eligible[0]
        else:
            available = np.flatnonzero(occupancy < cap)
            cluster = available[int(np.argmax(c_unit[available] @ x[row]))]
            fallbacks += 1
        strict[row] = cluster
        occupancy[cluster] += 1
    assert occupancy.max() <= cap
    return strict, fallbacks


def run(cmd, env):
    t0 = time.time()
    p = subprocess.run([str(c) for c in cmd], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if p.returncode:
        raise RuntimeError(f"{cmd[3:5]} exit {p.returncode}: {p.stdout[-2000:]}")
    return time.time() - t0, p.stdout


def read_hits(prefix, nq):
    hits = [[] for _ in range(nq)]
    with Path(str(prefix) + ".candidates.tsv").open() as f:
        for row in csv.DictReader(f, delimiter="\t"):
            hits[int(row["query_row"])].append((-float(row["cosine_estimate"]), int(row["document_row"])))
    meta = json.loads(Path(str(prefix) + ".search.json").read_text())
    assert meta["bad_ids"] == 0 and meta["nonfinite_scores"] == 0
    return hits


def main():
    root, L, s = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
    pre, b = root / "prepared", root / "builds" / f"L{L}" / f"s{s}"
    (b / "prepared").mkdir(parents=True, exist_ok=True)
    if (b / "BUILD.json").exists():
        log(phase="already_done"); return
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    started = time.time()
    meta = json.loads((pre / "PREPARED.json").read_text())
    n, nq = meta["N"], meta["NQ"]
    ids = json.loads((pre / "doc_ids.json").read_text())
    qids = json.loads((pre / "query_ids.json").read_text())
    x = np.memmap(pre / "vectors_pca.f32", dtype=np.float32, mode="r", shape=(n, 768))
    q = np.fromfile(pre / "queries_pca.f32", dtype=np.float32).reshape(nq, 768)
    cap = int(np.ceil(1.5 * n / L))

    if (b / "KMEANS.json").exists():
        c = np.load(b / "centroids.npy")
        kinfo = json.loads((b / "KMEANS.json").read_text())
    else:
        m = min(n, 400000 * L // 4096)
        idx = np.sort(np.random.RandomState(s - 1).choice(n, m, False))
        sample = x[idx].astype(np.float16).astype(np.float32)
        sample /= np.linalg.norm(sample, axis=1, keepdims=True)
        t0 = time.time()
        c, obj, splits = kmeans(torch.from_numpy(sample).cuda(), L, seed=s)
        del sample
        assert np.isfinite(c).all() and (np.linalg.norm(c, axis=1) > 0).all()
        np.save(b / "centroids.npy", c)
        kinfo = dict(L=L, system_seed=s, sample_seed=s - 1, kmeans_seed=s, training_points=m, niter=20, obj=obj,
                     empty_splits=splits, train_s=time.time() - t0,
                     sample_index_sha256=hashlib.sha256(idx.astype(np.int64).tobytes()).hexdigest())
        save(b / "KMEANS.json", kinfo)
    log(phase="kmeans", L=L, s=s, train_s=round(kinfo["train_s"], 1), splits=kinfo["empty_splits"])

    c_unit = c / np.linalg.norm(c, axis=1, keepdims=True)
    cg = torch.from_numpy(c_unit).cuda()
    near = np.empty((n, 64), dtype=np.int32)
    for lo in range(0, n, 8192):
        near[lo:lo + 8192] = torch.topk(torch.from_numpy(np.asarray(x[lo:lo + 8192])).cuda() @ cg.T, 64, dim=1).indices.cpu().numpy()
    probes = torch.topk(torch.from_numpy(q).cuda() @ cg.T, max(GRID), dim=1).indices.cpu().numpy().astype(np.uint32)
    log(phase="nearest", s=round(time.time() - started))
    t0 = time.time()
    strict, fallbacks = strict_cap(x, c_unit, near, cap, perm_seed=s - 1)
    cap_s = time.time() - t0
    occ = np.bincount(strict, minlength=L)
    stats = dict(N=n, L=L, cap=cap, max=int(occ.max()), min=int(occ.min()), empty_cells=int((occ == 0).sum()),
                 cells_at_cap=int((occ == cap).sum()), spill_fraction=float(np.mean(strict != near[:, 0])),
                 fallback_count=fallbacks, cap_s=cap_s)
    del near
    log(phase="assigned", **stats)

    out = b / "prepared"
    for name in ("vectors_pca.f32", "variance.f32", "queries_pca.f32"):
        if not (out / name).exists():
            (out / name).symlink_to(pre / name)
    c.astype(np.float32).tofile(out / "centroids_pca.f32")
    strict.astype(np.uint32).tofile(out / "assignment_strict_cap1.5.u32")
    probes.tofile(out / "probes_all.u32")

    cells = torch.from_numpy(strict.astype(np.int64))

    def exact_lists(qm, names, pr):
        m = len(names)
        rank = torch.full((m, L), L, dtype=torch.int32, device="cuda")
        rank.scatter_(1, torch.from_numpy(pr.astype(np.int64)).cuda(), torch.arange(max(GRID), dtype=torch.int32, device="cuda").expand(m, -1).contiguous())
        qg = torch.from_numpy(qm).cuda()
        best = {p: (torch.full((m, 256), -torch.inf, device="cuda"), torch.zeros((m, 256), dtype=torch.int64, device="cuda")) for p in GRID}
        for lo in range(0, n, 1 << 19):
            xb = torch.from_numpy(np.asarray(x[lo:lo + (1 << 19)])).cuda()
            scores = qg @ xb.T
            doc_rank = rank[:, cells[lo:lo + len(xb)].cuda()]
            for p in GRID:
                v, r = torch.topk(scores.masked_fill(doc_rank >= p, -torch.inf), 256, dim=1)
                bs, br = best[p]
                v, i = torch.topk(torch.cat([bs, v], 1), 256, dim=1)
                best[p] = (v, torch.gather(torch.cat([br, r + lo], 1), 1, i))
        lists = {}
        for p in GRID:
            v, r = best[p]
            assert torch.isfinite(v).all()
            lists[str(p)] = {qid: [ids[j] for _, j in sorted(zip(v[qi].cpu().tolist(), r[qi].cpu().tolist()), key=lambda t: (-t[0], t[1]))]
                             for qi, qid in enumerate(names)}
        return lists

    save(b / "exact_fp32.json", exact_lists(q, qids, probes))
    tq = np.fromfile(pre / "train" / "queries_pca.f32", dtype=np.float32).reshape(-1, 768)
    tids = json.loads((pre / "train" / "query_ids.json").read_text())
    tprobes = torch.topk(torch.from_numpy(tq).cuda() @ cg.T, max(GRID), dim=1).indices.cpu().numpy()
    save(b / "exact_fp32_train.json", exact_lists(tq, tids, tprobes))
    del cg
    torch.cuda.empty_cache()
    log(phase="exact_fp32", s=round(time.time() - started))

    pool = {str(p): float(np.mean([occ[probes[qi, :p]].sum() for qi in range(nq)])) for p in GRID}
    seed = 20260915 + s - 1
    env = dict(os.environ, LD_LIBRARY_PATH=LIB, COURIER_SAQ_SEED=str(seed), OMP_NUM_THREADS="4")
    routed, codecs, timing = {}, {}, {}
    for bits in (1, 2):
        codec = b / f"codec_b{bits}"
        shutil.rmtree(codec, ignore_errors=True)
        codec.mkdir()
        assert shutil.disk_usage(codec).free > FLOOR, "free space below 30 GiB"
        prefix = codec / f"strict_cap1.5__saq_b{bits}"
        enc_s, stdout = run(["taskset", "-c", CPUS, SAQ, "encode", out, n, 768, L, "strict_cap1.5", bits, prefix], env)
        assert f"saq_srand_seed {seed}" in stdout
        info = json.loads(Path(str(prefix) + ".codec.json").read_text())
        assert info["serialized_all_bytes_equal"] and info["packed_roundtrip_mismatches"] == 0
        assert info["reloaded_estimator_max_error"] <= 1e-5 and info["N"] == n
        info.update(packed_sha256=sha(str(prefix) + ".packed.bin"), packed_file_bytes=Path(str(prefix) + ".packed.bin").stat().st_size)
        codecs[bits] = info
        chunks, search_s = [], []
        for k in range(max(GRID) // STRIDE):
            d = codec / f"chunk{k}"
            d.mkdir()
            for name in ("centroids_pca.f32", "queries_pca.f32", "assignment_strict_cap1.5.u32"):
                (d / name).symlink_to(out / name)
            np.ascontiguousarray(probes[:, k * STRIDE:(k + 1) * STRIDE]).tofile(d / "probes.u32")
            t, _ = run(["taskset", "-c", CPUS, SAQ, "search", d, n, 768, L, nq, "strict_cap1.5", prefix, STRIDE, d / "out"], env)
            search_s.append(t)
            chunks.append(read_hits(d / "out", nq))
        t, _ = run(["taskset", "-c", CPUS, SAQ, "search", codec / "chunk0", n, 768, L, nq, "strict_cap1.5", prefix, 64, codec / "chunk0" / "out64"], env)
        search_s.append(t)
        for p in GRID:
            lists = read_hits(codec / "chunk0" / "out64", nq) if p == 64 else \
                [sum((chunks[k][qi] for k in range(p // STRIDE)), []) for qi in range(nq)]
            routed[f"saq_b{bits}_p{p}"] = {qids[qi]: [ids[r] for _, r in sorted(lists[qi])[:256]] for qi in range(nq)}
            assert all(len(v) == len(set(v)) for v in routed[f"saq_b{bits}_p{p}"].values())
        timing[bits] = dict(encode_s=enc_s, search_s=search_s)
        shutil.rmtree(codec)
        log(phase="codec", bits=bits, encode_s=round(enc_s, 1), search_s=round(sum(search_s), 1))
    save(b / "candidates.json", routed)
    save(b / "BUILD.json", dict(L=L, system_seed=s, perm_seed=s - 1, saq_srand_seed=seed, capacity=cap, assignment=stats,
                                kmeans=kinfo, codecs=codecs, timing=timing, mean_pool=pool, grid=list(GRID),
                                encoder_sha256=sha(SAQ), script_sha256=sha(__file__), seconds=time.time() - started))
    log(phase="built", L=L, s=s, seconds=round(time.time() - started))


if __name__ == "__main__":
    main()
