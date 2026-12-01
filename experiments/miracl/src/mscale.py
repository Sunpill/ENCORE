"""MIRACL-en corpus-size scaling of the first stage, as sscale.py did on MS MARCO (nscale_msmarco_1104): at a
fixed cluster size, does the probe count that a given quality needs stay fixed as the corpus grows?
Corpora of MS MARCO's four sizes (N/8 ... N of its 8,841,823), twice its N, and all 32,893,221 MIRACL passages. A
subsample keeps every passage judged relevant for the 799 dev queries and draws the rest by RandomState(100+s).choice, as
sscale.py did (so the subsamples of one run s are nested). Two cluster sizes, MS MARCO's N/L = 539.66 and 2,158.65
(L = 16,384 and 4,096 at its N): L = 2,048 ... 32,768 and 60,952 at the full corpus, and 512 ... 8,192 and 15,238. Each
build is build.py's procedure with its seeds (k-means on the rotated vectors, strict cap, SAQ2 encode, chunked search);
probes p = the powers of two nearest L/256 ... L/8 (exactly those where L is a power of two). Reference per subsample:
exhaustive FP32 top 32 + the same cross-encoder. Scorers: Ettin 17M and 150M. MIRACL judges only pooled passages, so
Judged@10 is reported too. The SAQ encode reserves its RAM ahead of the ordinary queue (lib.sh mem_prio).
usage: mscale.py ROOT SEED    (CUDA_VISIBLE_DEVICES = one GPU, BUILD_CPUS = four cores, SUBDIR = subsample vectors' disk)
       mscale.py ROOT score   (one GPU)"""
import fcntl, json, math, os, shutil, subprocess, sys, time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "/encore/archive/miracl/src")
from build import CPUS, FLOOR, LIB, SAQ, STRIDE, kmeans, log, read_hits, run, save, strict_cap  # noqa: E402

PUB = Path("/encore/archive/miracl/prepared")
DOCS = Path("/encore/archive/miracl/data/docs_ordered.jsonl")
BASE = Path("/encore/archive/miracl/base")
RUNS = Path("/encore/runs")
SRC = RUNS / "eval_0916/quality_source_1789487068"
HUB = Path("/encore/base/hf_cache/hub")
R = 32
MSM = 8841823
SIZES = {"n01": MSM // 8, "n02": MSM // 4, "n04": MSM // 2, "n08": MSM, "n16": 2 * MSM, "n32": 32893221}
FAMILIES = {"c540": 16384, "c2159": 4096}   # L at MS MARCO's N
SHARES = [256, 128, 64, 32, 16, 8]


def text_prefix(text):
    return text.encode("utf-8")[:2048].decode("utf-8", errors="ignore")


def metrics(rels, ranked, candidates):
    relevant = {d: g for d, g in rels.items() if g > 0}
    weight = [1 / math.log2(i + 2) for i in range(10)]
    ideal = sum(a * b for a, b in zip(sorted(relevant.values(), reverse=True), weight))
    grades = [relevant.get(d, 0) for d in ranked[:10]]
    return dict(ndcg_at10=sum(a * b for a, b in zip(grades, weight)) / ideal,
                mrr_at10=next((1 / (i + 1) for i, g in enumerate(grades) if g > 0), 0.),
                qrels_candidate_recall=len(set(candidates) & set(relevant)) / len(relevant),
                judged_at10=sum(1 for d in ranked[:10] if d in rels) / 10)


def reserve(name, gb):
    subprocess.run(["bash", "-c", f"source {BASE}/src/lib.sh; mem_prio {name} {gb}"], check=True)


def release(name):
    (BASE / "mem" / f"{name}.gb").unlink(missing_ok=True)
    (BASE / "mem" / f"{name}.wait").unlink(missing_ok=True)


def write_subsample(path, vp, rows):
    # One writer at a time claims the space (fallocate) once enough is free, so two runs cannot both pass the check.
    with open(BASE / "locks/mscale_disk.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        while shutil.disk_usage(path.parent).free < FLOOR + len(rows) * 3072:
            time.sleep(60)
        with open(path, "wb") as f:
            os.posix_fallocate(f.fileno(), 0, len(rows) * 3072)
    out = np.memmap(path, dtype=np.float32, mode="r+", shape=(len(rows), 768))
    for lo in range(0, len(rows), 1 << 18):
        out[lo:lo + (1 << 18)] = vp[rows[lo:lo + (1 << 18)]]
    out.flush()


def exhaustive(x_sub, qp):
    q = torch.from_numpy(qp).cuda()
    top_s = torch.full((len(qp), R), -math.inf, device="cuda")
    top_i = torch.zeros((len(qp), R), dtype=torch.int64, device="cuda")
    for lo in range(0, len(x_sub), 1 << 18):
        block = torch.from_numpy(np.ascontiguousarray(x_sub[lo:lo + (1 << 18)])).cuda()
        s_all = torch.cat([top_s, q @ block.T], 1)
        i_all = torch.cat([top_i, torch.arange(lo, lo + len(block), device="cuda").expand(len(qp), -1)], 1)
        top_s, idx = s_all.topk(R, dim=1)
        top_i = i_all.gather(1, idx)
    return [[i for _, i in sorted(zip((-top_s[k]).tolist(), top_i[k].tolist()))] for k in range(len(qp))]


def build(out, x_sub, vec_path, L, s, sub_ids, qids, qp, rels, row_of, hold):
    if (out / "BUILD.json").exists():
        return
    n_sub = len(x_sub)
    # k-means sample with its float16 round trip (7.5 KB a sampled row, 0.18 sampled rows a passage at N/L = 540),
    # the 64 nearest centroids and the cap pass: about 1.4 KB a passage, shrunk once the cap pass is done
    reserve(hold, math.ceil(n_sub * 1.4e-6) + 2)
    prepared = out / "prepared"
    shutil.rmtree(out, ignore_errors=True)
    prepared.mkdir(parents=True)
    m = min(n_sub, 400000 * L // 4096)
    idx = np.sort(np.random.RandomState(s - 1).choice(n_sub, m, False))
    sample = x_sub[idx].astype(np.float16).astype(np.float32)
    sample /= np.linalg.norm(sample, axis=1, keepdims=True)
    grid = [2 ** round(math.log2(L / sh)) for sh in SHARES]
    pmax = grid[-1]
    t0 = time.time()
    c, obj, splits = kmeans(torch.from_numpy(sample).cuda(), L, seed=s)
    train_s = time.time() - t0
    del sample
    cunit = c / np.linalg.norm(c, axis=1, keepdims=True)
    cu = torch.from_numpy(cunit).cuda()
    near = np.empty((n_sub, 64), dtype=np.int32)
    for lo in range(0, n_sub, 8192):
        near[lo:lo + 8192] = torch.topk(torch.from_numpy(np.asarray(x_sub[lo:lo + 8192])).cuda() @ cu.T, 64, dim=1).indices.cpu().numpy()
    c.astype(np.float32).tofile(prepared / "centroids_pca.f32")
    probes = torch.topk(torch.from_numpy(qp).cuda() @ cu.T, max(pmax, STRIDE), dim=1).indices.cpu().numpy().astype(np.uint32)
    del cu
    torch.cuda.empty_cache()
    cap = int(np.ceil(1.5 * n_sub / L))
    strict, fallbacks = strict_cap(x_sub, cunit, near, cap, perm_seed=s - 1)
    strict.astype(np.uint32).tofile(prepared / "assignment_strict_cap1.5.u32")
    occ = np.bincount(strict, minlength=L)
    stats = dict(N=n_sub, L=L, cap=cap, max=int(occ.max()), mean=float(occ.mean()), empty_cells=int((occ == 0).sum()),
                 spill_fraction=float(np.mean(strict != near[:, 0])), fallback_count=fallbacks)
    del near
    reserve(hold, math.ceil(n_sub * 0.15e-6) + 2)
    for name in ("queries_pca.f32", "variance.f32"):
        (prepared / name).symlink_to(PUB / name)
    (prepared / "vectors_pca.f32").symlink_to(vec_path)

    env = dict(os.environ, LD_LIBRARY_PATH=LIB, COURIER_SAQ_SEED=str(20260915 + s - 1), OMP_NUM_THREADS="4")
    codec = out / "codec"
    codec.mkdir()
    assert shutil.disk_usage(codec).free > FLOOR, "free space below 30 GiB"
    prefix = codec / "strict_cap1.5__saq_b2"
    hold = f"mscale_s{s}_encode"
    reserve(hold, math.ceil(n_sub * 3.4e-6) + 4)   # the encoder holds the vectors: 107 GB at the full corpus
    try:
        enc_s, text = run(["taskset", "-c", CPUS, SAQ, "encode", prepared, n_sub, 768, L, "strict_cap1.5", 2, prefix], env)
    finally:
        release(hold)
    assert f"saq_srand_seed {20260915 + s - 1}" in text
    info = json.loads(Path(str(prefix) + ".codec.json").read_text())
    assert info["serialized_all_bytes_equal"] and info["packed_roundtrip_mismatches"] == 0
    assert info["reloaded_estimator_max_error"] <= 1e-5 and info["N"] == n_sub
    nq = len(qids)
    chunks = []
    t0 = time.time()
    for k in range(-(-pmax // STRIDE)):
        d = codec / f"chunk{k}"
        d.mkdir()
        for name in ("centroids_pca.f32", "queries_pca.f32", "assignment_strict_cap1.5.u32"):
            (d / name).symlink_to(prepared / name)
        np.ascontiguousarray(probes[:, k * STRIDE:(k + 1) * STRIDE]).tofile(d / "probes.u32")
        if pmax >= STRIDE:
            run(["taskset", "-c", CPUS, SAQ, "search", d, n_sub, 768, L, nq, "strict_cap1.5", prefix, STRIDE, d / "out"], env)
            chunks.append(read_hits(d / "out", nq))
    routed, pool = {}, {}
    for p in grid:
        if p < STRIDE:
            target = codec / "chunk0" / f"out{p}"
            run(["taskset", "-c", CPUS, SAQ, "search", codec / "chunk0", n_sub, 768, L, nq, "strict_cap1.5", prefix, p, target], env)
            lists = read_hits(target, nq)
        else:
            lists = [sum((chunks[k][qi] for k in range(p // STRIDE)), []) for qi in range(nq)]
        routed[str(p)] = {qids[qi]: [sub_ids[r] for _, r in sorted(lists[qi])[:R]] for qi in range(nq)}
        pool[str(p)] = float(np.mean([np.isin(strict[[row_of[d] for d in rels[qid]]], probes[qi, :p]).mean()
                                      for qi, qid in enumerate(qids)]))
    search_s = time.time() - t0
    shutil.rmtree(codec)
    save(out / "candidates.json", dict(routed=routed))
    save(out / "BUILD.json", dict(L=L, s=s, N=n_sub, grid=grid, assignment=stats, kmeans=dict(obj=obj[-1], splits=splits,
                                  train_s=train_s, training_points=m), codec=info, encode_s=enc_s, search_s=search_s,
                                  pool=pool, finished=time.time()))
    log(phase="built", N=n_sub, L=L, s=s, spill=round(stats["spill_fraction"], 4), fallbacks=fallbacks,
        encode_s=round(enc_s, 1), search_s=round(search_s, 1))


def run_seed(root, s):
    n = json.loads((PUB / "PREPARED.json").read_text())["N"]
    ids = json.loads((PUB / "doc_ids.json").read_text())
    qids = json.loads((PUB / "query_ids.json").read_text())
    rels_all = json.loads((PUB / "qrels.json").read_text())
    qp = np.fromfile(PUB / "queries_pca.f32", dtype=np.float32).reshape(len(qids), 768)
    row_full = {d: i for i, d in enumerate(ids)}
    rels = {q: [d for d, g in rels_all[q].items() if g > 0 and d in row_full] for q in qids}
    rel_ids = {d for v in rels.values() for d in v}
    relevant_rows = np.array(sorted(row_full[d] for d in rel_ids), dtype=np.int64)
    others = np.setdiff1d(np.arange(n), relevant_rows)
    vp = np.memmap(PUB / "vectors_pca.f32", dtype=np.float32, mode="r", shape=(n, 768))
    sub = Path(os.environ.get("SUBDIR", root))
    sub.mkdir(parents=True, exist_ok=True)
    log(phase="loaded", N=n, relevant=len(relevant_rows), seed=s)
    hold = f"mscale_s{s}_build"   # held from size to size, so that no ordinary step slips in between
    try:
        for size, n_sub in SIZES.items():
            top = root / size / f"s{s}"
            top.mkdir(parents=True, exist_ok=True)
            if all((top / fam / "BUILD.json").exists() for fam in FAMILIES) and (top / "EXHAUSTIVE.json").exists():
                continue
            if n_sub == n:
                rows, vec_path = np.arange(n), PUB / "vectors_pca.f32"
            else:
                pick = np.random.RandomState(100 + s).choice(others, n_sub - len(relevant_rows), replace=False)
                rows = np.sort(np.concatenate([relevant_rows, pick]))
                vec_path = sub / f"{size}_s{s}_vectors_pca.f32"
                write_subsample(vec_path, vp, rows)
            x_sub = np.memmap(vec_path, dtype=np.float32, mode="r", shape=(len(rows), 768))
            sub_ids = [ids[r] for r in rows]
            row_of = {d: i for i, d in enumerate(sub_ids) if d in rel_ids}
            assert row_of.keys() == rel_ids
            if not (top / "EXHAUSTIVE.json").exists():
                ex = exhaustive(x_sub, qp)
                save(top / "EXHAUSTIVE.json", {qid: [sub_ids[r] for r in ex[qi]] for qi, qid in enumerate(qids)})
            for fam, l_msm in FAMILIES.items():
                build(top / fam, x_sub, vec_path, round(n_sub * l_msm / MSM), s, sub_ids, qids, qp, rels, row_of, hold)
            del x_sub
            if n_sub != n:
                vec_path.unlink()
            save(top / "SUBSET.json", dict(N=len(rows), seed=100 + s, relevant=len(relevant_rows)))
            log(phase="size_done", size=size, s=s, N=len(rows))
    finally:
        release(hold)


def score(root):
    qids = json.loads((PUB / "query_ids.json").read_text())
    qtext = json.loads((PUB / "query_texts.json").read_text())
    qrels = json.loads((PUB / "qrels.json").read_text())
    cands = {}
    for path in sorted(root.glob("n*/s*/c*/candidates.json")):
        size, seed, fam = path.parent.parent.parent.name, int(path.parent.parent.name[1:]), path.parent.name
        for p, lists in json.loads(path.read_text())["routed"].items():
            cands[size, seed, fam, int(p)] = lists
    for path in sorted(root.glob("n*/s*/EXHAUSTIVE.json")):
        cands[path.parent.parent.name, int(path.parent.name[1:]), "exhaustive", 0] = json.loads(path.read_text())
    assert len(cands) == len(SIZES) * 3 * (len(FAMILIES) * len(SHARES) + 1), len(cands)
    wanted = {d for v in cands.values() for docs in v.values() for d in docs}
    texts = {}
    with DOCS.open() as f:
        for line in f:
            row = json.loads(line)
            if row["id"] in wanted:
                texts[row["id"]] = text_prefix(row["t"])
    assert wanted == texts.keys()
    pairs = sorted({(q, d) for v in cands.values() for q, docs in v.items() for d in docs})
    log(phase="pairs", pairs=len(pairs))
    meta = json.loads((RUNS / "campaign_0915/quality/nq/ettin-reranker-17m-v1/model_metadata.json").read_text())
    from sentence_transformers import CrossEncoder
    value = {}
    ce = CrossEncoder(meta["snapshot"], device="cuda:0")
    ce.model.eval()
    assert ce.max_length == meta["max_length"]
    value["17m"] = dict(zip(pairs, map(float, ce.predict([(qtext[q], texts[d]) for q, d in pairs], batch_size=64,
                                                         show_progress_bar=False))))
    del ce
    log(phase="scored", model="17m")
    snap = next(iter((HUB / "models--cross-encoder--ettin-reranker-150m-v1/snapshots").iterdir()))
    ce = CrossEncoder(str(snap), device="cuda:0", max_length=json.loads((SRC / "PLAN.json").read_text())["scorer"]["max_length"])
    ce.model.eval()
    value["150m"] = dict(zip(pairs, map(float, ce.predict([(qtext[q], texts[d]) for q, d in pairs], batch_size=64,
                                                          show_progress_bar=False))))
    del ce
    assert all(np.isfinite(v) for m in value.values() for v in m.values())
    log(phase="scored", model="150m")
    rows = []
    for (size, seed, fam, p), lists in sorted(cands.items()):
        row = dict(size=size, N=SIZES[size], s=seed, family=fam, p=p,
                   L=round(SIZES[size] * FAMILIES[fam] / MSM) if fam in FAMILIES else None)
        for model in ("17m", "150m"):
            per = [metrics(qrels[q], sorted(lists[q], key=lambda d: (-value[model][q, d], d)), lists[q]) for q in qids]
            row[model] = {k: float(np.mean([m[k] for m in per])) for k in per[0]}
        rows.append(row)
    (root / "results").mkdir(exist_ok=True)
    save(root / "results/MSCALE_QUALITY.json", dict(dataset="miracl", R=R, queries=len(qids), pairs=len(pairs), rows=rows))
    log(phase="complete")


if __name__ == "__main__":
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    root = Path(sys.argv[1])
    if sys.argv[2] == "score":
        score(root)
    else:
        run_seed(root, int(sys.argv[2]))
