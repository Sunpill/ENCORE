"""MS MARCO first stage with more centroids: L = 4,096 (control), 16,384 or 65,536; everything else as in the paper.

Per system seed s = 1, 2, 3 (the seeds campaign's convention: sample seed s-1, k-means seed s, assignment order s-1,
SAQ seed 20260915+s-1):
  k-means : FAISS Kmeans semantics on the GPU (the installed faiss is CPU only): init = s-seeded random subset of the
            sample, 20 Lloyd iterations with L2 assignment, FAISS's empty-cluster split. Sample = 400,000*L/4,096 rows
            (the published 97.7 points per centroid) by RandomState(s-1), float16 copies of the normalized embeddings,
            renormalized (kmeans_seed.py 'sub' input). Sums are accumulated in float64.
  prepare : prepare_seed.py's index side with L in place of 4,096: cosine top-64 cells, strict cap c = ceil(1.5 N / L)
            in RandomState(s-1).permutation order, rotated centroids, cosine probes.
  encode  : bin/saq_aligned_seed encode PREPARED N 768 L strict_cap1.5 2 PREFIX.
  search  : bin/saq_aligned_seed search (probe stride 128) over probe chunks of 128, merged by estimate (ties: row)
            into the top 256 per query at every p of the grid; p = 64 is one P=64 call on the first chunk.
usage: lbuild.py L OUTROOT        env BUILD_CPUS (four cores, e.g. 64-67)
"""
import csv
import fcntl
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

DS = 'msmarco'
CAMPAIGN = Path('/encore/runs/eval_0916')
ENC = CAMPAIGN / 'encoder_full_run_1789486361'
PUB = CAMPAIGN / 'quality_campaign_1789487160' / f'fresh_{DS}' / 'fp32_prepared'
ENCODER = Path('/encore/runs/quality_seeds_0930/bin/saq_aligned_seed')
LIB = '/encore/runs/campaign_0915/codec_deps/usr/lib/x86_64-linux-gnu'
GPU_UUID = 'GPU-4ed2b07d-8b87-040c-7d41-069f56a7e760'
GPU_LOCK = Path('/encore/runs/index_download_1104/gpu.lock')
LINKED = ['vectors_pca.f32', 'variance.f32', 'queries_pca.f32', 'queries.npy', 'doc_ids.json', 'query_ids.json',
          'query_texts.json', 'qrels.json', 'pca.npz', 'global_row_ids.npy']
GRID = {4096: [64, 128, 256, 512], 16384: [64, 128, 256, 512, 1024], 65536: [64, 128, 256, 512, 1024, 2048, 4096]}
SEEDS = (1, 2, 3)
STRIDE = 128
FLOOR = 30 << 30
EPS = 1 / 1024
CPUS = os.environ.get('BUILD_CPUS', '64-67')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def save(path, value):
    tmp = Path(str(path) + '.tmp')
    tmp.write_text(json.dumps(value, indent=1))
    tmp.replace(path)


def log(**kv):
    print(json.dumps(dict(t=round(time.time()), **kv)), flush=True)


def run(cmd, env):
    t0 = time.time()
    p = subprocess.run([str(c) for c in cmd], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if p.returncode:
        raise RuntimeError(f'{cmd[3:5]} exit {p.returncode}: {p.stdout[-2000:]}')
    return time.time() - t0, p.stdout


class Gpu:
    def __enter__(self):
        self.f = GPU_LOCK.open('w')
        fcntl.flock(self.f, fcntl.LOCK_EX)

    def __exit__(self, *exc):
        torch.cuda.empty_cache()
        fcntl.flock(self.f, fcntl.LOCK_UN)
        self.f.close()


def kmeans(sample, k, seed, niter=20):
    n = len(sample)
    init = torch.randperm(n, generator=torch.Generator().manual_seed(seed))[:k]
    c = sample[init.cuda()].clone()
    sign = torch.ones(sample.shape[1], device='cuda')
    sign[1::2] = -1
    rng = np.random.RandomState(seed)
    rows = max(1, (1 << 32) // (4 * k))
    assign = torch.empty(n, dtype=torch.int64, device='cuda')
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
        sums = torch.zeros(c.shape, dtype=torch.float64, device='cuda')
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


def read_hits(prefix, nq):
    hits = [[] for _ in range(nq)]
    with Path(str(prefix) + '.candidates.tsv').open() as f:
        for row in csv.DictReader(f, delimiter='\t'):
            hits[int(row['query_row'])].append((-float(row['cosine_estimate']), int(row['document_row'])))
    meta = json.loads(Path(str(prefix) + '.search.json').read_text())
    assert meta['bad_ids'] == 0 and meta['nonfinite_scores'] == 0
    return hits


def encode_and_search(build, L, s, n, nq, ids, qids):
    prepared = build / 'prepared'
    env = dict(os.environ, LD_LIBRARY_PATH=LIB, COURIER_SAQ_SEED=str(20260915 + s - 1), OMP_NUM_THREADS='4')
    codec = build / 'codec'
    shutil.rmtree(codec, ignore_errors=True)
    codec.mkdir()
    assert shutil.disk_usage(codec).free > FLOOR, 'free space below 30 GiB'
    prefix = codec / 'strict_cap1.5__saq_b2'
    enc_s, out = run(['taskset', '-c', CPUS, ENCODER, 'encode', prepared, n, 768, L, 'strict_cap1.5', 2, prefix], env)
    assert f'saq_srand_seed {20260915 + s - 1}' in out
    info = json.loads(Path(str(prefix) + '.codec.json').read_text())
    assert info['serialized_all_bytes_equal'] and info['packed_roundtrip_mismatches'] == 0
    assert info['reloaded_estimator_max_error'] <= 1e-5 and info['N'] == n
    info.update(packed_sha256=sha(str(prefix) + '.packed.bin'),
                packed_file_bytes=Path(str(prefix) + '.packed.bin').stat().st_size)
    probes = np.fromfile(prepared / 'probes_all.u32', dtype=np.uint32).reshape(nq, -1)
    grid = GRID[L]
    chunks, search_s = [], []
    for k in range(max(grid) // STRIDE):
        d = codec / f'chunk{k}'
        d.mkdir()
        for name in ('centroids_pca.f32', 'queries_pca.f32', 'assignment_strict_cap1.5.u32'):
            (d / name).symlink_to(prepared / name)
        np.ascontiguousarray(probes[:, k * STRIDE:(k + 1) * STRIDE]).tofile(d / 'probes.u32')
        t, _ = run(['taskset', '-c', CPUS, ENCODER, 'search', d, n, 768, L, nq, 'strict_cap1.5', prefix, STRIDE, d / 'out'], env)
        search_s.append(t)
        chunks.append(read_hits(d / 'out', nq))
    t, _ = run(['taskset', '-c', CPUS, ENCODER, 'search', codec / 'chunk0', n, 768, L, nq, 'strict_cap1.5', prefix, 64,
                codec / 'chunk0' / 'out64'], env)
    search_s.append(t)
    routed = {}
    for p in grid:
        lists = read_hits(codec / 'chunk0' / 'out64', nq) if p == 64 else \
            [sum((chunks[k][qi] for k in range(p // STRIDE)), []) for qi in range(nq)]
        routed[str(p)] = {qids[qi]: [ids[r] for _, r in sorted(lists[qi])[:256]] for qi in range(nq)}
        assert all(len(v) == len(set(v)) for v in routed[str(p)].values())
    shutil.rmtree(codec)
    return routed, info, enc_s, search_s


def main():
    L, root = int(sys.argv[1]), Path(sys.argv[2])
    assert L in GRID
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    meta = json.loads((PUB / 'prepared.done.json').read_text())
    n = meta['N']
    ids = json.loads((PUB / 'doc_ids.json').read_text())
    qids = json.loads((PUB / 'query_ids.json').read_text())
    rels = json.loads((PUB / 'qrels.json').read_text())
    nq = len(qids)
    cap = int(np.ceil(1.5 * n / L))
    builds = {s: root / f'L{L}' / f's{s}' for s in SEEDS}
    todo = [s for s in SEEDS if not (builds[s] / 'BUILD.json').exists()]
    if not todo:
        log(phase='nothing_to_do', L=L)
        return
    started = time.time()

    enc = json.loads((ENC / DS / 'COMPLETE.json').read_text())
    assert enc['N'] == n and enc['status'] == 'PASS' and enc['output_dtype'] == 'float32'
    x = np.empty((n, 768), dtype=np.float32)
    for index, entry in enumerate(enc['chunks']):
        chunk = np.load(entry['path'], mmap_mode='r')
        lo = index * 25000
        x[lo:lo + len(chunk)] = chunk
        norms = np.linalg.norm(x[lo:lo + len(chunk)], axis=1, keepdims=True)
        assert np.isfinite(norms).all() and (norms > 0).all()
        x[lo:lo + len(chunk)] /= norms
    log(phase='loaded', L=L, s=time.time() - started)

    cents, kinfo = {}, {}
    m = min(n, 400000 * L // 4096)
    for s in todo:
        b = builds[s]
        (b / 'prepared').mkdir(parents=True, exist_ok=True)
        if (b / 'KMEANS.json').exists():
            cents[s] = np.load(b / 'centroids.npy')
            kinfo[s] = json.loads((b / 'KMEANS.json').read_text())
            continue
        idx = np.random.RandomState(s - 1).choice(n, m, False)
        sample = x[np.sort(idx)].astype(np.float16).astype(np.float32)
        sample /= np.linalg.norm(sample, axis=1, keepdims=True)
        with Gpu():
            assert 'GPU-' + str(torch.cuda.get_device_properties(0).uuid) == GPU_UUID
            t0 = time.time()
            c, obj, splits = kmeans(torch.from_numpy(sample).cuda(), L, seed=s)
            train_s = time.time() - t0
        del sample
        assert np.isfinite(c).all() and (np.linalg.norm(c, axis=1) > 0).all()
        np.save(b / 'centroids.npy', c)
        kinfo[s] = dict(L=L, system_seed=s, sample_seed=s - 1, kmeans_seed=s, training_points=m, niter=20,
                        obj=obj, empty_splits=splits, train_s=train_s,
                        sample_index_sha256=hashlib.sha256(np.sort(idx).astype(np.int64).tobytes()).hexdigest(),
                        centroids_sha256=hashlib.sha256(c.tobytes()).hexdigest())
        save(b / 'KMEANS.json', kinfo[s])
        cents[s] = c
        log(phase='kmeans', L=L, s=s, train_s=round(train_s, 1), obj=obj[-1], splits=splits)

    cunit = {s: cents[s] / np.linalg.norm(cents[s], axis=1, keepdims=True) for s in todo}
    near = {s: np.empty((n, 64), dtype=np.int32) for s in todo}
    q = np.load(PUB / 'queries.npy')
    basis = np.load(PUB / 'pca.npz')['basis']
    assert basis.dtype == np.float32 and q.dtype == np.float32
    pmax = max(GRID[L])
    with Gpu():
        cu = {s: torch.from_numpy(cunit[s]).cuda() for s in todo}
        for lo in range(0, n, 8192):
            block = torch.from_numpy(x[lo:lo + 8192]).cuda()
            for s in todo:
                near[s][lo:lo + len(block)] = torch.topk(block @ cu[s].T, 64, dim=1).indices.cpu().numpy()
        for s in todo:
            out = builds[s] / 'prepared'
            (torch.from_numpy(cents[s]).cuda() @ torch.from_numpy(basis).cuda()).cpu().numpy().tofile(out / 'centroids_pca.f32')
            probes = torch.topk(torch.from_numpy(q).cuda() @ cu[s].T, pmax, dim=1).indices.cpu().numpy().astype(np.uint32)
            probes.tofile(out / 'probes_all.u32')
        del cu, block
    log(phase='nearest_and_probes', L=L, s=time.time() - started)

    relevant = {d for r in rels.values() for d, g in r.items() if g > 0}
    row_for = {d: row for row, d in enumerate(ids) if d in relevant}
    for s in todo:
        b, out = builds[s], builds[s] / 'prepared'
        for name in LINKED:
            if not (out / name).exists():
                (out / name).symlink_to(PUB / name)
        t0 = time.time()
        strict, fallbacks = strict_cap(x, cunit[s], near[s], cap, perm_seed=s - 1)
        cap_s = time.time() - t0
        strict.astype(np.uint32).tofile(out / 'assignment_strict_cap1.5.u32')
        occ = np.bincount(strict, minlength=L)
        stats = dict(N=n, L=L, cap=cap, max=int(occ.max()), min=int(occ.min()), mean=float(occ.mean()),
                     empty_cells=int((occ == 0).sum()), cells_at_cap=int((occ == cap).sum()),
                     spill_fraction=float(np.mean(strict != near[s][:, 0])), fallback_count=fallbacks, cap_s=cap_s)
        del near[s]
        probes = np.fromfile(out / 'probes_all.u32', dtype=np.uint32).reshape(nq, -1)
        pool = {}
        for p in GRID[L]:
            pool[str(p)] = {}
            for qi, qid in enumerate(qids):
                positive = [d for d, g in rels[qid].items() if g > 0]
                cells = strict[[row_for[d] for d in positive if d in row_for]]
                pool[str(p)][qid] = dict(size=int(occ[probes[qi, :p]].sum()),
                                         qrels_recall=float(np.isin(cells, probes[qi, :p]).sum() / len(positive)))
        log(phase='assigned', s=s, **{k: v for k, v in stats.items() if k != 'N'})
        routed, info, enc_s, search_s = encode_and_search(b, L, s, n, nq, ids, qids)
        save(b / 'candidates.json', dict(L=L, s=s, grid=GRID[L], routed=routed))
        save(b / 'BUILD.json', dict(dataset=DS, L=L, system_seed=s, perm_seed=s - 1, saq_srand_seed=20260915 + s - 1,
                                    capacity=cap, assignment=stats, kmeans=kinfo[s], codec=info, encode_s=enc_s,
                                    search_s=search_s, pool=pool, encoder_sha256=sha(ENCODER),
                                    script_sha256=sha(__file__), finished=time.time()))
        log(phase='built', L=L, s=s, encode_s=round(enc_s, 1), search_s=round(sum(search_s), 1))
    log(phase='complete', L=L, elapsed=round(time.time() - started))


if __name__ == '__main__':
    main()
