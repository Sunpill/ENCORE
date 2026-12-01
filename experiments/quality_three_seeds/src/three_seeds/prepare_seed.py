"""Index-side preparation for several builds of one corpus in one pass over the embeddings.

A build = (centroids, permutation seed). For every build this repeats, with the same operations,
block sizes and precision, the index-building part of prepare_fp32.py (sha256 dec52ab0...) and the
whole of prepare_sweep.py (sha256 83d35c8c...) of quality_source_1789487068:
  cosine top-64 on the normalized centroids (blocks of 8192), strict cap-and-spill with
  c = ceil(1.5 N / 4096) in the order RandomState(perm_seed).permutation(N), rotated centroids,
  512 probes per query, exact FP32 masked top-256 for both policies at every p of the grid
  (16 queries per batch, document blocks of 65536), pool metrics, exhaustive top-10.
Seed independent and therefore reused from the published fp32_prepared (symlinks, sha256 checked):
  pca.npz basis, vectors_pca.f32, variance.f32, queries_pca.f32, queries.npy, doc_ids, query files.
usage: prepare_seed.py PLAN.json
PLAN: {"dataset":..., "out":..., "builds":[{"tag":..., "centroids":path(.npy or .npz), "perm_seed":int,
        "check_seed":int}]}
"""
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch

CAMPAIGN = Path('/encore/runs/eval_0916')
ENC = CAMPAIGN / 'encoder_full_run_1789486361'
GRID = [1, 4, 16, 32, 64, 100, 128, 256, 512]
POLICIES = ('raw', 'strict_cap1.5')
FLOOR = 80 << 30
OWN_UUID = 'GPU-4ed2b07d-8b87-040c-7d41-069f56a7e760'
LINKED = ['vectors_pca.f32', 'variance.f32', 'queries_pca.f32', 'queries.npy', 'doc_ids.json', 'query_ids.json',
          'query_texts.json', 'qrels.json', 'pca.npz', 'global_row_ids.npy']


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def save(path, value):
    path = Path(path)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding='utf-8')
    tmp.replace(path)


def main():
    plan = json.loads(Path(sys.argv[1]).read_text())
    ds, root = plan['dataset'], Path(plan['out'])
    pub = CAMPAIGN / 'quality_campaign_1789487160' / f'fresh_{ds}' / 'fp32_prepared'
    pub_sweep = CAMPAIGN / 'quality_campaign_1789487160' / f'fresh_{ds}' / 'sweep_prepared'
    builds = [b for b in plan['builds'] if not (root / b['tag'] / 'prepared' / 'prepared.done.json').exists()]
    if not builds:
        print('nothing to do')
        return
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    gpu = 'GPU-' + str(torch.cuda.get_device_properties(0).uuid)
    assert gpu == OWN_UUID, gpu
    assert shutil.disk_usage(root.parent if root.parent.exists() else '/encore').free > FLOOR
    meta = json.loads((pub / 'prepared.done.json').read_text())
    count = meta['N']
    started = time.time()

    def checkpoint(phase, **extra):
        print(json.dumps(dict(phase=phase, dataset=ds, elapsed=round(time.time() - started, 1), **extra)), flush=True)

    outs = {}
    for b in builds:
        out = root / b['tag'] / 'prepared'
        out.mkdir(parents=True, exist_ok=True)
        for name in LINKED:
            assert sha(pub / name) == meta['artifacts'][name]['sha256'] if name not in ('vectors_pca.f32',) else True
            if not (out / name).exists():
                (out / name).symlink_to(pub / name)
        outs[b['tag']] = out
    assert (pub / 'vectors_pca.f32').stat().st_size == count * 768 * 4 == meta['artifacts']['vectors_pca.f32']['bytes']
    ids = json.loads((pub / 'doc_ids.json').read_text())
    qids = json.loads((pub / 'query_ids.json').read_text())
    rels = json.loads((pub / 'qrels.json').read_text())
    assert len(ids) == count and len(qids) == 400

    checkpoint('load_fresh_fp32_embeddings', N=count, builds=[b['tag'] for b in builds])
    encoded = json.loads((ENC / ds / 'COMPLETE.json').read_text())
    assert encoded['N'] == count and encoded['status'] == 'PASS' and encoded['output_dtype'] == 'float32'
    x = np.empty((count, 768), dtype=np.float32)
    for index, entry in enumerate(encoded['chunks']):
        chunk = np.load(entry['path'], mmap_mode='r')
        assert chunk.dtype == np.float32
        s = index * 25000
        x[s:s + len(chunk)] = chunk
        norms = np.linalg.norm(x[s:s + len(chunk)], axis=1, keepdims=True)
        assert np.isfinite(norms).all() and (norms > 0).all()
        x[s:s + len(chunk)] /= norms
    q = np.load(pub / 'queries.npy')
    assert q.shape == (400, 768) and q.dtype == np.float32
    qt = torch.from_numpy(q).cuda()
    basis = torch.from_numpy(np.load(pub / 'pca.npz')['basis']).cuda()
    assert basis.dtype == torch.float32

    checkpoint('centroids_and_nearest_cells')
    cent, cunit, ctg, near = {}, {}, {}, {}
    for b in builds:
        path = Path(b['centroids'])
        c = (np.load(path)['centroids'] if path.suffix == '.npz' else np.load(path)).astype(np.float32)
        c_norms = np.linalg.norm(c, axis=1)
        assert c.shape == (4096, 768) and (c_norms > 0).all()
        cent[b['tag']], cunit[b['tag']] = c, c / c_norms[:, None]
        ctg[b['tag']] = torch.from_numpy(cunit[b['tag']]).cuda()
        near[b['tag']] = np.empty((count, 64), dtype=np.int32)
    for start in range(0, count, 8192):
        block = torch.from_numpy(x[start:start + 8192]).cuda()
        for b in builds:
            near[b['tag']][start:start + len(block)] = torch.topk(block @ ctg[b['tag']].T, 64, dim=1).indices.cpu().numpy()
    del block

    capacity = int(np.ceil(1.5 * count / 4096))
    assignments, probes_of, stats_of = {}, {}, {}
    for b in builds:
        tag, out = b['tag'], outs[b['tag']]
        checkpoint('strict_cap_assignment', tag=tag, perm_seed=b['perm_seed'])
        c, c_unit = cent[tag], cunit[tag]
        raw = near[tag][:, 0].copy()
        occupancy = np.zeros(4096, dtype=np.int64)
        strict = np.empty(count, dtype=np.int32)
        fallbacks = 0
        nt = near[tag]
        for row in np.random.RandomState(b['perm_seed']).permutation(count):
            eligible = nt[row][occupancy[nt[row]] < capacity]
            if len(eligible):
                cluster = eligible[0]
            else:
                available = np.flatnonzero(occupancy < capacity)
                cluster = available[int(np.argmax(c_unit[available] @ x[row]))]
                fallbacks += 1
            strict[row] = cluster
            occupancy[cluster] += 1
        assert occupancy.max() <= capacity
        del near[tag]
        assignments[tag] = {'raw': raw, 'strict_cap1.5': strict}
        stats = {}
        for policy in POLICIES:
            a = assignments[tag][policy]
            a.astype(np.uint32).tofile(out / f'assignment_{policy}.u32')
            np.save(out / f'assignment_{policy}.npy', a)
            occ = np.bincount(a, minlength=4096)
            stats[policy] = dict(N=count, L=4096, max=int(occ.max()), min=int(occ.min()), mean=float(occ.mean()),
                                 cap=capacity if policy != 'raw' else None,
                                 cells_at_cap=int((occ == capacity).sum()) if policy != 'raw' else None,
                                 overflowing_cells=int((occ > capacity).sum()),
                                 spill_fraction=float(np.mean(a != raw)),
                                 fallback_count=fallbacks if policy != 'raw' else 0,
                                 max_over_mean=float(occ.max() / occ.mean()))
        stats_of[tag] = stats
        save(out / 'assignment_stats.json', stats)
        np.save(out / 'centroids.npy', c)
        (torch.from_numpy(c).cuda() @ basis).cpu().numpy().tofile(out / 'centroids_pca.f32')
        cn = np.load(out / 'centroids.npy')
        cn /= np.linalg.norm(cn, axis=1, keepdims=True)
        probes = torch.topk(qt @ torch.from_numpy(cn).cuda().T, 512, dim=1).indices.cpu().numpy().astype(np.uint32)
        probes.tofile(out / 'probes.u32')
        np.save(out / 'qcells.npy', probes)
        probes_of[tag] = probes
        sample = torch.from_numpy(x[np.random.RandomState(b['check_seed']).choice(count, 32, False)]).cuda()
        d2 = ((sample - qt[0]) ** 2).sum(1)
        rotated_d2 = (((sample - qt[0]) @ basis) ** 2).sum(1)
        cosine_error = float(((1 - 0.5 * d2) - sample @ qt[0]).abs().max())
        distance_error = float((d2 - rotated_d2).abs().max())
        assert max(cosine_error, distance_error) < 1e-5
        stats_of[tag]['rotation_check'] = dict(check_seed=b['check_seed'], cosine_error=cosine_error,
                                               distance_error=distance_error)
    del x, ctg

    checkpoint('exact_probe_sweep')
    xp = np.memmap(pub / 'vectors_pca.f32', mode='r', dtype=np.float32).reshape(-1, 768)
    qp = torch.from_numpy(np.fromfile(pub / 'queries_pca.f32', dtype=np.float32).reshape(-1, 768)).cuda()
    assert xp.shape[0] == count and qp.shape[0] == 400
    gpu_assign = {(t, p): torch.from_numpy(assignments[t][p].astype(np.int64)).cuda() for t in assignments for p in POLICIES}
    occ = {(t, p): np.bincount(assignments[t][p], minlength=4096) for t in assignments for p in POLICIES}
    relevant = {d for r in rels.values() for d, g in r.items() if g > 0}
    row_for = {d: row for row, d in enumerate(ids) if d in relevant}
    pools = {t: {p: {} for p in POLICIES} for t in assignments}
    configs = {t: [dict(name=f'{policy}__exact_fp32__p{p}', policy=policy, selector='exact_fp32', p=p, routed={})
                   for policy in POLICIES for p in GRID] for t in assignments}
    by_key = {t: {(c['policy'], c['p']): c for c in configs[t]} for t in assignments}
    exact10 = {}
    for qi, qid in enumerate(qids):
        if qi % 16 == 0:
            batch = qp[qi:qi + 16]
            score_batch = torch.empty((len(batch), count), device='cuda', dtype=torch.float32)
            for start in range(0, count, 65536):
                block = torch.from_numpy(np.array(xp[start:start + 65536])).cuda()
                score_batch[:, start:start + len(block)] = batch @ block.T
        scores = score_batch[qi % 16]
        dense = torch.topk(scores, 10).indices.cpu().tolist()
        exact10[qid] = [ids[row] for row in dense]
        positive = [d for d, g in rels[qid].items() if g > 0]
        for tag in assignments:
            probes = probes_of[tag]
            for policy in POLICIES:
                ranks = np.full(4096, 4096, dtype=np.int64)
                ranks[probes[qi]] = np.arange(512)
                doc_rank = torch.from_numpy(ranks).cuda()[gpu_assign[tag, policy]]
                rel_cells = assignments[tag][policy][[row_for[d] for d in positive if d in row_for]]
                pools[tag][policy][qid] = {}
                for p in GRID:
                    pool_size = int(occ[tag, policy][probes[qi, :p]].sum())
                    masked = scores.masked_fill(doc_rank >= p, -torch.inf)
                    values, rows = torch.topk(masked, min(256, pool_size))
                    ranked = sorted(zip(values.cpu().tolist(), rows.cpu().tolist()), key=lambda v: (-v[0], v[1]))
                    assert all(np.isfinite(v) for v, _ in ranked)
                    by_key[tag][policy, p]['routed'][qid] = [ids[row] for _, row in ranked]
                    pools[tag][policy][qid][str(p)] = dict(
                        size=pool_size, qrels_recall=float(np.isin(rel_cells, probes[qi, :p]).sum() / len(positive)))
        if qi % 40 == 0:
            checkpoint('exact_probe_sweep_progress', done=qi + 1)
    old10 = json.loads((pub_sweep / 'exact_top10.json').read_text())
    exhaustive = dict(identical_lists=sum(old10[q] == exact10[q] for q in qids),
                      identical_sets=sum(set(old10[q]) == set(exact10[q]) for q in qids), queries=len(qids),
                      published=str(pub_sweep / 'exact_top10.json'), published_sha256=sha(pub_sweep / 'exact_top10.json'))
    for b in builds:
        tag, out = b['tag'], outs[b['tag']]
        assert shutil.disk_usage(out).free > FLOOR
        save(out / 'exact_top10.json', exact10)
        save(out / 'pool_metrics.json', pools[tag])
        save(out / 'exact_candidates.json', dict(qids=qids, configs=configs[tag]))
        result = dict(dataset=ds, tag=tag, N=count, full_N=meta['full_N'], NQ=len(qids), D=768, L=4096, gate=False,
                      perm_seed=b['perm_seed'], check_seed=b['check_seed'], centroids_source=b['centroids'],
                      centroids_sha256=hashlib.sha256(cent[tag].tobytes()).hexdigest(), capacity=capacity,
                      assignment=stats_of[tag], exhaustive_control=exhaustive, probe_stride=512, grid=GRID,
                      gpu_uuid=gpu, torch=torch.__version__, numpy=np.__version__, script_sha256=sha(__file__),
                      reused_seed_independent=LINKED, finished=time.time())
        result['artifacts'] = {p.name: dict(bytes=p.stat().st_size, sha256=sha(p)) for p in sorted(out.iterdir())
                               if p.is_file() and not p.is_symlink() and p.name != 'prepared.done.json'}
        save(out / 'prepared.done.json', result)
        checkpoint('build_done', tag=tag, spill=stats_of[tag]['strict_cap1.5']['spill_fraction'],
                   fallbacks=stats_of[tag]['strict_cap1.5']['fallback_count'], exhaustive=exhaustive['identical_lists'])
    checkpoint('complete', pid=os.getpid())


if __name__ == '__main__':
    main()
