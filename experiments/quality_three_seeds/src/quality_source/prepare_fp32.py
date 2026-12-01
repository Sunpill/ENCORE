import argparse
import json
import os
import time

from common import HERE, POLICIES, QUALITY, bind_identity, dataset_inputs, require_release, save, sha, source_identity


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('dataset')
    parser.add_argument('output')
    parser.add_argument('--encoded', required=True)
    args = parser.parse_args()
    require_release()
    from pathlib import Path
    import numpy as np
    import torch

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    encoded = json.loads((Path(args.encoded) / 'COMPLETE.json').read_text())
    assert encoded['status'] == 'PASS' and encoded['output_dtype'] == 'float32'
    args.gate = encoded['gate']
    expected = dataset_inputs(args.dataset)
    expected['fp32_encoding_sha256'] = sha(Path(args.encoded)/'COMPLETE.json')
    bind_identity(out, dict(**source_identity(), dataset=args.dataset, gate=args.gate, input_snapshot=expected))
    if (out / 'prepared.done.json').exists():
        return
    source = QUALITY / args.dataset
    plan = json.loads((HERE / 'PLAN.json').read_text())
    inputs = json.loads((source / 'input_manifest.json').read_text())
    assert inputs['N'] == inputs['full_N'] and inputs['L'] == 4096
    started = time.time()

    def checkpoint(phase, **extra):
        value = dict(phase=phase, pid=os.getpid(), updated=time.time(), **extra)
        save(out / 'prepare_status.json', value)
        print(json.dumps(value), flush=True)

    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    n_full = inputs['N']
    count = encoded['N']
    keep = np.arange(count)
    ids = json.loads((source / 'doc_ids.json').read_text())
    ids = [ids[int(i)] for i in keep]
    qids = json.loads((source / 'query_ids.json').read_text())
    if args.gate:
        qids = qids[:16]
    queries = json.loads((source / 'query_texts.json').read_text())
    qrels = json.loads((source / 'qrels.json').read_text())
    queries = {q: queries[q] for q in qids}
    qrels = {q: qrels[q] for q in qids}
    for name, value in [('query_ids', qids), ('query_texts', queries), ('qrels', qrels), ('doc_ids', ids)]:
        save(out / (name + '.json'), value)
    np.save(out / 'global_row_ids.npy', keep.astype(np.uint32))

    checkpoint('load_fresh_fp32_embeddings', N=count)
    x = np.empty((count, 768), dtype=np.float32)
    for index, entry in enumerate(encoded['chunks']):
        start = int(np.searchsorted(keep, index * 25000))
        end = int(np.searchsorted(keep, (index + 1) * 25000))
        if start == end:
            continue
        assert sha(entry['path']) == entry['sha256']
        chunk = np.load(entry['path'], mmap_mode='r')
        assert chunk.dtype == np.float32
        x[start:end] = chunk[keep[start:end] - index * 25000]
        norms = np.linalg.norm(x[start:end], axis=1, keepdims=True)
        assert np.isfinite(norms).all() and (norms > 0).all()
        x[start:end] /= norms
    q = np.load(Path(args.encoded) / 'queries.npy')[:len(qids)].astype(np.float32)
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    c = np.load(source / 'quantizer_raw.npz')['centroids'].astype(np.float32)
    c_norms = np.linalg.norm(c, axis=1)
    assert (c_norms > 0).all() and len(c) == 4096
    c_unit = c / c_norms[:, None]
    np.save(out / 'centroids.npy', c)
    np.save(out / 'queries.npy', q)
    ct, qt = torch.from_numpy(c_unit).cuda(), torch.from_numpy(q).cuda()
    probes = torch.topk(qt @ ct.T, 128, dim=1).indices.cpu().numpy().astype(np.uint32)
    probes.tofile(out / 'probes.u32')
    np.save(out / 'qcells.npy', probes)

    checkpoint('cosine_assignment_population_pca_and_dense_reference')
    near = np.empty((count, 64), dtype=np.int32)
    sum_x = torch.zeros(768, dtype=torch.float64, device='cuda')
    sum_xx = torch.zeros((768, 768), dtype=torch.float64, device='cuda')
    best_scores = torch.full((len(qids), 10), -torch.inf, device='cuda')
    best_rows = torch.zeros((len(qids), 10), dtype=torch.int64, device='cuda')
    for start in range(0, count, 8192):
        block = torch.from_numpy(x[start:start + 8192]).cuda()
        near[start:start + len(block)] = torch.topk(block @ ct.T, 64, dim=1).indices.cpu().numpy()
        block64 = block.double()
        sum_x += block64.sum(0)
        sum_xx += block64.T @ block64
        scores, rows = torch.topk(qt @ block.T, min(10, len(block)), dim=1)
        merged_scores = torch.cat([best_scores, scores], dim=1)
        merged_rows = torch.cat([best_rows, rows + start], dim=1)
        best_scores, indices = torch.topk(merged_scores, 10, dim=1)
        best_rows = torch.gather(merged_rows, 1, indices)
    mean = sum_x / count
    covariance = sum_xx / count - mean[:, None] @ mean[None, :]
    values, basis = torch.linalg.eigh((covariance + covariance.T) / 2)
    basis = basis.flip(1).float().contiguous()
    variance = values.flip(0).clamp(min=0).float().cpu().numpy()
    orthogonal_error = float((basis.T @ basis - torch.eye(768, device='cuda')).abs().max())
    assert orthogonal_error < 1e-5
    np.savez(out / 'pca.npz', basis=basis.cpu().numpy(), mean=mean.cpu().numpy(), variance=variance)
    variance.tofile(out / 'variance.f32')
    (torch.from_numpy(c).cuda() @ basis).cpu().numpy().tofile(out / 'centroids_pca.f32')
    (qt @ basis).cpu().numpy().tofile(out / 'queries_pca.f32')
    exact10 = {qid: [ids[r] for r in rows] for qid, rows in zip(qids, best_rows.cpu().tolist())}
    save(out / 'exact_top10.json', exact10)
    with (out / 'vectors_pca.f32').open('wb') as projected:
        for start in range(0, count, 16384):
            (torch.from_numpy(x[start:start + 16384]).cuda() @ basis).cpu().numpy().tofile(projected)
    sample = torch.from_numpy(x[np.random.RandomState(20260915).choice(count, 32, False)]).cuda()
    d2 = ((sample - qt[0]) ** 2).sum(1)
    rotated_d2 = (((sample - qt[0]) @ basis) ** 2).sum(1)
    cosine_error = float(((1 - 0.5 * d2) - sample @ qt[0]).abs().max())
    distance_error = float((d2 - rotated_d2).abs().max())
    assert max(cosine_error, distance_error) < 1e-5

    checkpoint('strict_cap_assignment')
    raw = near[:, 0].copy()
    capacity = int(np.ceil(1.5 * count / len(c)))
    occupancy = np.zeros(len(c), dtype=np.int64)
    strict = np.empty(count, dtype=np.int32)
    fallbacks = 0
    for row in np.random.RandomState(0).permutation(count):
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
    assignments = {'raw': raw, 'strict_cap1.5': strict}
    stats, configs = {}, []
    relevant_ids = {d for rels in qrels.values() for d, value in rels.items() if value > 0}
    relevant_rows = {d: row for row, d in enumerate(ids) if d in relevant_ids}
    pools = {}
    for policy in POLICIES:
        assignment = assignments[policy]
        assignment.astype(np.uint32).tofile(out / f'assignment_{policy}.u32')
        np.save(out / f'assignment_{policy}.npy', assignment)
        occ = np.bincount(assignment, minlength=len(c))
        order = np.argsort(assignment, kind='stable')
        boundaries = np.r_[0, np.cumsum(occ)]
        np.save(out / f'member_order_{policy}.npy', order.astype(np.uint32))
        np.save(out / f'member_boundaries_{policy}.npy', boundaries)
        stats[policy] = dict(N=count, L=len(c), max=int(occ.max()), min=int(occ.min()),
                             cap=capacity if policy != 'raw' else None,
                             overflowing_cells=int((occ > capacity).sum()) if policy != 'raw' else None,
                             spill_fraction=float(np.mean(assignment != raw)),
                             fallback_count=fallbacks if policy != 'raw' else 0)
        routed, pool_info = {}, {}
        for qi, qid in enumerate(qids):
            selected = probes[qi, :64]
            rows = np.concatenate([order[boundaries[k]:boundaries[k + 1]] for k in selected])
            pool_rels = [relevant_rows[d] for d, value in qrels[qid].items() if value > 0 and d in relevant_rows]
            total_rels = sum(value > 0 for value in qrels[qid].values())
            info = {}
            for p in (1, 4, 16, 64, 128):
                cells = probes[qi, :p]
                info[str(p)] = dict(size=int(occ[cells].sum()),
                                   qrels_recall=float(np.isin(assignment[pool_rels], cells).sum() / total_rels))
            pool_info[qid] = info
            if len(rows):
                scores = torch.from_numpy(x[rows]).cuda() @ qt[qi]
                top_scores, top = torch.topk(scores, min(256, len(rows)))
                ranked = sorted(zip(top_scores.cpu().tolist(), rows[top.cpu().numpy()].tolist()), key=lambda t: (-t[0], t[1]))
                routed[qid] = [ids[row] for _, row in ranked]
            else:
                routed[qid] = []
        pools[policy] = pool_info
        configs.append(dict(name=f'{policy}__exact__p64', policy=policy, selector='exact', p=64, routed=routed))
    save(out / 'assignment_stats.json', stats)
    save(out / 'pool_metrics.json', pools)
    save(out / 'exact_candidates.json', dict(qids=qids, configs=configs))
    manifest = dict(dataset=args.dataset, gate=args.gate, N=count, full_N=n_full, L=len(c), D=768, NQ=len(qids),
                    probe_stride=128, plan_sha256=sha(HERE / 'PLAN.json'), source_inputs=expected,
                    source_centroid_sha256=sha(source / 'quantizer_raw.npz'),
                    normalized_centroid_routing=True, residual_anchor='original centroid',
                    pca='full768 population covariance of freshly encoded FP32 embeddings; fixed old public centroids; shared across policies',
                    orthogonal_error=orthogonal_error, distance_error=distance_error, cosine_error=cosine_error,
                    centroid_norm_min=float(c_norms.min()), centroid_norm_max=float(c_norms.max()),
                    centroid_norm_cv=float(c_norms.std() / c_norms.mean()),
                    started=started, finished=time.time(), script_sha256=sha(__file__))
    manifest['artifacts'] = {p.name: dict(bytes=p.stat().st_size, sha256=sha(p)) for p in sorted(out.iterdir())
                             if p.is_file() and p.name != 'prepare_status.json'}
    save(out / 'prepared.done.json', manifest)
    checkpoint('complete', N=count)


if __name__ == '__main__':
    main()
