import argparse
import hashlib
import json
import logging
import os
from pathlib import Path
import sys
import time

import faiss
import numpy as np
import torch

ROOT = Path('/encore/base')
BASE = ROOT / 'encbench'
sys.path.insert(0, str(BASE))
from bench import data, registry

PLAN = ((32, 5), (64, 3), (160, 2), (96, 1))
P_VALUES = (1, 4, 16, 64, 100, 128)
R_VALUES = (32, 64, 128, 256)
CHUNKS = {
    'nq': ROOT / 'sk_chunks/nq', 'fever': ROOT / 'sk_chunks/fever',
    'dbpedia': ROOT / 'sk_chunks/dbpedia', 'hotpotqa': ROOT / 'hotpotqa_chunks',
    'climate-fever': ROOT / 'climate_rescue/chunks_dense',
    'msmarco': BASE / 'tokivf_tmp/denseon__msmarco/chunks_dense',
}


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(8 << 20), b''):
            h.update(b)
    return h.hexdigest()


def save(path, value):
    tmp = Path(str(path) + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False))
    tmp.replace(path)


def packed_roundtrip(y, sig):
    bits, decoded, offset = [], [], 0
    for width, bitdepth in PLAN:
        block = y[:, offset:offset + width]
        scale = sig[offset:offset + width]
        if bitdepth == 1:
            # Exact zero uses the positive sign, so every value has a binary code.
            codes = (block >= 0).astype(np.uint8)
        else:
            step = 4 * scale / (2 ** (bitdepth - 1))
            low = -(2 ** (bitdepth - 1))
            codes = (np.clip(np.rint(block / step), low, -low - 1) - low).astype(np.uint8)
        bits.append(((codes[..., None] >> np.arange(bitdepth)) & 1).reshape(len(y), -1))
        offset += width
    packed = np.packbits(np.concatenate(bits, axis=1).astype(np.uint8), axis=1, bitorder='little')
    assert packed.shape == (len(y), 96)
    unpacked = np.unpackbits(packed, axis=1, bitorder='little')
    pos = offset = 0
    for width, bitdepth in PLAN:
        b = unpacked[:, pos:pos + width * bitdepth].reshape(len(y), width, bitdepth)
        codes = (b * (1 << np.arange(bitdepth))).sum(axis=2).astype(np.float32)
        scale = sig[offset:offset + width]
        if bitdepth == 1:
            decoded.append((2 * codes - 1) * (scale * 0.7979))
        else:
            decoded.append((codes - 2 ** (bitdepth - 1)) * (4 * scale / 2 ** (bitdepth - 1)))
        pos += width * bitdepth
        offset += width
    return packed, np.concatenate(decoded, axis=1)


def metrics(docs, rels, exact10, total_rels, pool_hits):
    weights = 1 / np.log2(np.arange(10) + 2)
    ideal = np.array(sorted((v for v in rels.values() if v > 0), reverse=True)[:10])
    idcg = float((ideal * weights[:len(ideal)]).sum())
    grades = np.array([max(rels.get(d, 0), 0) for d in docs[:10]])
    candidates = sorted((max(rels.get(d, 0), 0) for d in docs), reverse=True)[:10]
    oracle = float(np.array(candidates) @ weights[:len(candidates)]) / idcg if idcg else 0.0
    hit_positions = np.flatnonzero(grades > 0)
    return dict(
        ann_recall_at10=len(set(docs) & set(exact10)) / len(exact10),
        qrels_candidate_recall=sum(rels.get(d, 0) > 0 for d in docs) / total_rels,
        qrels_candidate_hit=float(any(rels.get(d, 0) > 0 for d in docs)),
        probed_pool_qrels_recall=pool_hits / total_rels,
        oracle_ndcg_at10=oracle,
        first_stage_ndcg_at10=float(grades @ weights[:len(grades)]) / idcg if idcg else 0.0,
        first_stage_mrr_at10=1 / float(hit_positions[0] + 1) if len(hit_positions) else 0.0,
        oracle_mrr_at10=float(any(rels.get(d, 0) > 0 for d in docs)),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('dataset', choices=CHUNKS)
    parser.add_argument('output')
    parser.add_argument('--subset', type=int, default=0)
    parser.add_argument('--clusters', type=int, default=4096)
    args = parser.parse_args()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'routes.done.json').exists():
        print('routes already complete', flush=True)
        return
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')
    torch.set_num_threads(4)
    faiss.omp_set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    started = time.time()
    def checkpoint(phase, **extra):
        save(out / 'route_status.json', dict(phase=phase, pid=os.getpid(), time=time.time(), **extra))
        logging.info('%s %s', phase, extra)

    ds, L = args.dataset, args.clusters
    corpus_path = BASE / 'data' / ds / 'docs_ordered.jsonl'
    checkpoint('load_canonical_query_ids')
    original_path = ROOT / 'route_results' / f'P1-denseon__{ds}__exact.routed.json'
    original = json.loads(original_path.read_text())
    queries, qrels = data.load_queries_qrels(ds)
    all_qids = sorted({q for cfg in original['configs'] for q in cfg['routed']} & queries.keys() & qrels.keys())
    qids = [all_qids[int(i * len(all_qids) / 400)] for i in range(400)]
    assert len(set(qids)) == 400
    del original
    save(out / 'query_ids.json', qids)
    save(out / 'query_texts.json', {q: queries[q] for q in qids})
    save(out / 'qrels.json', {q: qrels[q] for q in qids})

    checkpoint('load_embedding_chunks')
    full_ids = data.doc_ids(ds)
    full_N = len(full_ids)
    keep = np.sort(np.random.RandomState(0).choice(full_N, args.subset, False)) if args.subset else np.arange(full_N)
    ids = [full_ids[i] for i in keep]
    del full_ids
    N = len(ids)
    np.save(out / 'global_row_ids.npy', keep.astype(np.uint32))
    save(out / 'doc_ids.json', ids)
    D = np.empty((N, 768), dtype=np.float32)
    provenance = []
    pos = 0
    for c in range((full_N + 24999) // 25000):
        path = CHUNKS[ds] / f'emb_{c:06d}.npy'
        arr = np.load(path, mmap_mode='r')
        rows = keep[(keep >= c * 25000) & (keep < (c + 1) * 25000)] - c * 25000
        if len(rows):
            D[pos:pos + len(rows)] = arr[rows]
            pos += len(rows)
        provenance.append(dict(path=str(path), sha256=sha(path), shape=list(arr.shape), dtype=str(arr.dtype)))
    assert pos == N
    faiss.normalize_L2(D)
    save(out / 'input_manifest.json', dict(
        dataset=ds, full_N=full_N, N=N, subset=args.subset, L=L,
        original_routed_path=str(original_path), original_routed_sha256=sha(original_path),
        corpus_path=str(corpus_path), corpus_sha256=sha(corpus_path), chunks=provenance,
        script_sha256=sha(__file__), torch=torch.__version__, faiss=faiss.__version__,
        sample_rule='sorted union of canonical routed configs, deterministic floor stride to 400',
        sample_sha256=sha(out / 'query_ids.json'), p_values=P_VALUES, r_values=R_VALUES,
        codecs=['exact', 'legacy96', 'residual_dot96', 'reconstructed_cosine96'],
        quantizer='segmented PCA scalar quantizer; no full SAQ/RaBitQ guarantee',
        packed_code_bytes=96, external_doc_id_bytes=4,
        score_norm='queries and original document vectors normalized; residual_dot96 approximates original dot; reconstructed_cosine96 divides by norm derived from code and centroid',
    ))

    checkpoint('encode_400_queries')
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(registry.ENCODERS['denseon']['hf'], device='cuda:0')
    prefix = (model.prompts or {}).get('query') or registry.ENCODERS['denseon'].get('q_prefix', '')
    Q = model.encode([queries[q] for q in qids], prompt=prefix or None, batch_size=128,
                     convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False).astype(np.float32)
    del model
    torch.cuda.empty_cache()
    np.save(out / 'queries.npy', Q)

    checkpoint('kmeans', training_size=min(N, 400000))
    km = faiss.Kmeans(768, L, niter=20, seed=1, verbose=False, max_points_per_centroid=10000)
    km.train(D[np.random.RandomState(0).choice(N, min(400000, N), False)])
    C = torch.from_numpy(km.centroids.reshape(L, 768)).cuda()
    Dt = torch.from_numpy(D).cuda()
    del D
    Qt = torch.from_numpy(Q).cuda()
    near = np.empty((N, 64), dtype=np.int32)
    checkpoint('nearest_cells')
    for s in range(0, N, 8192):
        near[s:s + 8192] = torch.topk(Dt[s:s + 8192] @ C.T, 64, dim=1).indices.cpu().numpy()
    qcell = Qt @ C.T
    qcells = torch.topk(qcell, max(P_VALUES), dim=1).indices.cpu().numpy()
    raw = near[:, 0].copy()
    cap = int(np.ceil(1.5 * N / L))
    assignments = {'raw': raw}
    assignment_stats = {}
    for policy in ('legacy_cap1.5', 'strict_cap1.5'):
        checkpoint('cap_and_spill', policy=policy, cap=cap)
        occ = np.zeros(L, dtype=np.int64)
        assign = np.empty(N, dtype=np.int32)
        spilled = overflow = 0
        for row in np.random.RandomState(0).permutation(N):
            eligible = near[row][occ[near[row]] < cap]
            if len(eligible):
                cell = eligible[0]
            elif policy == 'legacy_cap1.5':
                cell = near[row][np.argmin(occ[near[row]])]
                overflow += 1
            else:
                candidates = np.flatnonzero(occ < cap)
                cell = candidates[int(torch.argmax(Dt[row] @ C[candidates].T))]
                overflow += 1
            assign[row] = cell
            occ[cell] += 1
            spilled += cell != near[row, 0]
        assignments[policy] = assign
        assignment_stats[policy] = dict(cap=cap, max=int(occ.max()), fallback_count=overflow,
                                        spill_fraction=spilled / N, cap_violations=int((occ > cap).sum()))
        if policy.startswith('strict'):
            assert occ.max() <= cap
    del near
    id2row = {d: i for i, d in enumerate(ids)}
    rel_rows = [np.array([id2row[d] for d, v in qrels[q].items() if v > 0 and d in id2row], dtype=np.int64) for q in qids]
    del id2row
    exact10 = []
    for i in range(400):
        top = torch.topk(Dt @ Qt[i], min(10, N)).indices.cpu().tolist()
        exact10.append([ids[d] for d in top])
    save(out / 'exact_top10.json', dict(zip(qids, exact10)))

    for policy, assign in assignments.items():
        path = out / f'routes_{policy}.json'
        if path.exists():
            continue
        checkpoint('fit_quantizer', policy=policy)
        cells = torch.from_numpy(assign.astype(np.int64)).cuda()
        np.save(out / f'assignment_{policy}.npy', assign)
        occ = np.bincount(assign, minlength=L)
        assignment_stats.setdefault(policy, dict(max=int(occ.max()), cap=None))
        assignment_stats[policy].update(N=N, L=L, mean=float(occ.mean()), min=int(occ.min()),
                                        actual_padded_database_bytes=int(L * occ.max() * 100))
        order_np = np.argsort(assign, kind='stable')
        boundaries = np.concatenate(([0], np.cumsum(occ)))
        mu = torch.zeros(768, device='cuda')
        for s in range(0, N, 16384):
            mu += (Dt[s:s + 16384] - C[cells[s:s + 16384]]).sum(0)
        mu /= N
        cov = torch.zeros((768, 768), device='cuda')
        for s in range(0, N, 16384):
            v = Dt[s:s + 16384] - C[cells[s:s + 16384]] - mu
            cov += v.T @ v
        w, V = torch.linalg.eigh(cov / N)
        Vk = V.flip(1)[:, :352].contiguous()
        sig = w.flip(0)[:352].clamp(min=1e-12).sqrt()
        np.savez(out / f'quantizer_{policy}.npz', centroids=C.cpu().numpy(), mean=mu.cpu().numpy(),
                 basis=Vk.cpu().numpy(), scale=sig.cpu().numpy())
        codes_path = out / f'codes96_{policy}.npy'
        packed = np.lib.format.open_memmap(codes_path, mode='w+', dtype=np.uint8, shape=(N, 96))
        Yhat = torch.empty((N, 352), dtype=torch.float16, device='cuda')
        sig_np = sig.cpu().numpy()
        zero_sign_count = 0
        for s in range(0, N, 16384):
            y = ((Dt[s:s + 16384] - C[cells[s:s + 16384]] - mu) @ Vk).cpu().numpy()
            zero_sign_count += int((y[:, -96:] == 0).sum())
            pack, reconstructed = packed_roundtrip(y, sig_np)
            packed[s:s + len(y)] = pack
            Yhat[s:s + len(y)] = torch.from_numpy(reconstructed).cuda().half()
        packed.flush()
        del packed
        base = C + mu
        base_norm = (base * base).sum(1)
        base_proj = base @ Vk
        configs = []
        for p in P_VALUES:
            selections = {key: {} for key in ('exact', 'legacy96', 'residual_dot96', 'reconstructed_cosine96')}
            per_query = {key: {} for key in selections}
            pool_sizes = []
            for i, q in enumerate(qids):
                chosen = qcells[i, :p]
                rows = np.concatenate([order_np[boundaries[c]:boundaries[c + 1]] for c in chosen])
                cand = torch.from_numpy(rows).cuda()
                cy = Yhat[cand]
                centroid_scores = qcell[i, cells[cand]]
                dot = cy.float() @ (Qt[i] @ Vk) + centroid_scores
                # The q·mu term is constant across candidates but needed before cosine normalization.
                yfloat = cy.float()
                norm2 = base_norm[cells[cand]] + 2 * (yfloat * base_proj[cells[cand]]).sum(1) + (yfloat * yfloat).sum(1)
                scores = {'exact': Dt[cand] @ Qt[i],
                          'legacy96': (cy @ ((Qt[i] - mu) @ Vk).half()).float() + centroid_scores,
                          'residual_dot96': dot,
                          'reconstructed_cosine96': (dot + Qt[i] @ mu) / norm2.clamp(min=1e-12).sqrt()}
                pool_sizes.append(len(rows))
                pool_hits = int(np.isin(assign[rel_rows[i]], chosen).sum())
                nrel = sum(v > 0 for v in qrels[q].values())
                assert nrel > 0
                for codec, values in scores.items():
                    top = cand[torch.topk(values, min(256, len(rows))).indices].cpu().tolist()
                    docs = [ids[d] for d in top]
                    selections[codec][q] = docs
                    per_query[codec][q] = {str(r): metrics(docs[:r], qrels[q], exact10[i], nrel, pool_hits) for r in R_VALUES}
            for codec in selections:
                configs.append(dict(policy=policy, codec=codec, p=p, routed=selections[codec],
                                    per_query=per_query[codec], pool_sizes=pool_sizes,
                                    avg_pool_size=float(np.mean(pool_sizes))))
            checkpoint('selected_candidates', policy=policy, p=p)
        save(path, dict(dataset=ds, N=N, L=L, qids=qids, configs=configs,
                        assignment=assignment_stats[policy], zero_sign_count=zero_sign_count,
                        packed_codes_sha256=sha(codes_path)))
        historical_path = ROOT / 'route_results' / f'sketchloop__{ds}.routed.json'
        if policy == 'raw' and not args.subset and historical_path.exists():
            historical = json.loads(historical_path.read_text())
            before = next(c for c in historical['configs'] if c['p'] == 64)['routed']
            after = next(c for c in configs if c['p'] == 64 and c['codec'] == 'legacy96')['routed']
            overlap = {q: len(set(after[q]) & {d for d, _ in before[q]}) / len(after[q]) for q in qids}
            save(out / 'legacy_reproduction.json', dict(
                historical_path=str(historical_path), historical_sha256=sha(historical_path),
                mean_candidate_overlap=float(np.mean(list(overlap.values()))), per_query_overlap=overlap,
                caveats='PCA accumulation uses smaller blocks, explicit binary code rounds zero positive; GPU and CPU library versions may differ. This comparison detects rather than assumes legacy reproduction.'))
            del historical
        del Yhat, cells
        torch.cuda.empty_cache()
    save(out / 'assignment_stats.json', assignment_stats)
    save(out / 'routes.done.json', dict(status='ok', elapsed_s=time.time() - started, dataset=ds, N=N))
    checkpoint('done', elapsed_s=time.time() - started)


if __name__ == '__main__':
    main()
