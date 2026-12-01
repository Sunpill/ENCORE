"""MS MARCO corpus-size scaling of the first stage: at a fixed cluster size, does the scanned fraction p/L that a given
quality needs shrink as the corpus grows?

Corpora N/8, N/4, N/2 and N (N = 8,841,823). A subsample keeps every document judged relevant for the 400 queries and
draws the rest uniformly by RandomState(100+s), so each of the runs s = 1, 2, 3 has its own subsample. Two cluster sizes
with L proportional to the corpus: N/L = 2,159 (the paper's L = 4,096 at N) and 540 (L = 16,384 at N). Each build is
lbuild.py's procedure with its seeds (k-means, strict cap, rotated centroids, SAQ2 encode, chunked search); probes
p = L/256 ... L/8 (0.39% to 12.5% of the clusters). The SAQ variance and PCA basis stay the full corpus's.
Reference per subsample: exhaustive FP32 top 32 (deterministic given the subsample) + the same cross-encoder.
Scorers: Ettin 17M (the campaign's signature and caches) and Ettin 150M.
usage: sscale.py WORKROOT RESULTS        env BUILD_CPUS
"""
import hashlib
import json
import math
import os
import shutil
import sqlite3
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, '/encore/runs/lsweep_msmarco_1104/src')
from lbuild import (CPUS, ENC, ENCODER, FLOOR, GPU_UUID, LIB, PUB, STRIDE, Gpu, kmeans, log, read_hits,  # noqa: E402
                    run, save, sha, strict_cap)

RUNS = Path('/encore/runs')
QUALITY = RUNS / 'campaign_0915/quality'
CAMPAIGN = RUNS / 'eval_0916/quality_campaign_1789487160'
SRC = RUNS / 'eval_0916/quality_source_1789487068'
SEEDS_RUN = RUNS / 'quality_seeds_0930'
CORPUS = Path('/encore/base/encbench/data')
HUB = Path('/encore/base/hf_cache/hub')
DS, R = 'msmarco', 32
SIZES = {'n8': 8, 'n4': 4, 'n2': 2, 'n1': 1}
FAMILIES = {'c2159': 4096, 'c540': 16384}
SHARES = [256, 128, 64, 32, 16, 8]
SEEDS = (1, 2, 3)


def text_prefix(text):
    return text.encode('utf-8')[:2048].decode('utf-8', errors='ignore')


def metrics(rels, ranked, candidates):
    relevant = {d: g for d, g in rels.items() if g > 0}
    weight = [1 / math.log2(i + 2) for i in range(10)]
    ideal = sum(a * b for a, b in zip(sorted(relevant.values(), reverse=True), weight))
    grades = [relevant.get(d, 0) for d in ranked[:10]]
    return dict(ndcg_at10=sum(a * b for a, b in zip(grades, weight)) / ideal,
                mrr_at10=next((1 / (i + 1) for i, g in enumerate(grades) if g > 0), 0.),
                qrels_candidate_recall=len(set(candidates) & set(relevant)) / len(relevant))


def exhaustive(vec_path, n_sub, qp):
    vec = np.memmap(vec_path, dtype=np.float32, mode='r', shape=(n_sub, 768))
    q = torch.from_numpy(qp).cuda()
    top_s = torch.full((len(qp), R), -math.inf, device='cuda')
    top_i = torch.zeros((len(qp), R), dtype=torch.int64, device='cuda')
    for lo in range(0, n_sub, 1 << 18):
        block = torch.from_numpy(np.ascontiguousarray(vec[lo:lo + (1 << 18)])).cuda()
        s_all = torch.cat([top_s, q @ block.T], 1)
        i_all = torch.cat([top_i, torch.arange(lo, lo + len(block), device='cuda').expand(len(qp), -1)], 1)
        top_s, idx = s_all.topk(R, dim=1)
        top_i = i_all.gather(1, idx)
    return [[i for _, i in sorted(zip((-top_s[k]).tolist(), top_i[k].tolist()))] for k in range(len(qp))]


def build(out, x_sub, vec_path, n_sub, L, s, sub_ids, qids, q, basis, rels, row_of):
    if (out / 'BUILD.json').exists():
        return
    prepared = out / 'prepared'
    shutil.rmtree(out, ignore_errors=True)
    prepared.mkdir(parents=True)
    m = min(n_sub, 400000 * L // 4096)
    idx = np.sort(np.random.RandomState(s - 1).choice(n_sub, m, False))
    sample = x_sub[idx].astype(np.float16).astype(np.float32)
    sample /= np.linalg.norm(sample, axis=1, keepdims=True)
    pmax = L // SHARES[-1]
    with Gpu():
        t0 = time.time()
        c, obj, splits = kmeans(torch.from_numpy(sample).cuda(), L, seed=s)
        train_s = time.time() - t0
        cunit = c / np.linalg.norm(c, axis=1, keepdims=True)
        cu = torch.from_numpy(cunit).cuda()
        near = np.empty((n_sub, 64), dtype=np.int32)
        for lo in range(0, n_sub, 8192):
            block = torch.from_numpy(x_sub[lo:lo + 8192]).cuda()
            near[lo:lo + len(block)] = torch.topk(block @ cu.T, 64, dim=1).indices.cpu().numpy()
        (torch.from_numpy(c).cuda() @ torch.from_numpy(basis).cuda()).cpu().numpy().tofile(prepared / 'centroids_pca.f32')
        probes = torch.topk(torch.from_numpy(q).cuda() @ cu.T, max(pmax, STRIDE), dim=1).indices.cpu().numpy().astype(np.uint32)
        del cu, block
    del sample
    cap = int(np.ceil(1.5 * n_sub / L))
    strict, fallbacks = strict_cap(x_sub, cunit, near, cap, perm_seed=s - 1)
    strict.astype(np.uint32).tofile(prepared / 'assignment_strict_cap1.5.u32')
    occ = np.bincount(strict, minlength=L)
    stats = dict(N=n_sub, L=L, cap=cap, max=int(occ.max()), mean=float(occ.mean()), empty_cells=int((occ == 0).sum()),
                 spill_fraction=float(np.mean(strict != near[:, 0])), fallback_count=fallbacks)
    del near
    for name in ('queries_pca.f32', 'variance.f32'):
        (prepared / name).symlink_to(PUB / name)
    (prepared / 'vectors_pca.f32').symlink_to(vec_path)

    env = dict(os.environ, LD_LIBRARY_PATH=LIB, COURIER_SAQ_SEED=str(20260915 + s - 1), OMP_NUM_THREADS='4')
    codec = out / 'codec'
    codec.mkdir()
    assert shutil.disk_usage(codec).free > FLOOR, 'free space below 30 GiB'
    prefix = codec / 'strict_cap1.5__saq_b2'
    enc_s, text = run(['taskset', '-c', CPUS, ENCODER, 'encode', prepared, n_sub, 768, L, 'strict_cap1.5', 2, prefix], env)
    assert f'saq_srand_seed {20260915 + s - 1}' in text
    info = json.loads(Path(str(prefix) + '.codec.json').read_text())
    assert info['serialized_all_bytes_equal'] and info['packed_roundtrip_mismatches'] == 0
    assert info['reloaded_estimator_max_error'] <= 1e-5 and info['N'] == n_sub
    nq = len(qids)
    grid = [L // sh for sh in SHARES]
    chunks = []
    for k in range(-(-pmax // STRIDE)):
        d = codec / f'chunk{k}'
        d.mkdir()
        for name in ('centroids_pca.f32', 'queries_pca.f32', 'assignment_strict_cap1.5.u32'):
            (d / name).symlink_to(prepared / name)
        np.ascontiguousarray(probes[:, k * STRIDE:(k + 1) * STRIDE]).tofile(d / 'probes.u32')
        if pmax >= STRIDE:
            run(['taskset', '-c', CPUS, ENCODER, 'search', d, n_sub, 768, L, nq, 'strict_cap1.5', prefix, STRIDE, d / 'out'], env)
            chunks.append(read_hits(d / 'out', nq))
    routed, pool = {}, {}
    for p in grid:
        if p < STRIDE:
            target = codec / 'chunk0' / f'out{p}'
            run(['taskset', '-c', CPUS, ENCODER, 'search', codec / 'chunk0', n_sub, 768, L, nq, 'strict_cap1.5', prefix, p, target], env)
            lists = read_hits(target, nq)
        else:
            lists = [sum((chunks[k][qi] for k in range(p // STRIDE)), []) for qi in range(nq)]
        routed[str(p)] = {qids[qi]: [sub_ids[r] for _, r in sorted(lists[qi])[:R]] for qi in range(nq)}
        pool[str(p)] = float(np.mean([np.isin(strict[[row_of[d] for d in rels[qid] if d in row_of]], probes[qi, :p]).mean()
                                      for qi, qid in enumerate(qids)]))
    shutil.rmtree(codec)
    save(out / 'candidates.json', dict(routed=routed))
    save(out / 'BUILD.json', dict(L=L, s=s, N=n_sub, grid=grid, assignment=stats, kmeans=dict(obj=obj[-1], splits=splits,
                                  train_s=train_s, training_points=m), codec=info, encode_s=enc_s, pool=pool,
                                  finished=time.time()))
    log(phase='built', N=n_sub, L=L, s=s, spill=round(stats['spill_fraction'], 4), fallbacks=fallbacks, encode_s=round(enc_s, 1))


def score(root, results, qids, qtext, qrels):
    cands = {}
    for path in sorted(root.glob('*/s*/*/candidates.json')):
        size, seed, fam = path.parent.parent.parent.name, int(path.parent.parent.name[1:]), path.parent.name
        for p, lists in json.loads(path.read_text())['routed'].items():
            cands[size, seed, fam, int(p)] = lists
    for path in sorted(root.glob('*/s*/EXHAUSTIVE.json')):
        cands[path.parent.parent.name, int(path.parent.name[1:]), 'exhaustive', 0] = json.loads(path.read_text())
    wanted = {d for v in cands.values() for docs in v.values() for d in docs}
    texts = {}
    with (CORPUS / DS / 'docs_ordered.jsonl').open() as f:
        for line in f:
            row = json.loads(line)
            if row['id'] in wanted:
                texts[row['id']] = text_prefix(row['t'])
    assert wanted == texts.keys()
    pairs = sorted({(q, d) for v in cands.values() for q, docs in v.items() for d in docs})

    old = json.loads((QUALITY / DS / 'ettin-reranker-17m-v1/model_metadata.json').read_text())
    keys = ('model', 'revision', 'cached_revision', 'snapshot', 'model_files_sha256', 'dtype', 'max_length',
            'tokenizer_max_length', 'query_sha256', 'prefix_mode', 'special_tokens')
    identity = {k: old[k] for k in keys}
    identity_hash = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    caches = [SEEDS_RUN / 'results/cells' / DS / 'scores.sqlite', QUALITY / DS / 'ettin-reranker-17m-v1/scores.sqlite',
              CAMPAIGN / f'fresh_{DS}' / 'A1/scores.sqlite', CAMPAIGN / f'fresh_{DS}' / 'A2/scores.sqlite',
              RUNS / 'efficient_followup_0917/quality' / DS / 'quality/scores.sqlite',
              RUNS / 'r32_sweep_0922/bitsweep' / DS / 'R32/scores.sqlite']
    caches = [sqlite3.connect(f'file:{p}?mode=ro&immutable=1', uri=True) for p in caches if p.exists()]
    value = {'17m': {}, '150m': {}}
    pending = []
    for q, d in pairs:
        sig = hashlib.sha256((identity_hash + '\0' + qtext[q] + '\0' + texts[d]).encode()).hexdigest()
        hit = next((r[0] for c in caches for r in [c.execute('SELECT value FROM score WHERE signature=?', (sig,)).fetchone()] if r), None)
        if hit is None:
            pending.append((q, d))
        else:
            value['17m'][q, d] = hit
    from sentence_transformers import CrossEncoder
    with Gpu():
        assert 'GPU-' + str(torch.cuda.get_device_properties(0).uuid) == GPU_UUID
        ce = CrossEncoder(identity['snapshot'], device='cuda:0')
        ce.model.eval()
        assert ce.max_length == identity['max_length']
        for lo in range(0, len(pending), 4096):
            batch = pending[lo:lo + 4096]
            value['17m'].update(zip(batch, map(float, ce.predict([(qtext[q], texts[d]) for q, d in batch], batch_size=64,
                                                                 show_progress_bar=False))))
        del ce
        snap = next(iter((HUB / 'models--cross-encoder--ettin-reranker-150m-v1/snapshots').iterdir()))
        ce = CrossEncoder(str(snap), device='cuda:0', max_length=json.loads((SRC / 'PLAN.json').read_text())['scorer']['max_length'])
        ce.model.eval()
        scores = ce.predict([(qtext[q], texts[d]) for q, d in pairs], batch_size=64, show_progress_bar=False)
        value['150m'] = dict(zip(pairs, map(float, scores)))
        del ce
    assert all(np.isfinite(v) for m in value.values() for v in m.values())
    log(phase='scored', pairs=len(pairs), cached17=len(pairs) - len(pending), new17=len(pending))
    rows = []
    for (size, seed, fam, p), lists in sorted(cands.items()):
        row = dict(size=size, s=seed, family=fam, p=p)
        for model in ('17m', '150m'):
            per = [metrics(qrels[q], sorted(lists[q], key=lambda d: (-value[model][q, d], d)), lists[q]) for q in qids]
            row[model] = {k: float(np.mean([m[k] for m in per])) for k in per[0]}
        rows.append(row)
    save(results / 'NSCALE_QUALITY.json', dict(dataset=DS, R=R, pairs=len(pairs), rows=rows))


def main():
    root, results = Path(sys.argv[1]), Path(sys.argv[2])
    results.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    meta = json.loads((PUB / 'prepared.done.json').read_text())
    n = meta['N']
    ids = json.loads((PUB / 'doc_ids.json').read_text())
    qids = json.loads((PUB / 'query_ids.json').read_text())
    rels_all = json.loads((PUB / 'qrels.json').read_text())
    rels = {q: [d for d, g in rels_all[q].items() if g > 0] for q in qids}
    q = np.load(PUB / 'queries.npy')
    qp = np.fromfile(PUB / 'queries_pca.f32', dtype=np.float32).reshape(len(qids), 768)
    basis = np.load(PUB / 'pca.npz')['basis']
    row_full = {d: i for i, d in enumerate(ids)}
    rels = {q: [d for d in v if d in row_full] for q, v in rels.items()}
    rel_ids = {d for v in rels.values() for d in v}
    relevant_rows = np.array(sorted(row_full[d] for d in rel_ids), dtype=np.int64)
    others = np.setdiff1d(np.arange(n), relevant_rows)

    enc = json.loads((ENC / DS / 'COMPLETE.json').read_text())
    x = np.empty((n, 768), dtype=np.float32)
    for index, entry in enumerate(enc['chunks']):
        chunk = np.load(entry['path'], mmap_mode='r')
        lo = index * 25000
        x[lo:lo + len(chunk)] = chunk
        x[lo:lo + len(chunk)] /= np.linalg.norm(x[lo:lo + len(chunk)], axis=1, keepdims=True)
    vp = np.memmap(PUB / 'vectors_pca.f32', dtype=np.float32, mode='r', shape=(n, 768))
    log(phase='loaded', N=n, relevant=len(relevant_rows))

    for s in SEEDS:
        for size, k in SIZES.items():
            top = root / size / f's{s}'
            top.mkdir(parents=True, exist_ok=True)
            if all((top / fam / 'BUILD.json').exists() for fam in FAMILIES) and (top / 'EXHAUSTIVE.json').exists():
                continue
            if k == 1:
                rows, vec_path, x_sub = np.arange(n), PUB / 'vectors_pca.f32', x
            else:
                n_sub = n // k
                pick = np.random.RandomState(100 + s).choice(others, n_sub - len(relevant_rows), replace=False)
                rows = np.sort(np.concatenate([relevant_rows, pick]))
                vec_path = top / 'vectors_pca.f32'
                assert shutil.disk_usage(top).free > FLOOR + len(rows) * 768 * 4
                out = np.memmap(vec_path, dtype=np.float32, mode='w+', shape=(len(rows), 768))
                for lo in range(0, len(rows), 1 << 18):
                    out[lo:lo + (1 << 18)] = vp[rows[lo:lo + (1 << 18)]]
                out.flush()
                del out
                x_sub = x[rows]
            n_sub = len(rows)
            sub_ids = [ids[r] for r in rows]
            row_of = {d: i for i, d in enumerate(sub_ids) if d in rel_ids}
            assert row_of.keys() == rel_ids
            if not (top / 'EXHAUSTIVE.json').exists():
                with Gpu():
                    ex = exhaustive(vec_path, n_sub, qp)
                save(top / 'EXHAUSTIVE.json', {qid: [sub_ids[r] for r in ex[qi]] for qi, qid in enumerate(qids)})
            for fam, l_full in FAMILIES.items():
                build(top / fam, x_sub, vec_path, n_sub, l_full // k, s, sub_ids, qids, q, basis, rels, row_of)
            if k != 1:
                vec_path.unlink()
                del x_sub
            save(top / 'SUBSET.json', dict(N=n_sub, seed=100 + s, relevant=len(relevant_rows),
                                           rows_sha256=hashlib.sha256(rows.astype(np.int64).tobytes()).hexdigest()))
            log(phase='size_done', size=size, s=s, N=n_sub)
    del x
    source = QUALITY / DS
    score(root, results, qids, json.loads((source / 'query_texts.json').read_text()),
          json.loads((source / 'qrels.json').read_text()))
    log(phase='complete')


if __name__ == '__main__':
    main()
