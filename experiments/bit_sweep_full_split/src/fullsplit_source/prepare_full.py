"""Full-split preparation for COURIER quality evaluation.

Reuses the corpus-side artifacts of the 2026-09-16 fresh FP32 campaign (document embeddings,
PCA rotation, centroids, capacity-bounded assignment, SAQ codecs) and extends only the query
side to the complete evaluation split. Nothing corpus-side is recomputed or re-encoded.

Outputs a prepared directory that the campaign's own `search` binary and our score_full.py read.
"""
import argparse, csv, hashlib, json, os, time
from pathlib import Path

DATA = Path('/encore/base/encbench/data')
CAMPAIGN = Path('/encore/runs/eval_0916/quality_campaign_1789487160')
QUALITY400 = Path('/encore/runs/campaign_0915/quality')
SNAPSHOT = Path('/encore/base/hf_cache/hub/models--lightonai--DenseOn/snapshots/cb9947ebccb33862d24e3c7ca2edb25e51acd887')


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


def full_split(dataset):
    queries = {}
    with (DATA / dataset / 'queries.jsonl').open(encoding='utf-8') as f:
        for line in f:
            o = json.loads(line)
            queries[o.get('_id', o.get('id'))] = o.get('text', o.get('t'))
    rels = {}
    for name in sorted(os.listdir(DATA / dataset)):
        if not name.startswith('qrels'):
            continue
        with (DATA / dataset / name).open(encoding='utf-8') as f:
            reader = csv.reader(f, delimiter='\t')
            next(reader)
            for row in reader:
                if len(row) < 3:
                    continue
                grade = float(row[2])
                if grade > 0:
                    rels.setdefault(row[0], {})[row[1]] = grade
    qids = sorted(set(queries) & set(rels))
    return qids, {q: queries[q] for q in qids}, {q: rels[q] for q in qids}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('dataset')
    ap.add_argument('p', type=int)
    ap.add_argument('output', type=Path)
    args = ap.parse_args()
    import numpy as np
    import torch
    from sentence_transformers import SentenceTransformer

    started = time.time()
    source = CAMPAIGN / ('fresh_' + args.dataset) / 'fp32_prepared'
    meta = json.loads((source / 'prepared.done.json').read_text())
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision('highest')

    def checkpoint(phase, **extra):
        save(args.output / 'STATUS.json', dict(phase=phase, pid=os.getpid(), updated=time.time(), **extra))
        print(json.dumps(dict(phase=phase, **extra)), flush=True)

    qids, qtext, qrels = full_split(args.dataset)
    # The saved 400-query artifacts must be exactly the floor-stride subsample of this split.
    old_ids = json.loads((QUALITY400 / args.dataset / 'query_ids.json').read_text())
    stride = [qids[int(i * len(qids) / 400)] for i in range(400)]
    assert stride == old_ids, 'floor-stride subsample does not reproduce the saved 400 ids'
    old_rels = json.loads((QUALITY400 / args.dataset / 'qrels.json').read_text())
    for q in old_ids:
        mine = {d: g for d, g in qrels[q].items()}
        theirs = {d: g for d, g in old_rels[q].items() if g > 0}
        assert mine == theirs, ('qrels mismatch', q)
    checkpoint('split_verified', NQ=len(qids), subsample_matches=True)

    ids = json.loads((source / 'doc_ids.json').read_text())
    count = meta['N']
    assert len(ids) == count

    checkpoint('encode_queries', NQ=len(qids))
    model = SentenceTransformer(str(SNAPSHOT), device='cuda:0', trust_remote_code=False)
    model.float().eval()
    assert {p.dtype for p in model.parameters()} == {torch.float32}
    assert model.max_seq_length == 512 and model.prompts['query'] == 'query: '
    with torch.inference_mode(), torch.autocast('cuda', enabled=False):
        q = model.encode([qtext[x] for x in qids], prompt_name='query', batch_size=64,
                         convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False)
    assert q.dtype == np.float32 and q.shape == (len(qids), 768)
    assert np.isfinite(q).all() and np.max(np.abs(np.linalg.norm(q, axis=1) - 1)) < 1e-5
    # The 400 previously encoded queries must reproduce to encoder noise.
    old_q = np.load(source / 'queries.npy')
    index = {x: i for i, x in enumerate(qids)}
    delta = float(np.max(np.abs(q[[index[x] for x in old_ids]] - old_q)))
    assert delta < 1e-4, delta
    del model
    torch.cuda.empty_cache()

    basis = np.load(source / 'pca.npz')['basis'].astype(np.float32)
    qpca = (torch.from_numpy(q).cuda() @ torch.from_numpy(basis).cuda()).cpu().numpy()
    qpca.tofile(args.output / 'queries_pca.f32')
    np.save(args.output / 'queries.npy', q)
    centroids = np.load(source / 'centroids.npy').astype(np.float32)
    unit = centroids / np.linalg.norm(centroids, axis=1, keepdims=True)
    probes = torch.topk(torch.from_numpy(q).cuda() @ torch.from_numpy(unit).cuda().T, 512, dim=1).indices
    probes = probes.cpu().numpy().astype(np.uint32)
    probes.tofile(args.output / 'probes.u32')
    np.save(args.output / 'qcells.npy', probes)
    checkpoint('queries_encoded', max_abs_difference_on_shared_400=delta)

    for name in ['assignment_strict_cap1.5.u32', 'assignment_strict_cap1.5.npy', 'centroids_pca.f32',
                 'centroids.npy', 'pca.npz', 'variance.f32', 'doc_ids.json', 'vectors_pca.f32',
                 'member_order_strict_cap1.5.npy', 'member_boundaries_strict_cap1.5.npy']:
        (args.output / name).symlink_to(source / name)
    for name, value in [('query_ids', qids), ('query_texts', qtext), ('qrels', qrels)]:
        save(args.output / (name + '.json'), value)

    assignment = np.fromfile(source / 'assignment_strict_cap1.5.u32', dtype=np.uint32)
    order = np.load(source / 'member_order_strict_cap1.5.npy')
    bounds = np.load(source / 'member_boundaries_strict_cap1.5.npy')
    assert len(assignment) == count and len(order) == count

    checkpoint('load_vectors', bytes=(source / 'vectors_pca.f32').stat().st_size)
    x = np.fromfile(source / 'vectors_pca.f32', dtype=np.float32).reshape(-1, 768)
    assert x.shape[0] == count

    nq = len(qids)
    qt = torch.from_numpy(qpca).cuda()
    best_scores = torch.full((nq, 10), -float('inf'), device='cuda')
    best_rows = torch.zeros((nq, 10), dtype=torch.int64, device='cuda')
    keep = min(256, count)
    pool_scores = torch.full((nq, keep), -float('inf'), device='cuda')
    pool_rows = torch.full((nq, keep), -1, dtype=torch.int64, device='cuda')
    probers = [[] for _ in range(4096)]
    for qi in range(nq):
        for cell in probes[qi, :args.p]:
            probers[int(cell)].append(qi)
    pool_size = np.zeros(nq, dtype=np.int64)

    checkpoint('cluster_major_scan', clusters=4096)
    for cell in range(4096):
        rows = order[bounds[cell]:bounds[cell + 1]]
        if not len(rows):
            continue
        block = torch.from_numpy(x[rows]).cuda()
        scores = qt @ block.T
        rows_gpu = torch.from_numpy(rows.astype(np.int64)).cuda()
        take = min(10, len(rows))
        values, local = torch.topk(scores, take, dim=1)
        merged_scores = torch.cat([best_scores, values], dim=1)
        merged_rows = torch.cat([best_rows, rows_gpu[local]], dim=1)
        best_scores, keep_index = torch.topk(merged_scores, 10, dim=1)
        best_rows = torch.gather(merged_rows, 1, keep_index)
        selected = probers[cell]
        if selected:
            sel = torch.tensor(selected, dtype=torch.int64, device='cuda')
            take = min(keep, len(rows))
            values, local = torch.topk(scores[sel], take, dim=1)
            merged_scores = torch.cat([pool_scores[sel], values], dim=1)
            merged_rows = torch.cat([pool_rows[sel], rows_gpu[local]], dim=1)
            values, keep_index = torch.topk(merged_scores, keep, dim=1)
            pool_scores[sel] = values
            pool_rows[sel] = torch.gather(merged_rows, 1, keep_index)
            pool_size[selected] += len(rows)
        if cell % 256 == 0:
            checkpoint('cluster_major_scan', done=cell)
    del x

    exact10 = {qid: [ids[r] for r in rows] for qid, rows in zip(qids, best_rows.cpu().tolist())}
    save(args.output / 'exact_top10.json', exact10)

    row_for = {}
    positives = {d for r in qrels.values() for d in r}
    for row, d in enumerate(ids):
        if d in positives:
            row_for[d] = row
    pools = {'strict_cap1.5': {}}
    for qi, qid in enumerate(qids):
        cells = probes[qi, :args.p]
        rel_rows = [row_for[d] for d in qrels[qid] if d in row_for]
        recall = float(np.isin(assignment[rel_rows], cells).sum() / len(qrels[qid])) if rel_rows else 0.0
        pools['strict_cap1.5'][qid] = {str(args.p): dict(size=int(pool_size[qi]), qrels_recall=recall)}
    save(args.output / 'pool_metrics.json', pools)

    routed = {}
    scores_cpu = pool_scores.cpu().numpy()
    rows_cpu = pool_rows.cpu().numpy()
    for qi, qid in enumerate(qids):
        valid = rows_cpu[qi] >= 0
        pairs = sorted(zip(scores_cpu[qi][valid].tolist(), rows_cpu[qi][valid].tolist()), key=lambda v: (-v[0], v[1]))
        assert len(pairs) == min(keep, int(pool_size[qi]))
        routed[qid] = [ids[row] for _, row in pairs]
    config = dict(name='strict_cap1.5__exact_fp32__p%d' % args.p, policy='strict_cap1.5',
                  selector='exact_fp32', p=args.p, routed=routed)
    save(args.output / 'exact_candidates.json', dict(qids=qids, configs=[config]))

    manifest = dict(dataset=args.dataset, gate=False, N=count, full_N=meta['full_N'], L=4096, D=768, NQ=nq,
                    p=args.p, probe_stride=512, policy='strict_cap1.5',
                    source_prepared=str(source), source_prepared_sha256=sha(source / 'prepared.done.json'),
                    snapshot=str(SNAPSHOT), checkpoint_sha256=sha(SNAPSHOT / 'model.safetensors'),
                    query_scope='complete evaluation split (queries with at least one positive judgement)',
                    subsample_reproduced=True, max_abs_query_difference_on_shared_400=delta,
                    script_sha256=sha(__file__), started=started, finished=time.time())
    manifest['artifacts'] = {p.name: dict(bytes=p.stat().st_size, sha256=sha(p))
                             for p in sorted(args.output.iterdir()) if p.is_file() and not p.is_symlink()
                             and p.name not in ('STATUS.json',)}
    save(args.output / 'prepared.done.json', manifest)
    checkpoint('complete', NQ=nq, p=args.p)


if __name__ == '__main__':
    main()
