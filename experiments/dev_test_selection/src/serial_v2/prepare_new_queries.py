import argparse
import hashlib
import json
import mmap
import os
from pathlib import Path
import time

from common import save, sha

ROOT = Path('/encore/runs/eval_0916')
PROBES = [1, 4, 16, 32, 64, 100, 128, 256, 512]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('dataset')
    ap.add_argument('query_manifest', type=Path)
    ap.add_argument('output', type=Path)
    args = ap.parse_args()
    import numpy as np
    import torch
    from sentence_transformers import SentenceTransformer

    ds = args.dataset
    source = ROOT / 'quality_campaign_1789487160' / ('fresh_' + ds)
    old = source / 'sweep_prepared'
    fp32 = source / 'fp32_prepared'
    encoded = ROOT / 'encoder_full_run_1789486361' / ds
    spec = json.loads(args.query_manifest.read_text())[ds]
    qids, qtext, qrels = spec['query_ids'], spec['query_texts'], spec['qrels']
    assert len(qids) == len(set(qids)) == 400
    assert set(qids).isdisjoint(json.loads((old / 'query_ids.json').read_text()))
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    original = json.loads((old / 'prepared.done.json').read_text())
    encoder = json.loads((encoded / 'COMPLETE.json').read_text())
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision('highest')
    torch.manual_seed(20260917)
    snapshot = Path(encoder['snapshot'])
    assert sha(snapshot / 'model.safetensors') == encoder['checkpoint_sha256']
    model = SentenceTransformer(str(snapshot), device='cuda:0', trust_remote_code=False)
    model.float().eval()
    assert {p.dtype for p in model.parameters()} == {torch.float32}
    assert model.max_seq_length == 512 and model.prompts['query'] == 'query: '
    old_qids = json.loads((old / 'query_ids.json').read_text())[:20]
    old_text = json.loads((old / 'query_texts.json').read_text())

    def encode(text):
        with torch.inference_mode(), torch.autocast('cuda', enabled=False):
            result = model.encode(text, prompt_name='query', batch_size=64, convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False)
        assert result.dtype == np.float32 and np.isfinite(result).all()
        result /= np.linalg.norm(result, axis=1, keepdims=True)
        return result

    gate_q = encode([old_text[q] for q in old_qids])
    expected = np.load(old / 'queries.npy')[:20]
    error = float(np.max(np.abs(gate_q - expected)))
    assert error < 2e-5, error
    q = encode([qtext[q] for q in qids])
    save(out / 'ENCODER_GATE.json', dict(status='PASS', queries=20, max_abs_error=error, tolerance=2e-5, model_snapshot=str(snapshot), checkpoint_sha256=encoder['checkpoint_sha256'], dtype='torch.float32', tf32=False, autocast=False, max_seq_length=512, scope='Fresh actual FP32 query encoding compared with independently produced original 20 query embeddings'))
    del model
    torch.cuda.empty_cache()
    ids = json.loads((old / 'doc_ids.json').read_text())
    n = len(ids)
    assert n == original['N']
    basis = torch.from_numpy(np.load(fp32 / 'pca.npz')['basis']).cuda()
    new_qt = torch.from_numpy(q).cuda() @ basis
    # The retrieval gate isolates the algorithm from the separately checked encoder batch numerics.
    old_qt = np.fromfile(old / 'queries_pca.f32', np.float32).reshape(400, 768)[:32]
    qt = torch.cat([torch.from_numpy(old_qt).cuda(), new_qt])
    c = np.load(old / 'centroids.npy')
    c /= np.linalg.norm(c, axis=1, keepdims=True)
    new_probes = torch.topk(torch.from_numpy(q).cuda() @ torch.from_numpy(c).cuda().T, 512, dim=1).indices.cpu().numpy().astype(np.uint32)
    old_probes = np.fromfile(old / 'probes.u32', np.uint32).reshape(400, 512)
    route_gate = torch.topk(torch.from_numpy(np.load(old / 'queries.npy')).cuda() @ torch.from_numpy(c).cuda().T, 512, dim=1).indices.cpu().numpy().astype(np.uint32)
    assert np.array_equal(route_gate[:20], old_probes[:20]), 'Cached FP32 query routing differs'
    probes = np.concatenate([old_probes[:32], new_probes])
    x = np.memmap(old / 'vectors_pca.f32', mode='r', dtype=np.float32).reshape(n, 768)
    gpu_x = torch.empty((n, 768), device='cuda', dtype=torch.float32)
    for start in range(0, n, 16384):
        end = min(start + 16384, n)
        gpu_x[start:end] = torch.from_numpy(np.array(x[start:end])).cuda()
        x._mmap.madvise(mmap.MADV_DONTNEED)
    assignments = {policy: np.fromfile(old / f'assignment_{policy}.u32', np.uint32) for policy in ['raw', 'strict_cap1.5']}
    gpu_assignments = {policy: torch.from_numpy(a.astype(np.int64)).cuda() for policy, a in assignments.items()}
    occupancy = {policy: np.bincount(a, minlength=4096) for policy, a in assignments.items()}
    wanted = {d for rel in qrels.values() for d, grade in rel.items() if grade > 0}
    relevant_rows = {d: i for i, d in enumerate(ids) if d in wanted}
    old_configs = json.loads((old / 'exact_candidates.json').read_text())['configs']
    gate_configs = {(v['policy'], v['p']): v for v in old_configs}
    configs = [dict(name=f'{policy}__exact_fp32__p{p}', policy=policy, selector='exact_fp32', p=p, routed={}) for policy in assignments for p in PROBES]
    config_by_key = {(v['policy'], v['p']): v for v in configs}
    dense, pools, gate_mismatches = {}, {policy: {} for policy in assignments}, []
    for qi in list(range(20)) + list(range(32, 432)):
        if qi % 16 == 0:
            batch = qt[qi:qi+16]
            score_batch = torch.empty((len(batch), n), device='cuda', dtype=torch.float32)
            for start in range(0, n, 65536):
                score_batch[:, start:start+65536] = batch @ gpu_x[start:start+65536].T
        scores = score_batch[qi % 16]
        is_gate = qi < 32
        qid = old_qids[qi] if is_gate else qids[qi - 32]
        if not is_gate:
            dense[qid] = [ids[i] for i in torch.topk(scores, 10).indices.cpu().tolist()]
        for policy, assignment in assignments.items():
            ranks = np.full(4096, 4096, dtype=np.int64)
            ranks[probes[qi]] = np.arange(512)
            doc_rank = torch.from_numpy(ranks).cuda()[gpu_assignments[policy]]
            if not is_gate:
                pos = [d for d, grade in qrels[qid].items() if grade > 0]
                rel_cells = assignment[[relevant_rows[d] for d in pos if d in relevant_rows]]
                pools[policy][qid] = {}
            for p in PROBES:
                size = int(occupancy[policy][probes[qi, :p]].sum())
                values, rows = torch.topk(scores.masked_fill(doc_rank >= p, -torch.inf), min(256, size))
                ranked = sorted(zip(values.cpu().tolist(), rows.cpu().tolist()), key=lambda item: (-item[0], item[1]))
                candidate_ids = [ids[i] for _, i in ranked]
                if is_gate:
                    expected_ids = gate_configs[policy, p]['routed'][qid]
                    if candidate_ids != expected_ids:
                        gate_mismatches.append(dict(qid=qid, policy=policy, p=p, overlap=len(set(candidate_ids) & set(expected_ids))))
                else:
                    config_by_key[policy, p]['routed'][qid] = candidate_ids
                    pools[policy][qid][str(p)] = dict(size=size, qrels_recall=float(np.isin(rel_cells, probes[qi, :p]).sum() / len(pos)))
        if qi == 19:
            save(out / 'CANDIDATE_GATE.json', dict(status='PASS' if not gate_mismatches else 'FAIL', queries=20, configurations=18, exact_order_mismatches=gate_mismatches, routing_exact=True, scope='Cached original projected FP32 queries/probes and original 16-query/65536-doc block GEMM isolate retrieval implementation; new400 queries are actually freshly encoded. Encoder checked separately.'))
            assert not gate_mismatches, gate_mismatches[:3]
        if qi % 20 == 0:
            save(out / 'STATUS.json', dict(phase='FP32_candidates', done=max(0, qi - 31), total=400, updated=time.time(), GPU_peak_bytes=torch.cuda.max_memory_allocated()))
    np.save(out / 'queries.npy', q)
    qt[32:].cpu().numpy().tofile(out / 'queries_pca.f32')
    probes[32:].tofile(out / 'probes.u32')
    np.save(out / 'qcells.npy', probes[32:])
    for name in ['doc_ids.json', 'assignment_raw.u32', 'assignment_strict_cap1.5.u32', 'centroids_pca.f32']:
        (out / name).symlink_to(old / name)
    for name, value in [('query_ids', qids), ('query_texts', qtext), ('qrels', qrels), ('exact_top10', dense), ('pool_metrics', pools)]:
        save(out / (name + '.json'), value)
    save(out / 'exact_candidates.json', dict(qids=qids, configs=configs))
    meta = {key: original[key] for key in ['dataset', 'N', 'full_N', 'L', 'D']}
    meta.update(NQ=400, gate=False, probe_stride=512, source_prepared=str(old), source_prepared_sha256=sha(old / 'prepared.done.json'), query_manifest_sha256=sha(args.query_manifest), encoder_checkpoint_sha256=encoder['checkpoint_sha256'], query_dtype='float32', corpus_precision='fresh actual FP32, reused read-only', GPU_peak_bytes=torch.cuda.max_memory_allocated(), status='PASS', finished=time.time())
    save(out / 'prepared.done.json', meta)


if __name__ == '__main__':
    main()
