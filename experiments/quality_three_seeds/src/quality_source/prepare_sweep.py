import argparse
import json
from pathlib import Path
import time
from common import HERE, POLICIES, save, sha, source_identity


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('source',type=Path)
    ap.add_argument('output',type=Path)
    args = ap.parse_args()
    import numpy as np
    import torch
    meta = json.loads((args.source/'prepared.done.json').read_text())
    args.output.mkdir(exist_ok=False,parents=True)
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    grid = json.loads((HERE/'PLAN.json').read_text())['probes']
    # Large source arrays are immutable; symlinks avoid copying multi-GB inputs.
    excluded = {'prepared.done.json','run_identity.json','qcells.npy','probes.u32','pool_metrics.json','exact_candidates.json','exact_top10.json'}
    for path in args.source.iterdir():
        if path.is_file() and path.name not in excluded and path.name in meta['artifacts']:
            assert sha(path)==meta['artifacts'][path.name]['sha256'],path
            (args.output/path.name).symlink_to(path)
    qids = json.loads((args.source/'query_ids.json').read_text())
    ids = json.loads((args.source/'doc_ids.json').read_text())
    rels = json.loads((args.source/'qrels.json').read_text())
    q = np.load(args.source/'queries.npy')
    c = np.load(args.source/'centroids.npy')
    c /= np.linalg.norm(c,axis=1,keepdims=True)
    probes = torch.topk(torch.from_numpy(q).cuda() @ torch.from_numpy(c).cuda().T,512,dim=1).indices.cpu().numpy().astype(np.uint32)
    probes.tofile(args.output/'probes.u32')
    np.save(args.output/'qcells.npy',probes)
    x = np.memmap(args.source/'vectors_pca.f32',mode='r',dtype=np.float32).reshape(-1,768)
    qt = torch.from_numpy(np.fromfile(args.source/'queries_pca.f32',dtype=np.float32).reshape(-1,768)).cuda()
    assert x.shape[0]==len(ids) and qt.shape[0]==len(qids)
    assignments = {policy:np.fromfile(args.source/f'assignment_{policy}.u32',dtype=np.uint32) for policy in POLICIES}
    gpu_assign = {policy:torch.from_numpy(value.astype(np.int64)).cuda() for policy,value in assignments.items()}
    occ = {policy:np.bincount(value,minlength=4096) for policy,value in assignments.items()}
    relevant = {d for r in rels.values() for d,g in r.items() if g>0}
    row_for = {d:row for row,d in enumerate(ids) if d in relevant}
    pools = {policy:{} for policy in POLICIES}
    configs = [dict(name=f'{policy}__exact_fp32__p{p}',policy=policy,selector='exact_fp32',p=p,routed={}) for policy in POLICIES for p in grid]
    by_key = {(c['policy'],c['p']):c for c in configs}
    exact10, timings = {}, []
    for qi,qid in enumerate(qids):
        if qi%16==0:
            batch=qt[qi:qi+16]
            score_batch=torch.empty((len(batch),len(ids)),device='cuda',dtype=torch.float32)
            for start in range(0,len(ids),65536):
                block=torch.from_numpy(np.array(x[start:start+65536])).cuda()
                score_batch[:,start:start+len(block)]=batch @ block.T
        scores = score_batch[qi%16]
        dense = torch.topk(scores,10).indices.cpu().tolist()
        exact10[qid] = [ids[row] for row in dense]
        for policy in POLICIES:
            ranks = np.full(4096,4096,dtype=np.int64)
            ranks[probes[qi]] = np.arange(512)
            doc_rank = torch.from_numpy(ranks).cuda()[gpu_assign[policy]]
            positive = [d for d,g in rels[qid].items() if g>0]
            rel_cells = assignments[policy][[row_for[d] for d in positive if d in row_for]]
            pools[policy][qid] = {}
            for p in grid:
                pool_size = int(occ[policy][probes[qi,:p]].sum())
                torch.cuda.synchronize(); started=time.perf_counter()
                masked = scores.masked_fill(doc_rank>=p,-torch.inf)
                values,rows = torch.topk(masked,min(256,pool_size))
                torch.cuda.synchronize(); elapsed=time.perf_counter()-started
                ranked = sorted(zip(values.cpu().tolist(),rows.cpu().tolist()),key=lambda v:(-v[0],v[1]))
                assert all(np.isfinite(v) for v,_ in ranked)
                by_key[policy,p]['routed'][qid] = [ids[row] for _,row in ranked]
                pools[policy][qid][str(p)] = dict(size=pool_size,qrels_recall=float(np.isin(rel_cells,probes[qi,:p]).sum()/len(positive)))
                timings.append(dict(query_row=qi,policy=policy,p=p,selection_seconds=elapsed,scope='GPU masked top-k only; full-vector dot products shared across all p; not protocol latency'))
        if qi%20==0:
            save(args.output/'STATUS.json',dict(phase='exact_probe_sweep',done=qi+1,NQ=len(qids),updated=time.time()))
    save(args.output/'exact_top10.json',exact10)
    old10 = json.loads((args.source/'exact_top10.json').read_text())
    agreement = sum(set(old10[q])==set(exact10[q]) for q in qids)
    save(args.output/'pool_metrics.json',pools)
    save(args.output/'exact_candidates.json',dict(qids=qids,configs=configs))
    save(args.output/'exact_selection_timing.json',timings)
    result = {k:meta[k] for k in ['dataset','N','full_N','NQ','D','L','gate']}
    result.update(source_prepared=str(args.source),source_prepared_sha256=sha(args.source/'prepared.done.json'),
                  source_identity=source_identity(),probe_stride=512,exact_reference='FP32 exhaustive cosine on common PCA rotation',
                  exact_top10_set_agreement_with_unrotated_reference=agreement,finished=time.time())
    result['artifacts'] = {p.name:dict(bytes=p.stat().st_size,sha256=sha(p)) for p in args.output.iterdir() if p.is_file() and p.name!='STATUS.json'}
    save(args.output/'prepared.done.json',result)


if __name__=='__main__':
    main()
