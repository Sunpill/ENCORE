"""Search one index with the published procedure, nprobe fixed at 2.

The per-query body is native_parallel_worker.py's (the gpu_decode path that produced the published
Climate-FEVER and DBpedia cells and was gated bit-exact against search_native_index.py); the
per-budget scoring is merge_native_shards.py's. Both are imported or copied verbatim. The full
MaxSim pool stays at 16384*nprobe candidates as published, so the GEMM batch shapes are unchanged.
No trace files are written; per-query metrics and top-10 lists are kept.
"""
import argparse
import gc
import importlib.util
import json
from pathlib import Path
import resource
import sys
import time

import numpy as np

from cx_common import PUB, assert_floor, gpu_placement, read, save, sha


def load_original():
    sys.path.insert(0, str(PUB))
    spec = importlib.util.spec_from_file_location('original_search', PUB / 'search_native_index.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--index', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--bits', type=int, nargs='+', default=[1, 2])
    p.add_argument('--probe', type=int, default=2)
    p.add_argument('--matched-candidates', type=int, nargs='+', default=[256, 1024])
    p.add_argument('--limit-queries', type=int)
    p.add_argument('--compare', type=Path, help='published RESULTS.json to compare against')
    args = p.parse_args()
    import torch
    # three memory maps per chunk stay open; the default soft limit of 1024 is too small
    resource.setrlimit(resource.RLIMIT_NOFILE, (65536, resource.getrlimit(resource.RLIMIT_NOFILE)[1]))
    original = load_original()
    from fast_index import build_fast_index, maxsim
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    assert_floor()
    args.out.mkdir(parents=True, exist_ok=True)
    started = time.time()
    probe = args.probe
    queries = np.load(args.index / 'query_vectors.npy')
    qids = read(args.index / 'query_ids.json')
    qrels = read(args.index / 'qrels.json')
    inputs = read(args.index / 'INPUTS.json')
    if args.limit_queries:
        qids, queries = qids[:args.limit_queries], queries[:args.limit_queries]
    candidates = sorted(set(args.matched_candidates + [4096 * probe, 16384 * probe]))
    results, placed = {}, False
    for bits in args.bits:
        partial_path = args.out / f'PARTIAL_b{bits}.json'
        if partial_path.exists():
            results.update(read(partial_path))
            continue
        index = build_fast_index(original, args.index, bits, mode='gpu_decode')
        if not placed:
            gpu_placement(args.out, 'search')
            placed = True
        centroid_gpu = torch.as_tensor(index.codec['centroids'], device='cuda:0')
        cells_all = []
        for query in queries:
            scores = torch.as_tensor(query, device='cuda:0') @ centroid_gpu.T
            cells_all.append(torch.argsort(scores, dim=1, descending=True, stable=True)[:, :4].cpu().numpy())
        cells_all = np.array(cells_all)
        del centroid_gpu, scores
        docs = index.doc_ids
        block = {f'b{bits}_p{probe}_r{count}': dict(bits=bits, nprobe=probe, ncandidate=count, per_query={})
                 for count in candidates}
        for qi, qid in enumerate(qids):
            t0 = time.time()
            query = queries[qi]
            per_token_cells = cells_all[qi][:, :probe]
            cells = np.unique(per_token_cells)
            tokens = np.sort(np.concatenate([index.order[index.cell_offsets[c]:index.cell_offsets[c + 1]] for c in cells]))
            pids = np.unique(index.token_pids(tokens))
            partial = maxsim(index, query, tokens, pids, bits)
            chosen = pids[np.argsort(-partial, kind='stable')[:16384 * probe]]
            full_pids = np.sort(chosen)
            full_tokens = index.document_tokens(full_pids)
            full_scores = maxsim(index, query, full_tokens, full_pids, bits)
            positive = {d for d, value in qrels[qid].items() if value > 0}
            for count in candidates:
                prefix = chosen[:count]
                selected = np.sort(prefix)
                values = full_scores[np.searchsorted(full_pids, selected)]
                ranking = selected[np.argsort(-values, kind='stable')]
                ranked_ids = [docs[row] for row in ranking]
                candidate_ids = {docs[row] for row in prefix}
                oracle = sorted(candidate_ids, key=lambda d: (-qrels[qid].get(d, 0), d))
                record = dict(**original.metrics(qrels[qid], ranked_ids),
                              candidate_recall=len(candidate_ids & positive) / len(positive) if positive else 0.,
                              candidate_hit=float(bool(candidate_ids & positive)),
                              oracle_ndcg_at10=original.metrics(qrels[qid], oracle)['ndcg_at10'],
                              actual_candidates=len(prefix), top10=ranked_ids[:10], selected_cells=len(cells),
                              selected_tokens=len(tokens), pool_documents=len(pids))
                block[f'b{bits}_p{probe}_r{count}']['per_query'][qid] = record
            if (qi + 1) % 50 == 0 or qi + 1 == len(qids):
                print(json.dumps(dict(phase='search', bits=bits, nprobe=probe, completed_queries=qi + 1,
                                      total_queries=len(qids), seconds=round(time.time() - t0, 3),
                                      elapsed_s=round(time.time() - started, 1))), flush=True)
        for result in block.values():
            assert list(result['per_query']) == qids
            first = next(iter(result['per_query'].values()))
            result['means'] = {key: float(np.mean([row[key] for row in result['per_query'].values()]))
                               for key in first if key != 'top10'}
        save(partial_path, block)
        results.update(block)
        del index, cells_all
        gc.collect()
        torch.cuda.empty_cache()
    save(args.out / 'RESULTS.json', dict(dataset=inputs['dataset'], query_ids=qids, query_count=len(qids),
         index=str(args.index), codec_sha256=sha(args.index / 'codec.npz'),
         query_sha256=sha(args.index / 'query_vectors.npy'), configs=results,
         interpretation='Native ColBERTv2 residual 1/2-bit original partial-MaxSim candidate generation and '
                        'full candidate MaxSim, nprobe 2 only. Quality-only.'))
    summary = dict(index=str(args.index), dataset=inputs['dataset'], elapsed_s=time.time() - started,
                   means={k: dict(ndcg_at10=100 * v['means']['ndcg_at10'], mrr_at10=100 * v['means']['mrr_at10'],
                                  candidate_recall=100 * v['means']['candidate_recall'])
                          for k, v in results.items()})
    if args.compare:
        theirs = read(args.compare)
        assert theirs['query_ids'][:len(qids)] == qids
        comparison = {}
        for key, mine in results.items():
            old = theirs['configs'][key]
            fields = ['ndcg_at10', 'mrr_at10', 'recall_at10', 'candidate_recall', 'top10', 'actual_candidates',
                      'selected_cells', 'selected_tokens', 'pool_documents']
            different = {f: sum(mine['per_query'][q][f] != old['per_query'][q][f] for q in qids) for f in fields}
            comparison[key] = dict(queries_different=different,
                                   all_equal=not any(different.values()),
                                   mine_ndcg=100 * mine['means']['ndcg_at10'],
                                   published_ndcg=100 * float(np.mean([old['per_query'][q]['ndcg_at10'] for q in qids])),
                                   mine_mrr=100 * mine['means']['mrr_at10'],
                                   published_mrr=100 * float(np.mean([old['per_query'][q]['mrr_at10'] for q in qids])))
        summary['comparison'] = comparison
        summary['compared_with'] = str(args.compare)
    save(args.out / 'SUMMARY.json', summary)
    save(args.out / 'SEARCH_COMPLETE.json', dict(configurations=len(results), query_count=len(qids),
         results_sha256=sha(args.out / 'RESULTS.json'), finished=time.time()))
    print(json.dumps(summary, indent=1), flush=True)


if __name__ == '__main__':
    main()
