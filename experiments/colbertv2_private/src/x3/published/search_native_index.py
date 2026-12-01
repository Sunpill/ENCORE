import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from native_common import decompress, metrics, save, sha, status


class Index:
    def __init__(self, path):
        self.path = Path(path)
        self.chunks = json.loads((self.path / 'chunks_manifest.json').read_text())
        assert (self.path / 'ENCODE_COMPLETE.json').is_file()
        self.codec = dict(np.load(self.path / 'codec.npz'))
        self.token_starts = np.array([c['first_token'] for c in self.chunks] +
                                    [sum(c['tokens'] for c in self.chunks)], np.int64)
        self.codes, self.residuals = [], {1: [], 2: []}
        lengths, self.doc_ids = [], []
        for c in self.chunks:
            chunk = self.path / 'chunks' / f'{c["chunk"]:06d}'
            self.codes.append(np.memmap(chunk / 'codes.u32', dtype='<u4', mode='r'))
            for bits in (1, 2):
                self.residuals[bits].append(np.memmap(chunk / f'residual_b{bits}.u8', mode='r',
                                                      dtype=np.uint8, shape=(c['tokens'], 16 * bits)))
            lengths.append(np.load(chunk / 'doclens.npy'))
            self.doc_ids.extend(json.loads((chunk / 'doc_ids.json').read_text()))
        self.lengths = np.concatenate(lengths)
        assert len(self.doc_ids) == len(self.lengths) == len(set(self.doc_ids))
        assert self.doc_ids == sorted(self.doc_ids)
        self.offsets = np.concatenate(([0], np.cumsum(self.lengths, dtype=np.int64)))
        assert self.offsets[-1] == self.token_starts[-1]

    def invert(self):
        complete = self.path / 'INVERT_COMPLETE.json'
        if not complete.exists():
            status(self.path, 'invert_index', tokens=int(self.offsets[-1]))
            codes = np.concatenate(self.codes)
            order = np.argsort(codes, kind='stable').astype('<u8')
            order.tofile(self.path / 'inverted_token_ids.u64')
            counts = np.bincount(codes.astype(np.int64), minlength=len(self.codec['centroids']))
            np.save(self.path / 'inverted_offsets.npy', np.concatenate(([0], np.cumsum(counts))))
            np.save(self.path / 'document_offsets.npy', self.offsets)
            save(self.path / 'doc_ids.json', self.doc_ids)
            save(complete, dict(tokens=len(codes), documents=len(self.doc_ids),
                 cells=len(counts), max_cell_tokens=int(counts.max()), max_doc_tokens=int(self.lengths.max()),
                 files={name: dict(bytes=(self.path / name).stat().st_size, sha256=sha(self.path / name))
                        for name in ['inverted_token_ids.u64', 'inverted_offsets.npy', 'document_offsets.npy', 'doc_ids.json']}))
        self.order = np.memmap(self.path / 'inverted_token_ids.u64', dtype='<u8', mode='r')
        self.cell_offsets = np.load(self.path / 'inverted_offsets.npy')

    def fetch(self, token_ids, bits):
        token_ids = np.asarray(token_ids, np.int64)
        chunk_ids = np.searchsorted(self.token_starts[1:], token_ids, side='right')
        codes = np.empty(len(token_ids), np.uint32)
        residuals = np.empty((len(token_ids), 16 * bits), np.uint8)
        for c in np.unique(chunk_ids):
            mask = chunk_ids == c
            local = token_ids[mask] - self.token_starts[c]
            codes[mask] = self.codes[c][local]
            residuals[mask] = self.residuals[bits][c][local]
        return decompress(codes, residuals, self.codec['centroids'], self.codec[f'weights_b{bits}'], bits)

    def token_pids(self, token_ids):
        return np.searchsorted(self.offsets[1:], token_ids, side='right')

    def document_tokens(self, pids):
        if not len(pids):
            return np.empty(0, np.int64)
        return np.concatenate([np.arange(self.offsets[p], self.offsets[p + 1], dtype=np.int64) for p in pids])


def maxsim(index, query, tokens, pids, bits):
    device = 'cuda:0'
    query_gpu = torch.as_tensor(query, device=device, dtype=torch.float32)
    scores = torch.full((len(pids), len(query)), -torch.inf, device=device)
    for start in range(0, len(tokens), 32768):
        subset = tokens[start:start + 32768]
        token_pids = index.token_pids(subset)
        local_pids = np.searchsorted(pids, token_pids)
        assert np.array_equal(pids[local_pids], token_pids)
        embeddings = torch.as_tensor(index.fetch(subset, bits), device=device)
        similarities = embeddings @ query_gpu.T
        target = torch.as_tensor(local_pids, device=device)[:, None].expand(-1, len(query))
        scores.scatter_reduce_(0, target, similarities, reduce='amax', include_self=True)
    reduced = scores.sum(1).cpu().numpy()
    assert np.isfinite(reduced).all()
    return reduced


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--index', required=True, type=Path)
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--probes', nargs='+', type=int, default=[1, 2, 4])
    p.add_argument('--matched-candidates', nargs='+', type=int, default=[256, 1024])
    p.add_argument('--bits', nargs='+', type=int, default=[1, 2])
    p.add_argument('--limit-queries', type=int)
    p.add_argument('--gpu-memory-fraction', type=float, default=.20)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--min-free-gib', type=int, default=30)
    args = p.parse_args()
    import shutil
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.cuda.set_per_process_memory_fraction(args.gpu_memory_fraction)
    args.output.mkdir(parents=True, exist_ok=args.resume)
    (args.output / 'traces').mkdir(exist_ok=args.resume)
    index = Index(args.index)
    index.invert()
    queries = np.load(args.index / 'query_vectors.npy')
    qids = json.loads((args.index / 'query_ids.json').read_text())
    qrels = json.loads((args.index / 'qrels.json').read_text())
    if args.limit_queries:
        qids, queries = qids[:args.limit_queries], queries[:args.limit_queries]
    inputs = json.loads((args.index / 'INPUTS.json').read_text())
    identity = dict(index=str(args.index),
         input_sha256=sha(args.index / 'INPUTS.json'), codec_sha256=sha(args.index / 'codec.npz'),
         query_sha256=sha(args.index / 'query_vectors.npy'), model=inputs['model'],
         source_sha256=sha(__file__), protocol='ColBERTv2 section 3.5, no PLAID pruning',
         numerical='cosine and MaxSim float32, fp16 encoded document input and codec centers/weights',
         candidate_policy='all union-selected tokens scored against every query vector; absent contribution -inf',
         tie_break='ascending original document ID', query_ids=qids,
         probes=args.probes, bits=args.bits, matched_candidates=args.matched_candidates)
    if (args.output / 'SEARCH_INPUTS.json').exists():
        assert json.loads((args.output / 'SEARCH_INPUTS.json').read_text()) == identity
    else:
        save(args.output / 'SEARCH_INPUTS.json', identity)
    centroid_gpu = torch.as_tensor(index.codec['centroids'], device='cuda:0')
    probe_cells = []
    for query in queries:
        scores = torch.as_tensor(query, device='cuda:0') @ centroid_gpu.T
        chosen_cells = torch.argsort(scores, dim=1, descending=True, stable=True)[:, :max(args.probes)]
        probe_cells.append(chosen_cells.cpu().numpy())
    np.save(args.output / 'all_query_probe_cells.npy', np.array(probe_cells))
    results = {}
    for bits in args.bits:
        for probe in args.probes:
            candidates = sorted(set(args.matched_candidates + [4096 * probe, 16384 * probe]))
            for count in candidates:
                results[f'b{bits}_p{probe}_r{count}'] = dict(bits=bits, nprobe=probe, ncandidate=count, per_query={})
            for qi, (qid, query) in enumerate(zip(qids, queries)):
                if shutil.disk_usage(args.output).free < args.min_free_gib * (1 << 30):
                    raise RuntimeError('free disk below declared reserve')
                started = time.time()
                per_token_cells = probe_cells[qi][:, :probe]
                cells = np.unique(per_token_cells)
                trace_path = args.output / 'traces' / f'b{bits}_p{probe}_q{qi:04d}.npz'
                if trace_path.exists():
                    trace = np.load(trace_path)
                    assert np.array_equal(trace['per_token_cells'], per_token_cells)
                    tokens, pids = trace['tokens'], trace['pool_pids']
                    chosen = trace['candidate_order']
                    full_pids, full_scores = trace['full_pids'], trace['full_scores']
                else:
                    tokens = np.sort(np.concatenate([index.order[index.cell_offsets[c]:index.cell_offsets[c + 1]] for c in cells]))
                    pids = np.unique(index.token_pids(tokens))
                    partial = maxsim(index, query, tokens, pids, bits)
                    order = np.argsort(-partial, kind='stable')
                    chosen = pids[order[:max(candidates)]]
                    full_pids = np.sort(chosen)
                    full_tokens = index.document_tokens(full_pids)
                    full_scores = maxsim(index, query, full_tokens, full_pids, bits)
                    np.savez_compressed(trace_path, per_token_cells=per_token_cells, cells=cells, tokens=tokens,
                                        pool_pids=pids, partial_scores=partial, candidate_order=chosen,
                                        full_pids=full_pids, full_scores=full_scores)
                for count in candidates:
                    prefix = chosen[:count]
                    selected = np.sort(prefix)
                    values = full_scores[np.searchsorted(full_pids, selected)]
                    ranking = selected[np.argsort(-values, kind='stable')]
                    ranked_ids = [index.doc_ids[r] for r in ranking]
                    candidate_ids = {index.doc_ids[r] for r in prefix}
                    positive = {d for d, value in qrels[qid].items() if value > 0}
                    oracle = sorted(candidate_ids, key=lambda d: (-qrels[qid].get(d, 0), d))
                    record = dict(**metrics(qrels[qid], ranked_ids),
                         candidate_recall=len(candidate_ids & positive) / len(positive) if positive else 0.,
                         candidate_hit=float(bool(candidate_ids & positive)),
                         oracle_ndcg_at10=metrics(qrels[qid], oracle)['ndcg_at10'],
                         actual_candidates=len(prefix), top10=ranked_ids[:10],
                         selected_cells=len(cells), selected_tokens=len(tokens), pool_documents=len(pids))
                    results[f'b{bits}_p{probe}_r{count}']['per_query'][qid] = record
                if (qi + 1) % 16 == 0 or qi + 1 == len(qids):
                    save(args.output / 'PARTIAL_RESULTS.json', results)
                status(args.output, 'search', bits=bits, nprobe=probe, completed_queries=qi + 1,
                       total_queries=len(qids), seconds=time.time() - started)
    for result in results.values():
        first = next(iter(result['per_query'].values()))
        result['means'] = {k: float(np.mean([v[k] for v in result['per_query'].values()]))
                           for k in first if k != 'top10'}
    save(args.output / 'RESULTS.json', dict(dataset=inputs['dataset'], query_ids=qids,
         query_count=len(qids), index_documents=len(index.doc_ids), configs=results,
         interpretation='Native ColBERTv2 residual 1/2-bit original partial-MaxSim candidate generation and full candidate MaxSim. Quality-only; PIR transport measured separately.'))
    save(args.output / 'SEARCH_COMPLETE.json', dict(configurations=len(results), query_count=len(qids),
         results_sha256=sha(args.output / 'RESULTS.json'), finished=time.time()))
    status(args.output, 'search_complete', configurations=len(results))


if __name__ == '__main__':
    main()
