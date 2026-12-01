import argparse
import gc
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sys
import time
import traceback

import numpy as np
import torch

from fast_index import build_fast_index, maxsim


def load_original(source):
    sys.path.insert(0, str(source))
    spec = importlib.util.spec_from_file_location('original_search', source / 'search_native_index.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run(args):
    plan = json.loads(args.plan.read_text())
    root = Path(plan['run_root'])
    original = load_original(Path(plan['original_source']) / 'quality')
    save, sha = original.save, original.sha
    for name, digest in plan['source_sha256'].items():
        assert sha(Path(__file__).parent / name) == digest, name
    torch.set_num_threads(plan['torch_threads'])
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.cuda.set_per_process_memory_fraction(plan['gpu_memory_fraction'])
    worker_root = root / 'workers' / args.worker
    worker_root.mkdir(parents=True, exist_ok=False)
    completed = 0
    for group in plan['groups']:
        dataset, bits = group['dataset'], group['bits']
        index_path = Path(group['index'])
        output = worker_root / dataset
        output.mkdir(exist_ok=True)
        (output / 'traces').mkdir(exist_ok=True)
        original.status(worker_root, 'loading_index', dataset=dataset, bits=bits, completed=completed)
        index = build_fast_index(original, index_path, bits, mode=plan['mode'])
        queries = np.load(index_path / 'query_vectors.npy')
        qids = json.loads((index_path / 'query_ids.json').read_text())
        inputs = json.loads((index_path / 'INPUTS.json').read_text())
        identity = dict(index=str(index_path), input_sha256=sha(index_path / 'INPUTS.json'),
            codec_sha256=sha(index_path / 'codec.npz'), query_sha256=sha(index_path / 'query_vectors.npy'),
            model=inputs['model'], source_sha256=sha(__file__),
            original_source_sha256=sha(Path(plan['original_source']) / 'quality/search_native_index.py'),
            backend_sha256=sha(Path(__file__).with_name('fast_index.py')),
            protocol='ColBERTv2 section 3.5, no PLAID pruning',
            numerical='cosine and MaxSim float32, fp16 encoded document input and codec centers/weights',
            candidate_policy='all union-selected tokens scored against every query vector; absent contribution -inf',
            tie_break='ascending original document ID', query_ids=qids,
            probes=[1, 2, 4], bits=[1, 2], matched_candidates=[256, 1024],
            mode=plan['mode'], execution_scope='Parallel quality computation; timings are not protocol latency.')
        identity_path = output / 'SEARCH_INPUTS.json'
        if identity_path.exists():
            assert json.loads(identity_path.read_text()) == identity
        else:
            save(identity_path, identity)
        centroid_gpu = torch.as_tensor(index.codec['centroids'], device='cuda:0')
        cells_all = []
        for query in queries:
            scores = torch.as_tensor(query, device='cuda:0') @ centroid_gpu.T
            cells_all.append(torch.argsort(scores, dim=1, descending=True, stable=True)[:, :4].cpu().numpy())
        cells_all = np.array(cells_all)
        routing = output / 'all_query_probe_cells.npy'
        if routing.exists():
            assert np.array_equal(np.load(routing), cells_all)
        else:
            np.save(routing, cells_all)
        del centroid_gpu, scores
        for job in group['jobs']:
            probe, qi = job['probe'], job['query']
            name = f'b{bits}_p{probe}_q{qi:04d}'
            claim = root / 'claims' / dataset / (name + '.json')
            # Exclusive claims distribute variable-length queries without duplicate inference.
            try:
                descriptor = os.open(claim, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
            except FileExistsError:
                continue
            record = dict(worker=args.worker, pid=os.getpid(), dataset=dataset, bits=bits,
                          probe=probe, query=qi, started=time.time(), state='running')
            with os.fdopen(descriptor, 'w') as stream:
                json.dump(record, stream)
            try:
                if shutil.disk_usage(root).free < plan['disk_reserve_gib'] * (1 << 30):
                    raise RuntimeError('free disk below declared reserve')
                original.status(worker_root, 'search', **{k: v for k, v in record.items() if k != 'pid'}, completed=completed)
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
                trace = output / 'traces' / (name + '.npz')
                temporary = trace.with_suffix('.npz.tmp')
                with temporary.open('wb') as stream:
                    np.savez_compressed(stream, per_token_cells=per_token_cells, cells=cells, tokens=tokens,
                        pool_pids=pids, partial_scores=partial, candidate_order=chosen,
                        full_pids=full_pids, full_scores=full_scores)
                os.replace(temporary, trace)
                record.update(state='complete', finished=time.time(), seconds=time.time() - record['started'],
                              trace=str(trace), bytes=trace.stat().st_size, trace_sha256=sha(trace))
                save(claim, record)
                completed += 1
                original.status(worker_root, 'query_complete', **{k: v for k, v in record.items() if k != 'pid'}, completed=completed)
            except BaseException as error:
                save(claim, record | dict(state='failed', error=repr(error), traceback=traceback.format_exc()))
                raise
        del index, cells_all
        gc.collect()
        torch.cuda.empty_cache()
    save(worker_root / 'COMPLETE.json', dict(worker=args.worker, completed=completed, finished=time.time()))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--worker', required=True)
    arguments = parser.parse_args()
    try:
        run(arguments)
    except BaseException:
        traceback.print_exc()
        raise
