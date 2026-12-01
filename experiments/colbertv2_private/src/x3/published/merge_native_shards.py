import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import time
import zipfile

import numpy as np


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha(path):
    result = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(4 << 20), b''):
            result.update(block)
    return result.hexdigest()


def save(path, value):
    path = Path(path)
    temp = path.with_name(path.name + '.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    os.replace(temp, path)


def original_metrics(source):
    # Importing native_common would load Torch even though this merger does no inference.
    tree = ast.parse(source.read_text(encoding='utf-8'))
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'metrics']
    assert len(functions) == 1
    namespace = {'np': np}
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(source), 'exec'), namespace)
    return namespace['metrics']


def array_length(archive, name):
    # Read only the NPY header; selected-token arrays can be hundreds of MB per query.
    with archive.open(name + '.npy') as stream:
        version = np.lib.format.read_magic(stream)
        assert version in ((1, 0), (2, 0)), version
        parser = (np.lib.format.read_array_header_1_0 if version == (1, 0)
                  else np.lib.format.read_array_header_2_0)
        shape, _, dtype = parser(stream)
        assert len(shape) == 1 and dtype.kind in 'iu'
        return shape[0]


def compare_duplicates(paths):
    with np.load(paths[0], allow_pickle=False) as first:
        for path in paths[1:]:
            with np.load(path, allow_pickle=False) as other:
                assert set(first.files) == set(other.files), (paths[0], path, 'array names')
                for key in first.files:
                    a, b = first[key], other[key]
                    assert a.dtype == b.dtype and np.array_equal(a, b), (paths[0], path, key)


def merge(args):
    index, output = args.index.resolve(), args.output.resolve()
    roots = list(dict.fromkeys(path.resolve() for path in args.search_roots))
    assert not output.exists(), output
    assert output != index and index not in output.parents, 'Output must be outside the source index'
    assert all(output != root and root not in output.parents for root in roots), 'Output must be outside source searches'
    assert (index / 'ENCODE_COMPLETE.json').is_file()
    assert (index / 'INVERT_COMPLETE.json').is_file()
    qids, docs = read(index / 'query_ids.json'), read(index / 'doc_ids.json')
    qrels, inputs = read(index / 'qrels.json'), read(index / 'INPUTS.json')
    assert len(qids) == len(set(qids)) > 0
    assert len(docs) == len(set(docs)) and docs == sorted(docs)
    metric_source = args.original_source / 'native_common.py'
    search_source = args.original_source / 'search_native_index.py'
    metrics = original_metrics(metric_source)
    hashes = {key: sha(index / filename) for key, filename in (
        ('input_sha256', 'INPUTS.json'), ('codec_sha256', 'codec.npz'),
        ('query_sha256', 'query_vectors.npy'))}
    source_inputs, routes = [], []
    for root in roots:
        identity = read(root / 'SEARCH_INPUTS.json')
        assert identity['query_ids'] == qids, (root, 'query order')
        assert all(identity[key] == value for key, value in hashes.items()), (root, 'input hashes')
        assert identity['model'] == inputs['model'], (root, 'model identity')
        source_inputs.append(dict(search=str(root), inputs_sha256=sha(root / 'SEARCH_INPUTS.json'),
                                  source_sha256=identity['source_sha256']))
        cells = np.load(root / 'all_query_probe_cells.npy', allow_pickle=False)
        assert cells.ndim == 3 and len(cells) == len(qids)
        routes.append(cells)
    probe_cells = max(routes, key=lambda cells: cells.shape[-1])
    assert probe_cells.shape[-1] >= max(args.probes)
    for root, cells in zip(roots, routes):
        assert np.array_equal(cells, probe_cells[:, :, :cells.shape[-1]]), (root, 'probe routing')
    probe_cells = probe_cells[:, :, :max(args.probes)]
    coverage = {}
    for bits in args.bits:
        for probe in args.probes:
            for qi in range(len(qids)):
                name = f'b{bits}_p{probe}_q{qi:04d}.npz'
                paths = [root / 'traces' / name for root in roots if (root / 'traces' / name).is_file()]
                assert paths, ('missing trace', name)
                coverage[name] = paths

    output.mkdir(parents=True)
    (output / 'traces').mkdir()
    identity = read(roots[0] / 'SEARCH_INPUTS.json') | dict(
        index=str(index), **hashes, source_sha256=sha(__file__),
        original_source_sha256=sha(search_source), query_ids=qids,
        probes=args.probes, bits=args.bits, matched_candidates=args.matched_candidates,
        execution='Merge preserved and accelerated query shards; see MERGE_MANIFEST.json. No inference in merge.')
    save(output / 'SEARCH_INPUTS.json', identity)
    np.save(output / 'all_query_probe_cells.npy', probe_cells)
    results, trace_origins = {}, []
    for bits in args.bits:
        for probe in args.probes:
            candidates = sorted(set(args.matched_candidates + [4096 * probe, 16384 * probe]))
            for count in candidates:
                results[f'b{bits}_p{probe}_r{count}'] = dict(bits=bits, nprobe=probe, ncandidate=count, per_query={})
            for qi, qid in enumerate(qids):
                name = f'b{bits}_p{probe}_q{qi:04d}.npz'
                paths = coverage[name]
                if len(paths) > 1:
                    compare_duplicates(paths)
                path = paths[0]
                with np.load(path, allow_pickle=False) as trace:
                    per_token_cells, cells = trace['per_token_cells'], trace['cells']
                    chosen = trace['candidate_order']
                    full_pids, full_scores = trace['full_pids'], trace['full_scores']
                assert np.array_equal(per_token_cells, probe_cells[qi, :, :probe]), (name, 'routing')
                assert np.array_equal(cells, np.unique(per_token_cells)), (name, 'unique cells')
                assert chosen.dtype.kind in 'iu' and full_pids.dtype.kind in 'iu'
                assert np.array_equal(np.sort(chosen), full_pids), (name, 'candidate coverage')
                assert np.all(np.diff(full_pids.astype(np.int64)) > 0), (name, 'unique candidates')
                assert np.all((0 <= full_pids) & (full_pids < len(docs))), (name, 'document bounds')
                assert full_scores.shape == full_pids.shape and np.isfinite(full_scores).all()
                with zipfile.ZipFile(path) as archive:
                    token_count = array_length(archive, 'tokens')
                    pool_count = array_length(archive, 'pool_pids')
                assert len(chosen) == min(pool_count, max(candidates)), (name, 'candidate count')
                positive = {d for d, value in qrels[qid].items() if value > 0}
                for count in candidates:
                    prefix = chosen[:count]
                    selected = np.sort(prefix)
                    values = full_scores[np.searchsorted(full_pids, selected)]
                    ranking = selected[np.argsort(-values, kind='stable')]
                    ranked_ids = [docs[row] for row in ranking]
                    candidate_ids = {docs[row] for row in prefix}
                    oracle = sorted(candidate_ids, key=lambda d: (-qrels[qid].get(d, 0), d))
                    record = dict(**metrics(qrels[qid], ranked_ids),
                        candidate_recall=len(candidate_ids & positive) / len(positive) if positive else 0.,
                        candidate_hit=float(bool(candidate_ids & positive)),
                        oracle_ndcg_at10=metrics(qrels[qid], oracle)['ndcg_at10'],
                        actual_candidates=len(prefix), top10=ranked_ids[:10], selected_cells=len(cells),
                        selected_tokens=token_count, pool_documents=pool_count)
                    results[f'b{bits}_p{probe}_r{count}']['per_query'][qid] = record
                stat = path.stat()
                arrays = dict(per_token_cells=per_token_cells, cells=cells, candidate_order=chosen,
                              full_pids=full_pids, full_scores=full_scores)
                trace_origins.append(dict(name=name, source=str(path), bytes=stat.st_size, mtime_ns=stat.st_mtime_ns,
                    identical_duplicates=[str(p) for p in paths[1:]],
                    array_sha256={key: hashlib.sha256(value.tobytes()).hexdigest() for key, value in arrays.items()}))
                (output / 'traces' / name).symlink_to(path)
                if (qi + 1) % 25 == 0 or qi + 1 == len(qids):
                    save(output / 'STATUS.json', dict(phase='merge', bits=bits, nprobe=probe,
                         completed_queries=qi + 1, total_queries=len(qids), time=time.time()))
    for result in results.values():
        assert list(result['per_query']) == qids
        first = next(iter(result['per_query'].values()))
        result['means'] = {key: float(np.mean([row[key] for row in result['per_query'].values()]))
                           for key in first if key != 'top10'}
    save(output / 'RESULTS.json', dict(dataset=inputs['dataset'], query_ids=qids, query_count=len(qids),
        index_documents=len(docs), configs=results,
        interpretation='Native ColBERTv2 residual 1/2-bit original partial-MaxSim candidate generation and full candidate MaxSim. Quality-only; PIR transport measured separately.'))
    save(output / 'MERGE_MANIFEST.json', dict(source_sha256=sha(__file__),
        original_search_sha256=sha(search_source), original_metrics_sha256=sha(metric_source),
        inputs=source_inputs, traces=trace_origins, all_query_probe_cells_sha256=sha(output / 'all_query_probe_cells.npy'),
        scope='Complete query/configuration coverage, matching input identity and routing, exact duplicate array equality, original metric formula. Unique token payloads are not decompressed or rescored.'))
    save(output / 'SEARCH_COMPLETE.json', dict(configurations=len(results), query_count=len(qids),
        results_sha256=sha(output / 'RESULTS.json'), merge_manifest_sha256=sha(output / 'MERGE_MANIFEST.json'),
        finished=time.time()))
    save(output / 'STATUS.json', dict(phase='search_complete', configurations=len(results), time=time.time()))
    print(json.dumps(dict(status='PASS', output=str(output), configurations=len(results), traces=len(coverage))))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--index', type=Path, required=True)
    parser.add_argument('--search-roots', type=Path, nargs='+', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--original-source', type=Path, required=True)
    parser.add_argument('--bits', type=int, nargs='+', default=[1, 2])
    parser.add_argument('--probes', type=int, nargs='+', default=[1, 2, 4])
    parser.add_argument('--matched-candidates', type=int, nargs='+', default=[256, 1024])
    args = parser.parse_args()
    assert set(args.bits) <= {1, 2} and min(args.probes) > 0 and min(args.matched_candidates) > 0
    assert len(args.bits) == len(set(args.bits)) and len(args.probes) == len(set(args.probes))
    merge(args)


if __name__ == '__main__':
    main()
