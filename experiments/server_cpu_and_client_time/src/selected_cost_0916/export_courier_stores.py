import argparse
from pathlib import Path
import shutil
import time

import numpy as np

from common import read, save, sha


def cluster_dtype(capacity, record_bytes):
    return np.dtype([('length', '<u4'), ('records', 'u1', (capacity, record_bytes))])


def export_clusters(packed, assignment, cells, path):
    counts = np.bincount(assignment, minlength=cells)
    capacity = int(counts.max())
    dtype = cluster_dtype(capacity, packed.shape[1])
    clusters = np.memmap(path, mode='w+', dtype=dtype, shape=(cells,))
    clusters['length'] = counts
    order = np.argsort(assignment, kind='stable')
    boundaries = np.r_[0, np.cumsum(counts)]
    for cell in range(cells):
        rows = order[boundaries[cell]:boundaries[cell + 1]]
        block = np.asarray(packed[rows])
        assert np.array_equal(block[:, :4].copy().view('<u4').reshape(-1), rows)
        clusters[cell]['records'][:len(rows)] = block
    clusters.flush()
    del clusters
    return counts, capacity, dtype.itemsize


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--input-plan', type=Path, required=True)
    p.add_argument('--dataset', choices=['nq', 'hotpotqa'], required=True)
    p.add_argument('--nbits', type=int, choices=[1, 2], required=True)
    p.add_argument('--corpus', type=Path, required=True)
    p.add_argument('--corpus-sha256', required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--reuse-text-manifest', type=Path)
    p.add_argument('--text-bytes', type=int, default=2048)
    p.add_argument('--min-free-gib', type=float, default=60.)
    args = p.parse_args()
    out = args.out.resolve(); out.mkdir(parents=True, exist_ok=False)
    inputs = read(args.input_plan)['protocol_aligned'][args.dataset]
    codec = inputs['codecs'][str(args.nbits)]
    n, cells = inputs['N'], codec['codec']['L']
    assert n == codec['codec']['N'] and cells == 4096
    assert args.text_bytes == 2048 and codec['codec']['D'] == 768
    validated = {}
    sources = dict(inputs['prepared_inputs']) | dict(codec['artifacts'])
    for name, item in sources.items():
        assert sha(item['path']) == item['recorded_sha256'], name
        validated[name] = dict(path=item['path'], sha256=item['recorded_sha256'])
    for name in ['query_id_source', 'query_text_source', 'prepared_metadata']:
        assert sha(inputs[name]['path']) == inputs[name]['sha256'], name
        validated[name] = inputs[name]
    assert sha(args.corpus) == args.corpus_sha256
    prepared = Path(inputs['prepared_metadata']['path']).parent
    metadata = read(prepared / 'prepared.done.json')
    for name in ['queries.npy', 'centroids.npy', 'doc_ids.json']:
        expected = metadata['artifacts'][name]['sha256']
        assert sha(prepared / name) == expected
        validated[name] = dict(path=str(prepared / name), sha256=expected)
    docids = read(prepared / 'doc_ids.json')
    assert len(docids) == len(set(docids)) == n
    record_bytes = codec['codec']['packed_record_bytes_with_ID']
    packed = np.memmap(codec['artifacts']['.packed.bin']['path'], mode='r', dtype='u1', shape=(n, record_bytes))
    assignment = np.fromfile(inputs['prepared_inputs']['assignment_strict_cap1.5.u32']['path'], dtype='<u4')
    assert len(assignment) == n and assignment.max() < cells
    capacity = int(inputs['assignment']['cap'])
    expected_bytes = cells * (4 + capacity * record_bytes) + (0 if args.reuse_text_manifest else n * args.text_bytes)
    assert shutil.disk_usage(out).free > expected_bytes + args.min_free_gib * (1 << 30)
    save(out / 'STATUS.json', dict(phase='exporting_clusters', documents=n, time=time.time()))
    counts, actual_capacity, cluster_bytes = export_clusters(packed, assignment, cells, out / 'cluster.bin')
    assert actual_capacity == capacity and int(counts.sum()) == n
    del packed
    np.save(out / 'cell_counts.npy', counts)
    stores = {'cluster': dict(path=str(out / 'cluster.bin'), records=cells, record_bytes=cluster_bytes)}
    docids_sha = sha(prepared / 'doc_ids.json')
    if args.reuse_text_manifest:
        previous = read(args.reuse_text_manifest)
        assert previous['dataset'] == args.dataset and previous['documents'] == n
        assert previous['source_corpus_sha256'] == args.corpus_sha256 and previous['doc_ids_sha256'] == docids_sha
        assert previous['stores']['text']['record_bytes'] == args.text_bytes
        stores['text'] = previous['stores']['text']
        assert sha(stores['text']['path']) == stores['text']['sha256']
        truncated = previous['utf8_prefix_truncated_documents']
    else:
        stores['text'] = dict(path=str(out / 'text.bin'), records=n, record_bytes=args.text_bytes)
        written, truncated = 0, 0
        with args.corpus.open(encoding='utf-8') as source, Path(stores['text']['path']).open('wb') as target:
            import json
            for line in source:
                row = json.loads(line)
                assert written < n and row['i'] == written and str(row['id']) == str(docids[written])
                text = row['t'].encode('utf-8')
                truncated += len(text) > args.text_bytes
                prefix = text[:args.text_bytes].decode('utf-8', errors='ignore').encode('utf-8')
                target.write(prefix + bytes(args.text_bytes - len(prefix)))
                written += 1
        assert written == n and sha(args.corpus) == args.corpus_sha256
    for store in stores.values():
        store['bytes'] = store['records'] * store['record_bytes']
        assert Path(store['path']).stat().st_size == store['bytes']
        store['sha256'] = sha(store['path'])
    manifest = dict(layout='official_saq_fixed_clusters_v1', dataset=args.dataset, nbits=args.nbits,
        documents=n, cells=cells, capacity=capacity, packed_record_bytes=record_bytes,
        policy='strict_cap1.5', p=inputs['p'], probe_stride=inputs['probe_stride'], R=256, stores=stores,
        source_corpus=str(args.corpus.resolve()), source_corpus_sha256=args.corpus_sha256,
        doc_ids=str(prepared / 'doc_ids.json'), doc_ids_sha256=docids_sha,
        query_ids=inputs['query_id_source']['path'], query_ids_sha256=inputs['query_id_source']['sha256'],
        query_texts=inputs['query_text_source']['path'], query_texts_sha256=inputs['query_text_source']['sha256'],
        queries=inputs['prepared_inputs']['queries_pca.f32']['path'],
        probes=inputs['prepared_inputs']['probes.u32']['path'],
        centroids=inputs['prepared_inputs']['centroids_pca.f32']['path'],
        routing_queries=str(prepared / 'queries.npy'), routing_centroids=str(prepared / 'centroids.npy'),
        parameters=codec['artifacts']['.parameters.bin']['path'],
        recorded_candidates=codec['candidates'], ce_model_metadata=inputs['ce_model_metadata'],
        validated_inputs=validated, input_plan_sha256=sha(args.input_plan),
        utf8_prefix_truncated_documents=truncated, script_sha256=sha(__file__),
        scope='All full-corpus official SAQ packed records preserved in fixed maximum-size cells. Same 2048-byte UTF-8 prefix text serialization as native. Export only; no PIR or CE executed.',
        completed=time.time())
    save(out / 'EXPORT_COMPLETE.json', manifest)
    save(out / 'STATUS.json', dict(phase='export_complete', time=time.time()))
    print(out / 'EXPORT_COMPLETE.json')


if __name__ == '__main__':
    main()
