import argparse
import json
import math
import os
from pathlib import Path
import time

import faiss
import numpy as np
import torch

from native_common import CAMPAIGN, DATA, Encoder, pack_residual, save, sha, status


def corpus_batches(dataset, batch_size, selected=None, limit=None, start=0):
    rows, ids, texts = [], [], []
    with (DATA / dataset / 'docs_ordered.jsonl').open() as f:
        for line in f:
            doc = json.loads(line)
            row = int(doc['i'])
            if limit is not None and row >= limit:
                break
            if row < start:
                continue
            if selected is not None and row not in selected:
                continue
            rows.append(row); ids.append(doc['id']); texts.append(doc['t'])
            if len(rows) == batch_size:
                yield rows, ids, texts
                rows, ids, texts = [], [], []
    if rows:
        yield rows, ids, texts


def gpu_flat(centroids):
    resource = faiss.StandardGpuResources()
    resource.setTempMemory(256 << 20)
    config = faiss.GpuIndexFlatConfig()
    config.device = 0
    config.useFloat16 = True
    index = faiss.GpuIndexFlatIP(resource, 128, config)
    index.add(np.ascontiguousarray(centroids, dtype=np.float32))
    return index, resource


def nearest(index, vectors):
    codes = []
    for start in range(0, len(vectors), 4096):
        _, found = index.search(np.ascontiguousarray(vectors[start:start + 4096], dtype=np.float32), 1)
        codes.append(found[:, 0].astype(np.uint32))
    return np.concatenate(codes)


def make_codebook(args, encoder, n_docs):
    out = args.output
    rng = np.random.default_rng(args.seed)
    sample_size = min(n_docs, args.sample_docs or int(16 * math.sqrt(n_docs)))
    selected_rows = np.sort(rng.choice(n_docs, sample_size, replace=False))
    np.save(out / 'sample_doc_rows.npy', selected_rows)
    selected = set(selected_rows.tolist())
    arrays, lengths = [], []
    for rows, _, texts in corpus_batches(args.dataset, args.batch_size, selected, args.limit_docs):
        encoded = encoder.encode(texts)
        lengths.extend(len(x) for x in encoded)
        arrays.extend(encoded)
        if len(lengths) % 1024 < args.batch_size:
            status(out, 'sample_encoding', sample_docs=len(lengths), target_docs=sample_size)
    sample = np.concatenate(arrays).astype(np.float32)
    del arrays
    estimate = n_docs * float(np.mean(lengths))
    heldout_n = min(50000, max(1, len(sample) // 20))
    count = args.centroids or 2 ** int(math.floor(math.log2(16 * math.sqrt(estimate))))
    count = min(count, 2 ** int(math.floor(math.log2(max(1, len(sample) - heldout_n)))))
    permutation = rng.permutation(len(sample))
    heldout = sample[permutation[:heldout_n]]
    training = np.ascontiguousarray(sample[permutation[heldout_n:]])
    status(out, 'kmeans', sample_tokens=len(sample), centroids=count, iterations=args.kmeans_iters)
    clustering = faiss.Clustering(128, count)
    clustering.niter, clustering.seed = args.kmeans_iters, args.seed
    clustering.verbose, clustering.spherical = True, True
    empty_index, resource = gpu_flat(np.empty((0, 128), np.float32))
    clustering.train(training, empty_index)
    # Official GPU codec uses fp16 centroid values, even when exported as fp32.
    centroids = faiss.vector_to_array(clustering.centroids).reshape(count, 128).astype(np.float16).astype(np.float32)
    del empty_index, resource
    index, resource = gpu_flat(centroids)
    codes = nearest(index, heldout)
    residual = heldout - centroids[codes]
    codec = {'centroids': centroids}
    for bits in (1, 2):
        levels = 2 ** bits
        codec[f'cutoffs_b{bits}'] = np.quantile(residual, np.arange(1, levels) / levels).astype(np.float32)
        codec[f'weights_b{bits}'] = np.quantile(residual, (np.arange(levels) + .5) / levels).astype(np.float16).astype(np.float32)
    np.savez(out / 'codec.npz', **codec)
    save(out / 'CODEBOOK.json', dict(sample_docs=sample_size, sample_tokens=len(sample),
         heldout_tokens=heldout_n, estimated_total_tokens=estimate, centroids=count,
         formula='floor power of two of 16 * sqrt(estimated corpus tokens)',
         kmeans_iterations=args.kmeans_iters, seed=args.seed, codec_sha256=sha(out / 'codec.npz'),
         dtype='normalized fp16 document input, fp16 centroids, fp16 reconstruction weights',
         cutoffs='global heldout residual quantiles, np.searchsorted side=left',
         sample_doc_rows_sha256=sha(out / 'sample_doc_rows.npy')))
    return codec, index, resource


def finish_chunk(out, chunk_id, arrays, ids, first_doc, first_token, codec, index):
    vectors = np.concatenate(arrays).astype(np.float32)
    lengths = np.array([len(x) for x in arrays], dtype=np.uint16)
    codes = nearest(index, vectors)
    residual = vectors - codec['centroids'][codes]
    chunk = out / 'chunks' / f'{chunk_id:06d}'
    chunk.mkdir(exist_ok=False)
    np.save(chunk / 'doclens.npy', lengths)
    codes.astype('<u4').tofile(chunk / 'codes.u32')
    for bits in (1, 2):
        pack_residual(residual, codec[f'cutoffs_b{bits}'], bits).tofile(chunk / f'residual_b{bits}.u8')
    save(chunk / 'doc_ids.json', ids)
    record = dict(chunk=chunk_id, first_doc=first_doc, documents=len(ids), first_token=first_token,
                  tokens=len(vectors), files={p.name: dict(bytes=p.stat().st_size, sha256=sha(p))
                                            for p in sorted(chunk.iterdir()) if p.is_file()})
    save(chunk / 'DONE.json', record)
    return record


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--dataset', required=True)
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--batch-size', type=int, default=32)
    p.add_argument('--chunk-docs', type=int, default=8192)
    p.add_argument('--sample-docs', type=int, default=0)
    p.add_argument('--centroids', type=int, default=0)
    p.add_argument('--kmeans-iters', type=int, default=20)
    p.add_argument('--seed', type=int, default=20260915)
    p.add_argument('--limit-docs', type=int)
    p.add_argument('--query-dir', type=Path)
    p.add_argument('--min-free-gib', type=int, default=30)
    p.add_argument('--gpu-memory-fraction', type=float, default=.20)
    p.add_argument('--resume', action='store_true')
    args = p.parse_args()
    import shutil
    torch.set_num_threads(4)
    faiss.omp_set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.cuda.set_per_process_memory_fraction(args.gpu_memory_fraction)
    args.output.mkdir(parents=True, exist_ok=args.resume)
    (args.output / 'chunks').mkdir(exist_ok=args.resume)
    stats = json.loads((DATA / args.dataset / '_stats.json').read_text())
    n_docs = min(stats['n_docs'], args.limit_docs or stats['n_docs'])
    query_dir = args.query_dir or CAMPAIGN / 'quality/protocol_aligned/datasets' / args.dataset / 'prepared'
    if not query_dir.exists():
        query_dir = CAMPAIGN / 'quality' / args.dataset
    qids = json.loads((query_dir / 'query_ids.json').read_text())
    qtexts = json.loads((query_dir / 'query_texts.json').read_text())
    qrels = json.loads((query_dir / 'qrels.json').read_text())
    assert len(qids) == len(set(qids)) == 400
    assert set(qids) == set(qtexts) == set(qrels)
    for name, value in [('query_ids.json', qids), ('query_texts.json', qtexts), ('qrels.json', qrels)]:
        if (args.output / name).exists():
            assert json.loads((args.output / name).read_text()) == value
        else:
            save(args.output / name, value)
    encoder = Encoder(doc_maxlen=180 if args.dataset == 'msmarco' else 300,
                      query_maxlen=64 if args.dataset == 'climate-fever' else 32)
    identity = encoder.identity()
    corpus_path = DATA / args.dataset / 'docs_ordered.jsonl'
    corpus_stat = dict(bytes=corpus_path.stat().st_size, mtime_ns=corpus_path.stat().st_mtime_ns)
    input_record = dict(dataset=args.dataset, corpus_stats=stats,
         query_source=str(query_dir), query_sha256={name: sha(query_dir / name) for name in
         ['query_ids.json', 'query_texts.json', 'qrels.json']}, model=identity,
         sources={str(Path(__file__).name): sha(__file__), 'native_common.py': sha(Path(__file__).with_name('native_common.py'))},
         documents=n_docs, sample_only=args.limit_docs is not None, cli=vars(args) | {'output': str(args.output), 'query_dir': str(query_dir)},
         checkpoint='pinned official ColBERTv2; this index is separate from all legacy PLIR/PLAID artifacts')
    if (args.output / 'INPUTS.json').exists():
        previous = json.loads((args.output / 'INPUTS.json').read_text())
        for key in ['dataset', 'corpus_stats', 'query_sha256', 'model', 'sources', 'documents', 'sample_only']:
            assert previous[key] == input_record[key], key
        assert previous['corpus_stat'] == corpus_stat
        for key in ['seed', 'sample_docs', 'centroids', 'kmeans_iters', 'chunk_docs']:
            assert previous['cli'][key] == input_record['cli'][key], key
        input_record = previous
    else:
        input_record['corpus_stat'] = corpus_stat
        input_record['docs_ordered_sha256'] = sha(corpus_path)
        save(args.output / 'INPUTS.json', input_record)
    if not (args.output / 'query_vectors.npy').exists():
        q = np.concatenate([encoder.encode([qtexts[k] for k in qids[i:i + args.batch_size]], query=True)
                            for i in range(0, len(qids), args.batch_size)])
        np.save(args.output / 'query_vectors.npy', q)
    if (args.output / 'CODEBOOK.json').exists():
        recorded = json.loads((args.output / 'CODEBOOK.json').read_text())
        assert sha(args.output / 'codec.npz') == recorded['codec_sha256']
        codec = dict(np.load(args.output / 'codec.npz'))
        index, resource = gpu_flat(codec['centroids'])
    else:
        codec, index, resource = make_codebook(args, encoder, n_docs)
    status(args.output, 'corpus_encoding', documents=0, target_documents=n_docs)
    arrays, ids, records, first_doc, first_token = [], [], [], 0, 0
    for chunk in sorted((args.output / 'chunks').iterdir()):
        assert (chunk / 'DONE.json').exists(), f'incomplete chunk requires root recovery: {chunk}'
        record = json.loads((chunk / 'DONE.json').read_text())
        assert record['chunk'] == len(records) and record['first_doc'] == first_doc and record['first_token'] == first_token
        for name, identity in record['files'].items():
            assert (chunk / name).stat().st_size == identity['bytes'] and sha(chunk / name) == identity['sha256']
        records.append(record)
        first_doc += record['documents']; first_token += record['tokens']
    for rows, batch_ids, texts in corpus_batches(args.dataset, args.batch_size, limit=args.limit_docs, start=first_doc):
        if shutil.disk_usage(args.output).free < args.min_free_gib * (1 << 30):
            raise RuntimeError('free disk below declared reserve')
        assert rows == list(range(first_doc + len(ids), first_doc + len(ids) + len(rows)))
        arrays.extend(encoder.encode(texts)); ids.extend(batch_ids)
        if len(ids) >= args.chunk_docs:
            rec = finish_chunk(args.output, len(records), arrays, ids, first_doc, first_token, codec, index)
            records.append(rec)
            first_doc += rec['documents']; first_token += rec['tokens']
            arrays, ids = [], []
            save(args.output / 'chunks_manifest.json', records)
            status(args.output, 'corpus_encoding', documents=first_doc, target_documents=n_docs, tokens=first_token)
    if ids:
        rec = finish_chunk(args.output, len(records), arrays, ids, first_doc, first_token, codec, index)
        records.append(rec); first_doc += rec['documents']; first_token += rec['tokens']
    assert first_doc == n_docs
    assert corpus_stat == dict(bytes=corpus_path.stat().st_size, mtime_ns=corpus_path.stat().st_mtime_ns)
    save(args.output / 'chunks_manifest.json', records)
    save(args.output / 'ENCODE_COMPLETE.json', dict(documents=first_doc, tokens=first_token, chunks=len(records),
         bits=[1, 2], manifest_sha256=sha(args.output / 'chunks_manifest.json'), finished=time.time()))
    status(args.output, 'encode_complete', documents=first_doc, tokens=first_token)


if __name__ == '__main__':
    main()
