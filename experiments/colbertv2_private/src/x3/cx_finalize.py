"""Turn one run's worker chunks into an index directory in the published on-disk format.

After this the published search_native_index.Index opens it unchanged. first_token is filled in
here because the workers run in parallel. The inverted list is written by the published
Index.invert(). For run 1 every chunk is also compared with the published chunk manifest.
"""
import argparse
import importlib.util
import json
from pathlib import Path
import resource
import shutil
import sys
import time

import numpy as np

from cx_common import (DATA, PUB, PUBLISHED_INDEX, QUERY_DIR, SEEDS, assert_floor, doc_maxlen, query_maxlen,
                       read, save, sha)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--dataset', required=True)
    p.add_argument('--root', type=Path, required=True, help='work/<dataset>')
    p.add_argument('--run', type=int, required=True)
    p.add_argument('--codec-dir', type=Path, required=True)
    p.add_argument('--query-vectors', type=Path, required=True)
    p.add_argument('--chunk-docs', type=int, default=8192)
    args = p.parse_args()
    assert_floor(args.root)
    started = time.time()
    index = args.root / f'r{args.run}' / 'index'
    stats = read(DATA / args.dataset / '_stats.json')
    n_docs = stats['n_docs']
    n_chunks = (n_docs + args.chunk_docs - 1) // args.chunk_docs
    book = read(args.codec_dir / 'CODEBOOK.json')
    assert book['seed'] == SEEDS[args.run]
    assert sha(args.codec_dir / 'codec.npz') == book['codec_sha256']
    theirs_manifest = read(PUBLISHED_INDEX[args.dataset] / 'chunks_manifest.json')
    assert len(theirs_manifest) == n_chunks
    records, first_doc, first_token = [], 0, 0
    checked = equal = packer_checked = 0
    unequal = []
    for c in range(n_chunks):
        chunk = index / 'chunks' / f'{c:06d}'
        done = read(chunk / 'WORKER_DONE.json')
        assert done['chunk'] == c and done['first_doc'] == first_doc, (c, done['first_doc'], first_doc)
        assert done['codec_sha256'] == book['codec_sha256'], c
        for name, identity in done['files'].items():
            assert (chunk / name).stat().st_size == identity['bytes'], (c, name)
        assert done['files']['codes.u32']['bytes'] == 4 * done['tokens']
        assert done['files']['residual_b1.u8']['bytes'] == 16 * done['tokens']
        assert done['files']['residual_b2.u8']['bytes'] == 32 * done['tokens']
        # token counts and document lengths do not depend on the codebook: compare for every run
        old = theirs_manifest[c]
        assert old['chunk'] == c and old['first_doc'] == first_doc and old['documents'] == done['documents']
        assert old['tokens'] == done['tokens'] and old['first_token'] == first_token, (c, 'token count')
        for name in ['doclens.npy', 'doc_ids.json']:
            assert old['files'][name] == done['files'][name], (c, name)
        packer_checked += bool(done['packer_verified_against_published'])
        if 'published' in done:
            checked += 1
            equal += bool(done['published']['all_equal'])
            if not done['published']['all_equal']:
                unequal.append(dict(chunk=c, **done['published']))
        record = dict(chunk=c, first_doc=first_doc, documents=done['documents'], first_token=first_token,
                      tokens=done['tokens'], files=done['files'])
        save(chunk / 'DONE.json', record)
        records.append(record)
        first_doc += done['documents']
        first_token += done['tokens']
    assert first_doc == n_docs
    for leftover in (index / 'chunks').glob('.tmp_*'):
        raise RuntimeError(f'unfinished worker directory {leftover}')
    assert len(list((index / 'chunks').iterdir())) == n_chunks
    shutil.copy2(args.codec_dir / 'codec.npz', index / 'codec.npz')
    shutil.copy2(args.codec_dir / 'CODEBOOK.json', index / 'CODEBOOK.json')
    shutil.copy2(args.codec_dir / 'sample_doc_rows.npy', index / 'sample_doc_rows.npy')
    assert sha(index / 'codec.npz') == book['codec_sha256']
    qdir = QUERY_DIR / args.dataset / 'prepared'
    published = read(PUBLISHED_INDEX[args.dataset] / 'INPUTS.json')
    for name in ['query_ids.json', 'query_texts.json', 'qrels.json']:
        assert sha(qdir / name) == published['query_sha256'][name], name
        save(index / name, read(qdir / name))
    shutil.copy2(args.query_vectors, index / 'query_vectors.npy')
    assert sha(index / 'query_vectors.npy') == sha(PUBLISHED_INDEX[args.dataset] / 'query_vectors.npy')
    model = dict(published['model'])
    assert model['doc_maxlen'] == doc_maxlen(args.dataset) and model['query_maxlen'] == query_maxlen(args.dataset)
    save(index / 'INPUTS.json', dict(
        dataset=args.dataset, corpus_stats=stats, query_source=str(qdir), query_sha256=published['query_sha256'],
        model=model, sources={name: sha(PUB / name) for name in ['build_native_index.py', 'native_common.py']},
        documents=n_docs, sample_only=False,
        cli=dict(dataset=args.dataset, batch_size=32, chunk_docs=args.chunk_docs, sample_docs=0, centroids=0,
                 kmeans_iters=20, seed=SEEDS[args.run], run=args.run),
        docs_ordered_sha256=read(args.root / 'OFFSETS.json')['docs_ordered_sha256'],
        checkpoint='pinned official ColBERTv2; three-build job colbert_x3_0930',
        construction='published recipe; corpus encoded once, compressed against this run codebook'))
    save(index / 'chunks_manifest.json', records)
    save(index / 'ENCODE_COMPLETE.json', dict(documents=first_doc, tokens=first_token, chunks=len(records),
         bits=[1, 2], manifest_sha256=sha(index / 'chunks_manifest.json'), finished=time.time()))
    theirs = read(PUBLISHED_INDEX[args.dataset] / 'ENCODE_COMPLETE.json')
    assert first_doc == theirs['documents'] and first_token == theirs['tokens']
    resource.setrlimit(resource.RLIMIT_NOFILE, (65536, resource.getrlimit(resource.RLIMIT_NOFILE)[1]))
    sys.path.insert(0, str(PUB))
    spec = importlib.util.spec_from_file_location('original_search', PUB / 'search_native_index.py')
    original = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(original)
    opened = original.Index(index)
    opened.invert()
    counts = np.diff(np.load(index / 'inverted_offsets.npy')).astype(np.int64)
    assert int(counts.sum()) == first_token and len(counts) == book['centroids']
    np.save(index / 'cell_token_counts.npy', counts)
    np.save(index / 'doclens.npy', opened.lengths)
    report = dict(dataset=args.dataset, run=args.run, seed=SEEDS[args.run], documents=first_doc,
                  tokens=first_token, published_tokens=theirs['tokens'], chunks=len(records),
                  cells=int(len(counts)), max_cell_tokens=int(counts.max()),
                  empty_cells=int((counts == 0).sum()), codec_sha256=book['codec_sha256'],
                  codec_equals_published=book['codec_sha256'] == read(PUBLISHED_INDEX[args.dataset] / 'CODEBOOK.json')['codec_sha256'],
                  token_counts_and_doclens_equal_published_every_chunk=True,
                  chunks_with_packer_cross_check=packer_checked,
                  chunks_compared_with_published_bytes=checked, chunks_byte_identical_to_published=equal,
                  chunks_not_identical=unequal, elapsed_s=time.time() - started)
    if checked:
        ours = read(index / 'INVERT_COMPLETE.json')
        old = read(PUBLISHED_INDEX[args.dataset] / 'INVERT_COMPLETE.json')
        report['inverted_files_equal_published'] = {name: ours['files'][name] == old['files'][name]
                                                    for name in ours['files']}
    save(index / 'FINALIZE.json', report)
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
