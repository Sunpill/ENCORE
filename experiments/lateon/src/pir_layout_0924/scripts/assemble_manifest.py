"""Phase 4: assemble the per-shard chunk directories into one global index manifest.

Shards wrote chunks independently, so first_token is unknown per shard; it is derived here from
the global chunk order. This is also where the re-encode is held against the published control
(266,464,562 tokens / 99.3726 tokens per document): if it disagrees the script fails loudly rather
than letting a wrong encode reach the layout.
"""
import argparse
import json
import math
from pathlib import Path
import time

import numpy as np

from lateon_common import CONTROLS, DATA, QUALITY, model_identity, save, sha, status


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--dataset', required=True)
    p.add_argument('--index', type=Path, required=True)
    p.add_argument('--chunk-docs', type=int, default=8192)
    p.add_argument('--codec', type=Path, required=True)
    p.add_argument('--no-control', action='store_true')
    p.add_argument('--limit-docs', type=int, help='smoke runs only')
    args = p.parse_args()
    root = args.index.resolve()
    stats = json.loads((DATA / args.dataset / '_stats.json').read_text())
    n_docs = min(stats['n_docs'], args.limit_docs or stats['n_docs'])
    n_chunks = math.ceil(n_docs / args.chunk_docs)
    started = time.time()
    codebook = json.loads((args.codec.parent / 'CODEBOOK.json').read_text())
    assert sha(args.codec) == codebook['codec_sha256']
    cells = codebook['centroids']
    counts = np.zeros(cells, dtype=np.int64)
    records, doclens, doc_ids = [], [], []
    first_doc = first_token = 0
    for c in range(n_chunks):
        base = root / 'chunks' / f'{c:06d}'
        record = json.loads((base / 'DONE.json').read_text())
        assert record['chunk'] == c and record['first_doc'] == first_doc == c * args.chunk_docs
        for name, ident in record['files'].items():
            f = base / name
            assert f.stat().st_size == ident['bytes'], (f, f.stat().st_size, ident['bytes'])
            assert sha(f) == ident['sha256'], f
        codes = np.fromfile(base / 'codes.u32', dtype='<u4')
        lens = np.load(base / 'doclens.npy')
        assert len(codes) == record['tokens'] == int(lens.sum())
        assert len(lens) == record['documents']
        assert lens.min() > 0 and lens.max() <= 300 and codes.max() < cells
        assert (base / f'residual_b1.u8').stat().st_size == record['tokens'] * 16
        assert (base / f'residual_b2.u8').stat().st_size == record['tokens'] * 32
        counts += np.bincount(codes, minlength=cells)
        doclens.append(lens)
        doc_ids.extend(json.loads((base / 'doc_ids.json').read_text()))
        records.append(dict(chunk=c, first_doc=first_doc, documents=record['documents'],
                            first_token=first_token, tokens=record['tokens'],
                            files=record['files']))
        first_doc += record['documents']
        first_token += record['tokens']
        if c % 32 == 0:
            status(root, 'assembling', chunk=c, documents=first_doc, tokens=first_token,
                   elapsed_s=round(time.time() - started, 1))
    assert first_doc == n_docs, (first_doc, n_docs)
    doclens = np.concatenate(doclens)
    assert len(doclens) == n_docs and int(doclens.sum()) == first_token == int(counts.sum())
    assert len(doc_ids) == len(set(doc_ids)) == n_docs
    np.save(root / 'doclens.npy', doclens)
    np.save(root / 'document_offsets.npy', np.r_[0, np.cumsum(doclens.astype(np.int64))])
    np.save(root / 'cell_token_counts.npy', counts)
    save(root / 'doc_ids.json', doc_ids)
    corpus = DATA / args.dataset / 'docs_ordered.jsonl'
    qdir = QUALITY / args.dataset
    inputs = dict(dataset=args.dataset, corpus_stats=stats, documents=n_docs,
                  model=model_identity(), query_source=str(qdir),
                  query_sha256={n: sha(qdir / n) for n in ['query_ids.json', 'query_texts.json', 'qrels.json']},
                  docs_ordered_sha256=sha(corpus),
                  corpus_stat=dict(bytes=corpus.stat().st_size, mtime_ns=corpus.stat().st_mtime_ns),
                  chunk_docs=args.chunk_docs, cells=cells, codebook=codebook,
                  checkpoint='lightonai/LateOn via pylate; global ColBERTv2-style residual codec '
                             'trained by the verbatim make_codebook recipe')
    # docs_ordered_sha256 is the hash of docs_ordered.jsonl itself; _stats.json's corpus_sha256 is a
    # different digest. Pin against the value the ColBERTv2 native index recorded for the same file,
    # so both layouts are provably built over a byte-identical corpus.
    pinned = CONTROLS.get(args.dataset, {}).get('docs_ordered_sha256')
    inputs['docs_ordered_sha256_matches_colbertv2_index'] = (
        None if pinned is None else inputs['docs_ordered_sha256'] == pinned)
    assert corpus.stat().st_size == stats['docs_ordered_bytes']
    if pinned is not None:
        assert inputs['docs_ordered_sha256_matches_colbertv2_index'], 'corpus file differs from the one ColBERTv2 indexed'
    save(root / 'INPUTS.json', inputs)
    save(root / 'chunks_manifest.json', records)
    save(root / 'ENCODE_COMPLETE.json', dict(documents=n_docs, tokens=first_token, chunks=len(records),
         bits=[1, 2], manifest_sha256=sha(root / 'chunks_manifest.json'), finished=time.time()))
    tokens_per_doc = first_token / n_docs
    CONTROL = CONTROLS[args.dataset]
    control = dict(documents=dict(measured=n_docs, control=CONTROL['documents'],
                                  equal=n_docs == CONTROL['documents']),
                   tokens=dict(measured=first_token, control=CONTROL['tokens'],
                               equal=first_token == CONTROL['tokens'],
                               delta=first_token - CONTROL['tokens']),
                   tokens_per_doc=dict(measured=round(tokens_per_doc, 4),
                                       control=CONTROL['tokens_per_doc'],
                                       equal=round(tokens_per_doc, 4) == CONTROL['tokens_per_doc']),
                   payload_gib={str(b): dict(measured=round(first_token * (b * 16 + 4) / (1 << 30), 2),
                                             control=CONTROL['payload_gib'][b])
                                for b in (1, 2)},
                   cells=dict(measured=cells, rule=codebook['formula']),
                   cell_token_counts=dict(max=int(counts.max()), min=int(counts.min()),
                                          mean=float(counts.mean()),
                                          empty_cells=int((counts == 0).sum())))
    save(root / 'CONTROL.json', control)
    print(json.dumps(control, indent=2))
    if not args.no_control:
        assert control['documents']['equal'] and control['tokens']['equal'], 'CONTROL FAILED'
        assert control['tokens_per_doc']['equal'], 'CONTROL FAILED (tokens/doc)'
    status(root, 'encode_complete', documents=n_docs, tokens=first_token, cells=cells)


if __name__ == '__main__':
    main()
