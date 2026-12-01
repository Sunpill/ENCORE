"""Build the padded PIR page layout for the LateOn NQ native index.

This is the ColBERTv2 layout, unchanged:
  layout name       native_fixed_pages_parameterized_v2
  page_bytes        65536, 8-byte header (cell, length), then as many token records as fit
  token record      docid u4 | centroid u4 | residual u1[16*nbits]
  pages keep cluster membership: page p belongs to exactly one cell, cells never share a page
  public page budget fixed_page_batch(nprobe) = sum of the largest
                    min(query_maxlen*nprobe, cells) PUBLIC per-cell page counts -- an upper
                    bound over all queries, not the count this query's own cells need
  document store    length u4 | (centroid u4 | residual u1[16*nbits]) x doc_maxlen
  text store        fixed 2048-byte UTF-8 prefix per document

The driver is export_native_pages.py (which builds every store from the chunks) and the inner
scatter loop is export_native_pages_fast.py verbatim. Two things differ: nprobe 8 is added to
public_page_shapes because PyLate FastPlaid's default n_ivf_probe is 8, and the text store can
be reused across nbits with --reuse-text since it does not depend on nbits.
"""
import argparse, json, mmap, shutil, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from native_codec import sha

DATA = Path('/encore/base/encbench/data')
HEADER_BYTES = 8
PROBES = (1, 2, 4, 8)


def page_dtype(bits, page_bytes):
    token = np.dtype([('docid', '<u4'), ('centroid', '<u4'), ('residual', 'u1', (16 * bits,))])
    capacity = (page_bytes - HEADER_BYTES) // token.itemsize
    return np.dtype([('cell', '<u4'), ('length', '<u4'), ('tokens', token, (capacity,)),
                     ('padding', 'u1', (page_bytes - HEADER_BYTES - capacity * token.itemsize,))])


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--nbits', type=int, choices=[1, 2], required=True)
    p.add_argument('--page-bytes', type=int, default=65536)
    p.add_argument('--text-bytes', type=int, default=2048)
    p.add_argument('--reuse-text', type=Path)
    p.add_argument('--min-free-gib', type=float, default=20.)
    args = p.parse_args()
    root, out = args.root.resolve(), args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    started = time.time()
    assert args.page_bytes in [16384, 32768, 65536, 131072]
    inputs = json.loads((root / 'INPUTS.json').read_text())
    done = json.loads((root / 'ENCODE_COMPLETE.json').read_text())
    assert sha(root / 'chunks_manifest.json') == done['manifest_sha256']
    chunks = json.loads((root / 'chunks_manifest.json').read_text())
    corpus = DATA / inputs['dataset'] / 'docs_ordered.jsonl'
    corpus_sha = sha(corpus)
    assert corpus_sha == inputs['docs_ordered_sha256']
    codec = np.load(root / 'codec.npz')
    cells = len(codec['centroids'])
    documents, tokens = done['documents'], done['tokens']
    maxlen = inputs['model']['doc_maxlen']
    query_maxlen = inputs['model']['query_maxlen']
    native_bytes = 4 + 16 * args.nbits
    counts = np.load(root / 'cell_counts.npz')['cell_token_counts'].astype(np.int64)
    doclens = np.load(root / 'doclens.npy').astype(np.int64)
    offsets = np.load(root / 'document_offsets.npy').astype(np.int64)
    assert len(counts) == cells and int(counts.sum()) == tokens
    assert len(doclens) == documents and int(doclens.sum()) == tokens
    assert np.array_equal(np.diff(offsets), doclens)
    assert np.array_equal(np.diff(np.load(root / 'inverted_offsets.npy')), counts)
    doc_ids = json.loads((root / 'doc_ids.json').read_text())
    assert len(doc_ids) == len(set(doc_ids)) == documents

    dtype = page_dtype(args.nbits, args.page_bytes)
    capacity = dtype['tokens'].shape[0]
    assert dtype.itemsize == args.page_bytes
    page_counts = (counts + capacity - 1) // capacity
    page_offsets = np.r_[0, np.cumsum(page_counts)]
    pages_n = int(page_offsets[-1])
    assert 0 < pages_n < 2 ** 32 and documents < 2 ** 32 and cells < 2 ** 32

    stores = dict(
        cluster=dict(records=pages_n, record_bytes=args.page_bytes, path=str(out / 'cluster_pages.bin')),
        document=dict(records=documents, record_bytes=4 + maxlen * native_bytes, path=str(out / 'document.bin')),
        text=dict(records=documents, record_bytes=args.text_bytes,
                  path=str(args.reuse_text) if args.reuse_text else str(out / 'text.bin')))
    for item in stores.values():
        item['bytes'] = item['records'] * item['record_bytes']
    reuse_text = args.reuse_text is not None
    new_bytes = stores['cluster']['bytes'] + stores['document']['bytes'] + (0 if reuse_text else stores['text']['bytes'])

    public_shape = []
    for probe in PROBES:
        upper = min(query_maxlen * probe, cells)
        public_shape.append(dict(nprobe=probe, max_selected_unique_cells=upper,
                                 fixed_page_batch=int(np.sort(page_counts)[-upper:].sum()),
                                 loose_max_pages_times_cells_bound=upper * int(page_counts.max())))
    plan = dict(layout='native_fixed_pages_parameterized_v2', nbits=args.nbits, dimension=128,
                dataset=inputs['dataset'], documents=documents, cells=cells, token_count=tokens,
                doc_maxlen=maxlen, query_maxlen=query_maxlen,
                cell_capacity=int(counts.max()), page_capacity=capacity, page_bytes=args.page_bytes,
                page_header_bytes=HEADER_BYTES, page_count=pages_n,
                max_pages_per_cell=int(page_counts.max()),
                page_padding_bytes=pages_n * args.page_bytes - pages_n * HEADER_BYTES - tokens * (native_bytes + 4),
                native_token_bytes=native_bytes, cluster_slot_bytes=native_bytes + 4,
                cluster_native_payload_bytes=tokens * native_bytes,
                cluster_doc_ID_payload_bytes=tokens * 4,
                stores=stores, total_store_logical_bytes=sum(x['bytes'] for x in stores.values()),
                new_store_logical_bytes=new_bytes, reused_text_store=reuse_text,
                global_max_cluster_variant=dict(records=cells,
                    record_bytes=4 + int(counts.max()) * (native_bytes + 4),
                    bytes=cells * (4 + int(counts.max()) * (native_bytes + 4)), no_tokens_pruned=True),
                fixed_page_batch_rule='Sum of largest min(query_maxlen * nprobe, number_of_cells) public '
                                      'per-cell page counts; fixed across queries.',
                public_page_shapes=public_shape,
                public_directory_nbytes=counts.nbytes + page_counts.nbytes + page_offsets.nbytes,
                scope='Storage adaptation only: all native residual tokens are preserved. Selected cells '
                      'fetch all their pages, with a fixed public request count and dummy padding. No '
                      'candidate or quantizer pruning.',
                text_scope='Fixed UTF-8 prefix differs from encoder token truncation.',
                disk_free_bytes_before=shutil.disk_usage(out).free, source_index=str(root),
                source_INPUTS=inputs, source_INPUTS_sha256=sha(root / 'INPUTS.json'),
                source_ENCODE_COMPLETE_sha256=sha(root / 'ENCODE_COMPLETE.json'),
                source_CODEBOOK=json.loads((root / 'CODEBOOK.json').read_text()),
                source_corpus=str(corpus), source_corpus_sha256=corpus_sha,
                script_sha256=sha(__file__))
    np.savez(out / 'page_directory.npz', cell_token_counts=counts,
             cell_page_counts=page_counts, cell_page_offsets=page_offsets)
    plan.update(page_directory=str(out / 'page_directory.npz'),
                page_directory_sha256=sha(out / 'page_directory.npz'))
    (out / 'PLAN.json').write_text(json.dumps(plan, indent=2) + '\n')
    assert shutil.disk_usage(out).free > new_bytes + args.min_free_gib * (1 << 30), 'not enough free disk'

    pages = np.memmap(stores['cluster']['path'], mode='w+', dtype=dtype, shape=(pages_n,))
    page_cells = np.repeat(np.arange(cells, dtype=np.uint32), page_counts)
    pages['cell'] = page_cells
    pages['length'] = np.minimum(capacity, counts[page_cells] - (np.arange(pages_n) - page_offsets[page_cells]) * capacity)
    del page_cells
    doc_dtype = np.dtype([('length', '<u4'), ('tokens', np.dtype([('centroid', '<u4'),
                          ('residual', 'u1', (16 * args.nbits,))]), (maxlen,))])
    assert doc_dtype.itemsize == stores['document']['record_bytes']
    docs = np.memmap(stores['document']['path'], mode='w+', dtype=doc_dtype, shape=(documents,))
    docs['length'] = doclens

    cursor = np.zeros(cells, dtype=np.int64)
    validated = []
    next_doc = next_token = 0
    for chunk in chunks:
        assert chunk['first_doc'] == next_doc and chunk['first_token'] == next_token
        assert shutil.disk_usage(out).free >= args.min_free_gib * (1 << 30), 'free disk floor hit'
        base = root / 'chunks' / ('%06d' % chunk['chunk'])
        for name in ['codes.u32', 'residual_b%d.u8' % args.nbits, 'doclens.npy']:
            f = base / name
            assert f.stat().st_size == chunk['files'][name]['bytes']
            assert sha(f) == chunk['files'][name]['sha256']
        codes = np.fromfile(base / 'codes.u32', dtype='<u4')
        residual = np.fromfile(base / ('residual_b%d.u8' % args.nbits), dtype='u1').reshape(-1, 16 * args.nbits)
        lens = np.load(base / 'doclens.npy').astype(np.int64)
        assert np.array_equal(lens, doclens[next_doc:next_doc + chunk['documents']])
        assert len(codes) == len(residual) == chunk['tokens'] == int(lens.sum())
        owners = np.repeat(np.arange(next_doc, next_doc + len(lens), dtype=np.uint32), lens)
        order = np.argsort(codes, kind='stable')
        sorted_codes = codes[order]
        boundaries = np.r_[0, np.flatnonzero(sorted_codes[1:] != sorted_codes[:-1]) + 1, len(codes)]
        ranks = np.arange(len(codes)) - np.repeat(boundaries[:-1], np.diff(boundaries))
        positions = cursor[sorted_codes] + ranks
        page_ids, slots = page_offsets[sorted_codes] + positions // capacity, positions % capacity
        pages['tokens']['docid'][page_ids, slots] = owners[order]
        pages['tokens']['centroid'][page_ids, slots] = sorted_codes
        pages['tokens']['residual'][page_ids, slots] = residual[order]
        assert np.array_equal(pages['tokens']['docid'][page_ids, slots], owners[order])
        assert np.array_equal(pages['tokens']['centroid'][page_ids, slots], sorted_codes)
        assert np.array_equal(pages['tokens']['residual'][page_ids, slots], residual[order])
        cursor += np.bincount(codes, minlength=cells)
        token_slots = np.arange(len(codes)) - np.repeat(np.r_[0, np.cumsum(lens)[:-1]], lens)
        docs['tokens']['centroid'][owners, token_slots] = codes
        docs['tokens']['residual'][owners, token_slots] = residual
        assert np.array_equal(docs['tokens']['centroid'][owners, token_slots], codes)
        assert np.array_equal(docs['tokens']['residual'][owners, token_slots], residual)
        next_doc += len(lens)
        next_token += len(codes)
        validated.append(dict(chunk=chunk['chunk'], source_DONE_sha256=sha(base / 'DONE.json')))
        if chunk['chunk'] % 16 == 15:
            for store in (pages, docs):
                store.flush()
                if hasattr(store._mmap, 'madvise'):
                    store._mmap.madvise(mmap.MADV_DONTNEED)
        (out / 'STATUS.json').write_text(json.dumps(dict(phase='exporting', chunk=chunk['chunk'],
            documents=next_doc, tokens=next_token, elapsed_s=time.time() - started,
            byte_readback_equal=True), indent=2) + '\n')
    assert next_doc == documents and next_token == tokens and np.array_equal(cursor, counts)
    pages.flush()
    docs.flush()
    del pages, docs

    if not reuse_text:
        written = 0
        with corpus.open(encoding='utf-8') as source, Path(stores['text']['path']).open('wb') as target:
            for line in source:
                if written == documents:
                    break
                row = json.loads(line)
                assert row['i'] == written and row['id'] == doc_ids[written]
                prefix = row['t'].encode('utf-8')[:args.text_bytes].decode('utf-8', errors='ignore').encode('utf-8')
                target.write(prefix + bytes(args.text_bytes - len(prefix)))
                written += 1
        assert written == documents and sha(corpus) == corpus_sha
    for name, item in stores.items():
        assert Path(item['path']).stat().st_size == item['bytes'], name
        item['sha256'] = sha(item['path'])
    plan.update(stores=stores, source_chunk_gates=validated, completed=time.time(),
                all_written_token_fields_readback_equal=True,
                elapsed_s=time.time() - started,
                doc_ids=str(root / 'doc_ids.json'), doclens=str(root / 'doclens.npy'))
    (out / 'EXPORT_COMPLETE.json').write_text(json.dumps(plan, indent=2) + '\n')
    (out / 'STATUS.json').write_text(json.dumps(dict(phase='complete', elapsed_s=time.time() - started), indent=2) + '\n')
    print(json.dumps(dict(manifest=str(out / 'EXPORT_COMPLETE.json'), pages=pages_n,
                          page_capacity=capacity, public_page_shapes=public_shape,
                          new_bytes=new_bytes, elapsed_s=round(time.time() - started, 1))), flush=True)


if __name__ == '__main__':
    main()
