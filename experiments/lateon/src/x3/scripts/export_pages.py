"""Phase 5: build the 64 KiB padded page layout for one nbits.

Geometry and the write loop are copied from
pir_completion_0916/source/export_native_pages_fast.py (layout
native_fixed_pages_parameterized_v2) so LateOn's layout is the same construction ColBERTv2's was:
  page = 8-byte header (cell, length) + floor((page_bytes-8)/(8+16*nbits)) token records + zeros
  token record = (docid u4, centroid u4, residual 16*nbits bytes)
  pages never mix cells; a cell owns ceil(tokens_in_cell / capacity) consecutive pages
  public page budget for nprobe = sum of the largest min(query_maxlen*nprobe, cells) page counts

The text store is the corpus text prefix and is therefore model-independent: the existing NQ
text.bin is reused by path and re-verified by size and sha256, not rebuilt.
"""
import argparse
import json
import mmap
from pathlib import Path
import shutil
import time

import numpy as np

from lateon_common import GIB, save, sha, status

TEXT_STORE = Path('/encore/runs/eval_0916/'
                  'native_export_recovery_run_1789512353/nq/pages_b1/export/text.bin')
TEXT_SHA = '062a44cb8beb58c566ea4b511d280bec187f68f1dc88652ee220252c2d49255e'


def page_dtype(bits, page_bytes):
    token = np.dtype([('docid', '<u4'), ('centroid', '<u4'), ('residual', 'u1', (16 * bits,))])
    capacity = (page_bytes - 8) // token.itemsize
    return np.dtype([('cell', '<u4'), ('length', '<u4'), ('tokens', token, (capacity,)),
                     ('padding', 'u1', (page_bytes - 8 - capacity * token.itemsize,))])


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--index', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--nbits', type=int, choices=[1, 2], required=True)
    p.add_argument('--page-bytes', type=int, default=65536)
    p.add_argument('--min-free-gib', type=float, default=25.)
    p.add_argument('--text-bytes', type=int, default=2048)
    p.add_argument('--with-document', action='store_true')
    p.add_argument('--codec', type=Path, required=True)
    p.add_argument('--no-text', action='store_true', help='smoke runs only')
    # Split export: with 2-bit the two stores are 15.4 + 27.0 GiB and the filesystem is shared, so
    # they can be built, gated, measured and deleted one at a time instead of together.
    p.add_argument('--document-only', action='store_true')
    args = p.parse_args()
    if args.document_only:
        args.with_document = True
    root, out = args.index.resolve(), args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    assert args.page_bytes in [16384, 32768, 65536, 131072]
    started = time.time()
    inputs = json.loads((root / 'INPUTS.json').read_text())
    done = json.loads((root / 'ENCODE_COMPLETE.json').read_text())
    assert sha(root / 'chunks_manifest.json') == done['manifest_sha256']
    chunks = json.loads((root / 'chunks_manifest.json').read_text())
    counts = np.load(root / 'cell_token_counts.npy').astype(np.int64)
    offsets = np.load(root / 'document_offsets.npy').astype(np.int64)
    lengths = np.diff(offsets)
    n, cells, tokens = done['documents'], inputs['cells'], done['tokens']
    maxlen, qmaxlen = inputs['model']['doc_maxlen'], inputs['model']['query_maxlen']
    assert len(counts) == cells and len(offsets) == n + 1
    assert offsets[0] == 0 and offsets[-1] == tokens == int(counts.sum())
    assert np.all((lengths > 0) & (lengths <= maxlen))
    dtype = page_dtype(args.nbits, args.page_bytes)
    capacity = dtype['tokens'].shape[0]
    assert dtype.itemsize == args.page_bytes
    page_counts = (counts + capacity - 1) // capacity
    page_offsets = np.r_[0, np.cumsum(page_counts)]
    pages_n = int(page_offsets[-1])
    native_bytes = 4 + 16 * args.nbits
    stores = {}
    if not args.document_only:
        stores['cluster'] = dict(records=pages_n, record_bytes=args.page_bytes,
                                 path=str(out / 'cluster_pages.bin'), bytes=pages_n * args.page_bytes)
    if not args.no_text:
        assert TEXT_STORE.stat().st_size == n * args.text_bytes
        stores['text'] = dict(records=n, record_bytes=args.text_bytes, path=str(TEXT_STORE),
                              bytes=n * args.text_bytes, sha256=TEXT_SHA,
                              provenance='corpus text prefix, model-independent; reused by path')
    if args.with_document:
        stores['document'] = dict(records=n, record_bytes=4 + maxlen * native_bytes,
                                  path=str(out / 'document.bin'),
                                  bytes=n * (4 + maxlen * native_bytes))
    new_bytes = (0 if args.document_only else stores['cluster']['bytes']) + \
                (stores['document']['bytes'] if args.with_document else 0)
    assert shutil.disk_usage(out).free > new_bytes + args.min_free_gib * GIB, 'free disk below reserve'
    shapes = [dict(nprobe=probe, max_selected_unique_cells=min(qmaxlen * probe, cells),
                   fixed_page_batch=int(np.sort(page_counts)[-min(qmaxlen * probe, cells):].sum()),
                   loose_max_pages_times_cells_bound=min(qmaxlen * probe, cells) * int(page_counts.max()))
              for probe in [1, 2, 4, 8]]
    plan = dict(layout='native_fixed_pages_parameterized_v2', model='lightonai/LateOn',
                nbits=args.nbits, dimension=128, documents=n, cells=cells, token_count=tokens,
                doc_maxlen=maxlen, query_maxlen=qmaxlen, cell_capacity=int(counts.max()),
                page_capacity=capacity, page_bytes=args.page_bytes, page_header_bytes=8,
                page_count=pages_n, max_pages_per_cell=int(page_counts.max()),
                min_pages_per_cell=int(page_counts.min()),
                nonempty_cells=int((counts > 0).sum()),
                page_padding_bytes=pages_n * args.page_bytes - pages_n * 8 - tokens * (native_bytes + 4),
                native_token_bytes=native_bytes, cluster_slot_bytes=native_bytes + 4,
                cluster_native_payload_bytes=tokens * native_bytes,
                cluster_doc_ID_payload_bytes=tokens * 4,
                stores=stores, total_store_logical_bytes=sum(s['bytes'] for s in stores.values()),
                new_store_logical_bytes=new_bytes,
                fixed_page_batch_rule='Sum of the largest min(query_maxlen*nprobe, cells) public '
                                      'per-cell page counts; public upper bound, fixed across queries.',
                public_page_shapes=shapes,
                public_directory_nbytes=int(counts.nbytes + page_counts.nbytes + page_offsets.nbytes),
                source_index=str(root), source_INPUTS=inputs,
                source_INPUTS_sha256=sha(root / 'INPUTS.json'),
                source_ENCODE_COMPLETE_sha256=sha(root / 'ENCODE_COMPLETE.json'),
                codec=str(args.codec), codec_sha256=sha(args.codec),
                doclens=str(root / 'doclens.npy'),
                disk_free_bytes_before=shutil.disk_usage(out).free,
                scope='Lossless reblocking of all LateOn residual tokens into fixed 64 KiB pages; '
                      'no re-encoding, truncation or pruning. Fixed public page budget with dummy '
                      'padding is required by the consumer.',
                script_sha256=sha(__file__))
    np.savez(out / 'page_directory.npz', cell_token_counts=counts,
             cell_page_counts=page_counts, cell_page_offsets=page_offsets)
    plan.update(page_directory=str(out / 'page_directory.npz'),
                page_directory_sha256=sha(out / 'page_directory.npz'))
    save(out / 'PLAN.json', plan)
    pages = None
    if not args.document_only:
        pages = np.memmap(stores['cluster']['path'], mode='w+', dtype=dtype, shape=(pages_n,))
        page_cells = np.repeat(np.arange(cells, dtype=np.uint32), page_counts)
        pages['cell'] = page_cells
        pages['length'] = np.minimum(capacity, counts[page_cells] - (np.arange(pages_n) - page_offsets[page_cells]) * capacity)
    docs = None
    if args.with_document:
        dt = np.dtype([('length', '<u4'), ('tokens', np.dtype([('centroid', '<u4'),
                       ('residual', 'u1', (16 * args.nbits,))]), (maxlen,))])
        assert dt.itemsize == stores['document']['record_bytes']
        docs = np.memmap(stores['document']['path'], mode='w+', dtype=dt, shape=(n,))
        docs['length'] = lengths
    cursor = np.zeros(cells, dtype=np.int64)
    validated = []
    next_doc = next_token = 0
    for chunk in chunks:
        assert chunk['first_doc'] == next_doc and chunk['first_token'] == next_token
        assert shutil.disk_usage(out).free >= args.min_free_gib * GIB, 'free disk below reserve'
        base = root / 'chunks' / f"{chunk['chunk']:06d}"
        for name in ['codes.u32', f'residual_b{args.nbits}.u8', 'doclens.npy']:
            f = base / name
            assert f.stat().st_size == chunk['files'][name]['bytes']
            assert sha(f) == chunk['files'][name]['sha256']
        codes = np.fromfile(base / 'codes.u32', dtype='<u4')
        residual = np.fromfile(base / f'residual_b{args.nbits}.u8', dtype='u1').reshape(-1, 16 * args.nbits)
        lens = np.load(base / 'doclens.npy').astype(np.int64)
        assert np.array_equal(lens, lengths[next_doc:next_doc + chunk['documents']])
        assert len(codes) == len(residual) == chunk['tokens'] == int(lens.sum())
        owners = np.repeat(np.arange(next_doc, next_doc + len(lens), dtype=np.uint32), lens)
        if pages is not None:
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
        if docs is not None:
            token_slots = np.arange(len(codes)) - np.repeat(np.r_[0, np.cumsum(lens)[:-1]], lens)
            docs['tokens']['centroid'][owners, token_slots] = codes
            docs['tokens']['residual'][owners, token_slots] = residual
            assert np.array_equal(docs['tokens']['centroid'][owners, token_slots], codes)
            assert np.array_equal(docs['tokens']['residual'][owners, token_slots], residual)
        next_doc += len(lens)
        next_token += len(codes)
        validated.append(dict(chunk=chunk['chunk'], source_DONE_sha256=sha(base / 'DONE.json')))
        if chunk['chunk'] % 16 == 15:
            for store in ([] if pages is None else [pages]) + ([] if docs is None else [docs]):
                store.flush()
                if hasattr(store._mmap, 'madvise'):
                    store._mmap.madvise(mmap.MADV_DONTNEED)
        status(out, 'exporting', chunk=chunk['chunk'], documents=next_doc, tokens=next_token,
               elapsed_s=round(time.time() - started, 1), byte_readback_equal=True,
               free_gib=round(shutil.disk_usage(out).free / GIB, 1))
    assert next_doc == n and next_token == tokens and np.array_equal(cursor, counts)
    if pages is not None:
        pages.flush()
        del pages
    if docs is not None:
        docs.flush()
        del docs
    for name in ([] if args.document_only else ['cluster']) + (['document'] if args.with_document else []):
        s = stores[name]
        assert Path(s['path']).stat().st_size == s['bytes']
        s['sha256'] = sha(s['path'])
    if not args.no_text:
        assert sha(TEXT_STORE) == TEXT_SHA, 'reused text store changed on disk'
    plan.update(stores=stores, source_chunk_gates=validated, completed=time.time(),
                all_written_token_fields_readback_equal=True,
                elapsed_s=time.time() - started)
    save(out / 'EXPORT_COMPLETE.json', plan)
    status(out, 'export_complete', elapsed_s=round(time.time() - started, 1))
    print(json.dumps(dict(manifest=str(out / 'EXPORT_COMPLETE.json'), new_bytes=new_bytes,
                          page_count=pages_n, page_capacity=capacity,
                          public_page_shapes=shapes)))


if __name__ == '__main__':
    main()
