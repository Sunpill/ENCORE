"""Stage-1 page store of one (run, nbits): 64 KiB cluster-preserving pages.

Geometry and the write loop are those of
pir_completion_0916/source/export_native_pages_fast.py
(layout native_fixed_pages_parameterized_v2):
  page = 8-byte header (cell u4, length u4) + floor((page_bytes-8)/(8+16*nbits)) token slots + zeros
  token slot = (docid u4, centroid u4, residual 16*nbits bytes)
  pages never mix cells; a cell owns ceil(tokens_in_cell / capacity) consecutive pages
  public page budget for nprobe = sum of the largest min(query_maxlen*nprobe, cells) page counts
Only the cluster store is written. The document and text stores do not depend on the codebook
geometry (record count and record width are fixed by the corpus and nbits), so they are not rebuilt.
"""
import argparse
import json
import mmap
from pathlib import Path
import shutil
import time

import numpy as np

from cx_common import FLOOR_GIB, GIB, read, save, sha


def page_dtype(bits, page_bytes):
    token = np.dtype([('docid', '<u4'), ('centroid', '<u4'), ('residual', 'u1', (16 * bits,))])
    capacity = (page_bytes - 8) // token.itemsize
    return np.dtype([('cell', '<u4'), ('length', '<u4'), ('tokens', token, (capacity,)),
                     ('padding', 'u1', (page_bytes - 8 - capacity * token.itemsize,))])


def status(out, phase, **extra):
    state = dict(phase=phase, time=time.time(), **extra)
    save(Path(out) / 'STATUS.json', state)
    print(json.dumps(state), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--index', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--nbits', type=int, choices=[1, 2], required=True)
    p.add_argument('--page-bytes', type=int, default=65536)
    p.add_argument('--directory-only', action='store_true')
    args = p.parse_args()
    root, out = args.index.resolve(), args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    assert args.page_bytes in [16384, 32768, 65536, 131072]
    started = time.time()
    inputs, done = read(root / 'INPUTS.json'), read(root / 'ENCODE_COMPLETE.json')
    assert sha(root / 'chunks_manifest.json') == done['manifest_sha256']
    chunks = read(root / 'chunks_manifest.json')
    counts = np.load(root / 'cell_token_counts.npy').astype(np.int64)
    assert np.array_equal(np.diff(np.load(root / 'inverted_offsets.npy')), counts)
    offsets = np.load(root / 'document_offsets.npy').astype(np.int64)
    lengths = np.diff(offsets)
    n, cells, tokens = done['documents'], len(counts), done['tokens']
    maxlen, qmaxlen = inputs['model']['doc_maxlen'], inputs['model']['query_maxlen']
    assert len(offsets) == n + 1 and offsets[0] == 0 and offsets[-1] == tokens == int(counts.sum())
    assert np.all((lengths > 0) & (lengths <= maxlen))
    dtype = page_dtype(args.nbits, args.page_bytes)
    capacity = dtype['tokens'].shape[0]
    assert dtype.itemsize == args.page_bytes
    page_counts = (counts + capacity - 1) // capacity
    page_offsets = np.r_[0, np.cumsum(page_counts)]
    pages_n = int(page_offsets[-1])
    native_bytes = 4 + 16 * args.nbits
    stores = dict(cluster=dict(records=pages_n, record_bytes=args.page_bytes,
                               path=str(out / 'cluster_pages.bin'), bytes=pages_n * args.page_bytes),
                  document=dict(records=n, record_bytes=4 + maxlen * native_bytes,
                                bytes=n * (4 + maxlen * native_bytes), built=False),
                  text=dict(records=n, record_bytes=2048, bytes=n * 2048, built=False))
    new_bytes = 0 if args.directory_only else stores['cluster']['bytes']
    assert shutil.disk_usage(out).free > new_bytes + FLOOR_GIB * GIB, 'free disk below the 80 GiB floor'
    shapes = [dict(nprobe=probe, max_selected_unique_cells=min(qmaxlen * probe, cells),
                   fixed_page_batch=int(np.sort(page_counts)[-min(qmaxlen * probe, cells):].sum()))
              for probe in [1, 2, 4, 8]]
    plan = dict(layout='native_fixed_pages_parameterized_v2', model='colbert-ir/colbertv2.0',
                dataset=inputs['dataset'], run=inputs['cli']['run'], seed=inputs['cli']['seed'],
                nbits=args.nbits, dimension=128, documents=n, cells=cells, token_count=tokens,
                doc_maxlen=maxlen, query_maxlen=qmaxlen, cell_capacity=int(counts.max()),
                page_capacity=capacity, page_bytes=args.page_bytes, page_header_bytes=8,
                page_count=pages_n, max_pages_per_cell=int(page_counts.max()),
                min_pages_per_cell=int(page_counts.min()), nonempty_cells=int((counts > 0).sum()),
                page_padding_bytes=pages_n * args.page_bytes - pages_n * 8 - tokens * (native_bytes + 4),
                native_token_bytes=native_bytes, cluster_slot_bytes=native_bytes + 4,
                cluster_native_payload_bytes=tokens * native_bytes, cluster_doc_ID_payload_bytes=tokens * 4,
                stores=stores, public_page_shapes=shapes, source_index=str(root),
                source_INPUTS_sha256=sha(root / 'INPUTS.json'),
                source_ENCODE_COMPLETE_sha256=sha(root / 'ENCODE_COMPLETE.json'),
                codec_sha256=sha(root / 'codec.npz'), script_sha256=sha(__file__),
                write_loop_source='pir_completion_0916/source/export_native_pages_fast.py')
    np.savez(out / 'page_directory.npz', cell_token_counts=counts,
             cell_page_counts=page_counts, cell_page_offsets=page_offsets)
    plan.update(page_directory=str(out / 'page_directory.npz'),
                page_directory_sha256=sha(out / 'page_directory.npz'))
    save(out / 'PLAN.json', plan)
    if args.directory_only:
        save(out / 'EXPORT_COMPLETE.json', plan | dict(store_built=False, completed=time.time()))
        print(json.dumps(dict(page_count=pages_n, public_page_shapes=shapes)), flush=True)
        return
    pages = np.memmap(stores['cluster']['path'], mode='w+', dtype=dtype, shape=(pages_n,))
    page_cells = np.repeat(np.arange(cells, dtype=np.uint32), page_counts)
    pages['cell'] = page_cells
    pages['length'] = np.minimum(capacity, counts[page_cells] - (np.arange(pages_n) - page_offsets[page_cells]) * capacity)
    cursor = np.zeros(cells, dtype=np.int64)
    validated = []
    next_doc = next_token = 0
    for chunk in chunks:
        assert chunk['first_doc'] == next_doc and chunk['first_token'] == next_token
        assert shutil.disk_usage(out).free >= FLOOR_GIB * GIB, 'free disk below the 80 GiB floor'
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
        order = np.argsort(codes, kind='stable')
        sorted_codes = codes[order]
        boundaries = np.r_[0, np.flatnonzero(sorted_codes[1:] != sorted_codes[:-1]) + 1, len(codes)]
        # Stable within-cell positions preserve the existing native token order.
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
        next_doc += len(lens)
        next_token += len(codes)
        validated.append(dict(chunk=chunk['chunk'], source_DONE_sha256=sha(base / 'DONE.json')))
        if chunk['chunk'] % 16 == 15:
            pages.flush()
            if hasattr(pages._mmap, 'madvise'):
                pages._mmap.madvise(mmap.MADV_DONTNEED)
        if chunk['chunk'] % 32 == 0:
            status(out, 'exporting', chunk=chunk['chunk'], documents=next_doc, tokens=next_token,
                   elapsed_s=round(time.time() - started, 1), byte_readback_equal=True,
                   free_gib=round(shutil.disk_usage(out).free / GIB, 1))
    assert next_doc == n and next_token == tokens and np.array_equal(cursor, counts)
    pages.flush()
    del pages
    store = stores['cluster']
    assert Path(store['path']).stat().st_size == store['bytes']
    store['sha256'] = sha(store['path'])
    plan.update(stores=stores, source_chunk_gates=validated, completed=time.time(), store_built=True,
                all_written_token_fields_readback_equal=True, elapsed_s=time.time() - started)
    save(out / 'EXPORT_COMPLETE.json', plan)
    status(out, 'export_complete', elapsed_s=round(time.time() - started, 1))
    print(json.dumps(dict(manifest=str(out / 'EXPORT_COMPLETE.json'), new_bytes=new_bytes, page_count=pages_n,
                          page_capacity=capacity, public_page_shapes=shapes)), flush=True)


if __name__ == '__main__':
    main()
