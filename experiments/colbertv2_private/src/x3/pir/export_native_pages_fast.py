import argparse
import hashlib
import json
import mmap
from pathlib import Path
import shutil
import time

import numpy as np


def read(path):
    return json.loads(Path(path).read_text())


def save(path, value):
    Path(path).write_text(json.dumps(value, indent=2) + '\n')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def page_dtype(bits, page_bytes):
    token = np.dtype([('docid', '<u4'), ('centroid', '<u4'), ('residual', 'u1', (16 * bits,))])
    capacity = (page_bytes - 8) // token.itemsize
    return np.dtype([('cell', '<u4'), ('length', '<u4'), ('tokens', token, (capacity,)),
                     ('padding', 'u1', (page_bytes - 8 - capacity * token.itemsize,))])


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--reuse-manifest', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--nbits', type=int, choices=[1, 2], required=True)
    p.add_argument('--page-bytes', type=int, default=65536)
    p.add_argument('--min-free-gib', type=float, default=60)
    args = p.parse_args()
    previous = read(args.reuse_manifest)
    root = Path(previous['source_index'])
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    assert args.page_bytes in [16384, 32768, 65536, 131072]
    started = time.time()
    inputs, done = read(root / 'INPUTS.json'), read(root / 'ENCODE_COMPLETE.json')
    assert sha(root / 'INPUTS.json') == previous['source_INPUTS_sha256']
    assert sha(root / 'ENCODE_COMPLETE.json') == previous['source_ENCODE_COMPLETE_sha256']
    assert sha(root / 'chunks_manifest.json') == done['manifest_sha256']
    assert sha(previous['page_directory']) == previous['page_directory_sha256']
    assert sha(previous['codec']) == previous['codec_sha256']
    assert sha(previous['queries']) == previous['queries_sha256']
    counts = np.load(previous['page_directory'])['cell_token_counts'].astype(np.int64)
    offsets = np.load(root / 'document_offsets.npy').astype(np.int64)
    lengths = np.diff(offsets)
    chunks = read(root / 'chunks_manifest.json')
    n, cells, tokens = done['documents'], previous['cells'], done['tokens']
    maxlen = inputs['model']['doc_maxlen']
    assert n == previous['documents'] and len(offsets) == n + 1
    assert offsets[0] == 0 and offsets[-1] == tokens == int(counts.sum())
    assert np.all((lengths > 0) & (lengths <= maxlen))
    assert np.array_equal(np.diff(np.load(root / 'inverted_offsets.npy')), counts)
    dtype = page_dtype(args.nbits, args.page_bytes)
    capacity = dtype['tokens'].shape[0]
    page_counts = (counts + capacity - 1) // capacity
    page_offsets = np.r_[0, np.cumsum(page_counts)]
    pages_n = int(page_offsets[-1])
    native_bytes = 4 + 16 * args.nbits
    reuse_docs = args.nbits == previous['nbits']
    stores = dict(cluster=dict(records=pages_n, record_bytes=args.page_bytes,
                               path=str(out / 'cluster_pages.bin'), bytes=pages_n * args.page_bytes),
                  document=dict(previous['stores']['document']) if reuse_docs else
                  dict(records=n, record_bytes=4 + maxlen * native_bytes,
                       path=str(out / 'document.bin'), bytes=n * (4 + maxlen * native_bytes)),
                  text=dict(previous['stores']['text']))
    assert stores['text']['records'] == n and stores['text']['record_bytes'] == 2048
    for name in ['text'] + (['document'] if reuse_docs else []):
        s = stores[name]
        assert Path(s['path']).stat().st_size == s['bytes'] and sha(s['path']) == s['sha256']
    new_bytes = stores['cluster']['bytes'] + (0 if reuse_docs else stores['document']['bytes'])
    assert shutil.disk_usage(out).free > new_bytes + args.min_free_gib * (1 << 30)
    plan = {k: v for k, v in previous.items() if k not in
            ['stores', 'completed', 'source_chunk_gates', 'script_sha256', 'doclens']}
    plan.update(layout='native_fixed_pages_parameterized_v2', nbits=args.nbits, page_capacity=capacity,
                page_bytes=args.page_bytes, page_count=pages_n, max_pages_per_cell=int(page_counts.max()),
                native_token_bytes=native_bytes, cluster_slot_bytes=native_bytes + 4,
                cluster_native_payload_bytes=tokens * native_bytes, cluster_doc_ID_payload_bytes=tokens * 4,
                page_padding_bytes=pages_n * args.page_bytes - pages_n * 8 - tokens * (native_bytes + 4),
                stores=stores, total_store_logical_bytes=sum(s['bytes'] for s in stores.values()),
                new_store_logical_bytes=new_bytes, reuse_manifest=str(args.reuse_manifest),
                reuse_manifest_sha256=sha(args.reuse_manifest), script_sha256=sha(__file__),
                global_max_cluster_variant=dict(records=cells, record_bytes=4 + int(counts.max()) * (native_bytes + 4),
                    bytes=cells * (4 + int(counts.max()) * (native_bytes + 4)), no_tokens_pruned=True),
                public_page_shapes=[dict(nprobe=probe, max_selected_unique_cells=min(inputs['model']['query_maxlen'] * probe, cells),
                    fixed_page_batch=int(np.sort(page_counts)[-min(inputs['model']['query_maxlen'] * probe, cells):].sum()))
                    for probe in [1, 2, 4]],
                scope='Lossless reblocking of all native residual tokens; no re-encoding, truncation, pruning, or quality rerun. Fixed public page budget and dummy queries are required by the consumer.')
    np.savez(out / 'page_directory.npz', cell_token_counts=counts,
             cell_page_counts=page_counts, cell_page_offsets=page_offsets)
    plan.update(page_directory=str(out / 'page_directory.npz'),
                page_directory_sha256=sha(out / 'page_directory.npz'))
    save(out / 'PLAN.json', plan)
    pages = np.memmap(stores['cluster']['path'], mode='w+', dtype=dtype, shape=(pages_n,))
    page_cells = np.repeat(np.arange(cells, dtype=np.uint32), page_counts)
    pages['cell'] = page_cells
    pages['length'] = np.minimum(capacity, counts[page_cells] - (np.arange(pages_n) - page_offsets[page_cells]) * capacity)
    docs = None
    if not reuse_docs:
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
        assert shutil.disk_usage(out).free >= args.min_free_gib * (1 << 30)
        base = root / 'chunks' / f"{chunk['chunk']:06d}"
        names = ['codes.u32', f'residual_b{args.nbits}.u8', 'doclens.npy']
        for name in names:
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
            for store in [pages] + ([] if docs is None else [docs]):
                store.flush()
                if hasattr(store._mmap, 'madvise'):
                    store._mmap.madvise(mmap.MADV_DONTNEED)
        save(out / 'STATUS.json', dict(phase='exporting', chunk=chunk['chunk'], documents=next_doc,
              tokens=next_token, elapsed_s=time.time() - started, byte_readback_equal=True))
    assert next_doc == n and next_token == tokens and np.array_equal(cursor, counts)
    pages.flush()
    del pages
    if docs is not None:
        docs.flush()
        del docs
    for name in ['cluster'] + ([] if reuse_docs else ['document']):
        s = stores[name]
        assert Path(s['path']).stat().st_size == s['bytes']
        s['sha256'] = sha(s['path'])
    plan.update(stores=stores, source_chunk_gates=validated, completed=time.time(),
                all_written_token_fields_readback_equal=True,
                doclens=previous['doclens'])
    save(out / 'EXPORT_COMPLETE.json', plan)
    save(out / 'STATUS.json', dict(phase='complete', elapsed_s=time.time() - started))
    print(json.dumps(dict(manifest=str(out / 'EXPORT_COMPLETE.json'), new_bytes=new_bytes)))


if __name__ == '__main__':
    main()
