"""Correctness gate for the exported page layout. Runs BEFORE any cost number is read.

Four independent checks, in a fresh process that only ever reads the finished store:
  A  headers      every page's (cell, length) equals the value derived from the public directory,
                  and the valid-slot total equals the token count.
  B  padding      every page's trailing padding bytes are zero, and every unused token slot in a
                  cell's last page is zero.
  C  full field   every one of the corpus's tokens is re-derived from the chunk sources and its
                  (docid, centroid, residual) is compared field-by-field against the store.
  D  recovery +   for a deterministic sample of cells, the cell's tokens are RECOVERED through the
     byte parity  layout (read its pages, honour the header length, concatenate) and compared to the
                  source; then each of those pages is rebuilt byte-for-byte from the source and
                  compared to the store's bytes with ==.
"""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from lateon_common import save, sha, status


def page_dtype(bits, page_bytes):
    token = np.dtype([('docid', '<u4'), ('centroid', '<u4'), ('residual', 'u1', (16 * bits,))])
    capacity = (page_bytes - 8) // token.itemsize
    return np.dtype([('cell', '<u4'), ('length', '<u4'), ('tokens', token, (capacity,)),
                     ('padding', 'u1', (page_bytes - 8 - capacity * token.itemsize,))])


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--export', type=Path, required=True, help='EXPORT_COMPLETE.json')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--sample-cells', type=int, default=256)
    p.add_argument('--seed', type=int, default=20260924)
    p.add_argument('--rehash-store', action='store_true')
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    started = time.time()
    manifest = json.loads(args.export.read_text())
    root = Path(manifest['source_index'])
    nbits, page_bytes = manifest['nbits'], manifest['page_bytes']
    store = manifest['stores']['cluster']
    directory = np.load(manifest['page_directory'])
    counts = directory['cell_token_counts'].astype(np.int64)
    page_counts = directory['cell_page_counts'].astype(np.int64)
    page_offsets = directory['cell_page_offsets'].astype(np.int64)
    assert sha(manifest['page_directory']) == manifest['page_directory_sha256']
    dtype = page_dtype(nbits, page_bytes)
    capacity = dtype['tokens'].shape[0]
    assert capacity == manifest['page_capacity'] and dtype.itemsize == page_bytes
    pages_n = manifest['page_count']
    assert Path(store['path']).stat().st_size == pages_n * page_bytes
    report = dict(export=str(args.export), nbits=nbits, page_bytes=page_bytes,
                  page_capacity=capacity, page_count=pages_n, cells=manifest['cells'],
                  token_count=manifest['token_count'], store=store['path'])
    if args.rehash_store:
        report['store_sha256_recomputed'] = sha(store['path'])
        report['store_sha256_matches_manifest'] = report['store_sha256_recomputed'] == store['sha256']
        assert report['store_sha256_matches_manifest']
    pages = np.memmap(store['path'], mode='r', dtype=dtype, shape=(pages_n,))
    raw = np.memmap(store['path'], mode='r', dtype=np.uint8, shape=(pages_n, page_bytes))

    # ---- A: headers -------------------------------------------------------------------------
    expect_cell = np.repeat(np.arange(manifest['cells'], dtype=np.uint32), page_counts)
    within = np.arange(pages_n) - page_offsets[expect_cell]
    expect_len = np.minimum(capacity, counts[expect_cell] - within * capacity)
    got_cell = np.array(pages['cell'])
    got_len = np.array(pages['length'])
    report['A_headers'] = dict(
        pages_checked=int(pages_n),
        cell_field_equal=bool(np.array_equal(got_cell, expect_cell)),
        length_field_equal=bool(np.array_equal(got_len, expect_len.astype(np.uint32))),
        valid_slot_total=int(got_len.sum()),
        valid_slot_total_equals_tokens=int(got_len.sum()) == manifest['token_count'],
        length_never_exceeds_capacity=bool(got_len.max() <= capacity),
        length_positive=bool(got_len.min() > 0) if pages_n else None)
    assert report['A_headers']['cell_field_equal'] and report['A_headers']['length_field_equal']
    assert report['A_headers']['valid_slot_total_equals_tokens']
    status(args.out, 'gate_A_done', elapsed_s=round(time.time() - started, 1))

    # ---- B: padding and unused slots --------------------------------------------------------
    pad_nonzero = 0
    tail_nonzero = 0
    pad_width = dtype['padding'].shape[0] if dtype['padding'].shape else 0
    slot_bytes = dtype['tokens'].base.itemsize
    block = 4096
    for start in range(0, pages_n, block):
        stop = min(pages_n, start + block)
        chunk = np.array(raw[start:stop])
        if pad_width:
            pad_nonzero += int(np.count_nonzero(chunk[:, page_bytes - pad_width:]))
        lens = got_len[start:stop].astype(np.int64)
        short = np.flatnonzero(lens < capacity)
        for j in short:
            begin = 8 + int(lens[j]) * slot_bytes
            end = page_bytes - pad_width
            if end > begin:
                tail_nonzero += int(np.count_nonzero(chunk[j, begin:end]))
    report['B_padding'] = dict(padding_bytes_per_page=int(pad_width),
                               nonzero_padding_bytes=pad_nonzero,
                               partial_pages=int((got_len < capacity).sum()),
                               nonzero_bytes_in_unused_slots=tail_nonzero,
                               all_zero=pad_nonzero == 0 and tail_nonzero == 0)
    assert report['B_padding']['all_zero']
    status(args.out, 'gate_B_done', elapsed_s=round(time.time() - started, 1))

    # ---- C: full-field equality for every token ---------------------------------------------
    chunks = json.loads((root / 'chunks_manifest.json').read_text())
    doclens = np.load(root / 'doclens.npy').astype(np.int64)
    cursor = np.zeros(manifest['cells'], dtype=np.int64)
    checked = 0
    next_doc = next_token = 0
    for chunk in chunks:
        base = root / 'chunks' / f"{chunk['chunk']:06d}"
        codes = np.fromfile(base / 'codes.u32', dtype='<u4')
        residual = np.fromfile(base / f'residual_b{nbits}.u8', dtype='u1').reshape(-1, 16 * nbits)
        lens = doclens[next_doc:next_doc + chunk['documents']]
        assert len(codes) == chunk['tokens'] == int(lens.sum())
        owners = np.repeat(np.arange(next_doc, next_doc + len(lens), dtype=np.uint32), lens)
        order = np.argsort(codes, kind='stable')
        sorted_codes = codes[order]
        boundaries = np.r_[0, np.flatnonzero(sorted_codes[1:] != sorted_codes[:-1]) + 1, len(codes)]
        ranks = np.arange(len(codes)) - np.repeat(boundaries[:-1], np.diff(boundaries))
        positions = cursor[sorted_codes] + ranks
        page_ids = page_offsets[sorted_codes] + positions // capacity
        slots = positions % capacity
        assert np.array_equal(pages['tokens']['docid'][page_ids, slots], owners[order])
        assert np.array_equal(pages['tokens']['centroid'][page_ids, slots], sorted_codes)
        assert np.array_equal(pages['tokens']['residual'][page_ids, slots], residual[order])
        cursor += np.bincount(codes, minlength=manifest['cells'])
        checked += len(codes)
        next_doc += len(lens)
        next_token += len(codes)
        if chunk['chunk'] % 32 == 0:
            status(args.out, 'gate_C', chunk=chunk['chunk'], tokens_checked=checked,
                   elapsed_s=round(time.time() - started, 1))
    assert next_token == manifest['token_count'] and np.array_equal(cursor, counts)
    report['C_full_field'] = dict(tokens_checked=checked, chunks=len(chunks),
                                  docid_centroid_residual_all_equal=True,
                                  cell_cursor_equals_public_counts=True)
    status(args.out, 'gate_C_done', elapsed_s=round(time.time() - started, 1))

    # ---- D: recovery through the layout + byte parity on sampled cells ----------------------
    rng = np.random.default_rng(args.seed)
    nonempty = np.flatnonzero(counts > 0)
    pick = set(rng.choice(nonempty, min(args.sample_cells, len(nonempty)), replace=False).tolist())
    pick.add(int(np.argmax(counts)))
    pick.add(int(nonempty[0]))
    pick.add(int(nonempty[-1]))
    pick = sorted(pick)
    lookup = {c: i for i, c in enumerate(pick)}
    gathered = [[] for _ in pick]
    next_doc = 0
    for chunk in chunks:
        base = root / 'chunks' / f"{chunk['chunk']:06d}"
        codes = np.fromfile(base / 'codes.u32', dtype='<u4')
        residual = np.fromfile(base / f'residual_b{nbits}.u8', dtype='u1').reshape(-1, 16 * nbits)
        lens = doclens[next_doc:next_doc + chunk['documents']]
        owners = np.repeat(np.arange(next_doc, next_doc + len(lens), dtype=np.uint32), lens)
        want = np.isin(codes, np.array(pick, dtype='<u4'))
        if want.any():
            sel = np.flatnonzero(want)
            # stable by code then by original order == the exporter's within-cell order
            sel = sel[np.argsort(codes[sel], kind='stable')]
            cs = codes[sel]
            edges = np.r_[0, np.flatnonzero(cs[1:] != cs[:-1]) + 1, len(cs)]
            for a, b in zip(edges[:-1], edges[1:]):
                idx = sel[a:b]
                gathered[lookup[int(codes[idx[0]])]].append(
                    (owners[idx].copy(), codes[idx].copy(), residual[idx].copy()))
        next_doc += len(lens)
    slot_dtype = dtype['tokens'].base
    recovered_tokens = byte_pages = 0
    for cell in pick:
        parts = gathered[lookup[cell]]
        docid = np.concatenate([x[0] for x in parts]) if parts else np.empty(0, '<u4')
        centroid = np.concatenate([x[1] for x in parts]) if parts else np.empty(0, '<u4')
        res = np.concatenate([x[2] for x in parts]) if parts else np.empty((0, 16 * nbits), 'u1')
        assert len(docid) == counts[cell], (cell, len(docid), counts[cell])
        lo, hi = int(page_offsets[cell]), int(page_offsets[cell + 1])
        # recover through the layout: read the cell's pages, trust only the header length
        got_d, got_c, got_r = [], [], []
        for pid in range(lo, hi):
            length = int(pages[pid]['length'])
            assert int(pages[pid]['cell']) == cell
            got_d.append(np.array(pages[pid]['tokens']['docid'][:length]))
            got_c.append(np.array(pages[pid]['tokens']['centroid'][:length]))
            got_r.append(np.array(pages[pid]['tokens']['residual'][:length]))
        got_d = np.concatenate(got_d) if got_d else np.empty(0, '<u4')
        got_c = np.concatenate(got_c) if got_c else np.empty(0, '<u4')
        got_r = np.concatenate(got_r) if got_r else np.empty((0, 16 * nbits), 'u1')
        assert np.array_equal(got_d, docid) and np.array_equal(got_c, centroid)
        assert np.array_equal(got_r, res)
        assert np.all(got_c == cell)
        recovered_tokens += len(docid)
        # byte parity: rebuild each page of this cell from the source and compare raw bytes
        for k, pid in enumerate(range(lo, hi)):
            length = min(capacity, int(counts[cell]) - k * capacity)
            rebuilt = np.zeros(1, dtype=dtype)
            rebuilt['cell'] = cell
            rebuilt['length'] = length
            tok = np.zeros(capacity, dtype=slot_dtype)
            piece = slice(k * capacity, k * capacity + length)
            tok['docid'][:length] = docid[piece]
            tok['centroid'][:length] = centroid[piece]
            tok['residual'][:length] = res[piece]
            rebuilt['tokens'][0] = tok
            assert rebuilt.tobytes() == bytes(raw[pid]), ('byte parity', cell, pid)
            byte_pages += 1
    report['D_recovery'] = dict(cells_sampled=len(pick), tokens_recovered_through_layout=recovered_tokens,
                                recovered_full_field_equal=True, pages_byte_compared=byte_pages,
                                pages_byte_equal=byte_pages,
                                max_count_cell_included=True, byte_parity_all_equal=True)
    report['status'] = 'PASS'
    report['elapsed_s'] = time.time() - started
    report['scope'] = ('Independent re-read of the finished store. A/B/C cover every page and every '
                       'token; D recovers a deterministic sample of whole clusters through the layout '
                       'and compares raw page bytes. No cost number is read before this passes.')
    args.out.mkdir(parents=True, exist_ok=True)
    save(args.out / 'LAYOUT_GATE.json', report)
    print(json.dumps({k: v for k, v in report.items() if k != 'scope'}, indent=2))


if __name__ == '__main__':
    main()
