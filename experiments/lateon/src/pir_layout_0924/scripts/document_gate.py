"""Correctness gate for the Stage-2 document store. Same shape as layout_gate.py, for the
per-document record store: A length headers, B zero fill past the document's own length,
C every token's (centroid, residual) against the chunk sources, D recovery through the layout plus
raw-byte parity on a deterministic sample of documents.
"""
import argparse
import json
from pathlib import Path
import time

import numpy as np

from lateon_common import save, sha, status


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--export', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--sample-docs', type=int, default=4096)
    p.add_argument('--seed', type=int, default=20260924)
    p.add_argument('--rehash-store', action='store_true')
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    started = time.time()
    manifest = json.loads(args.export.read_text())
    root = Path(manifest['source_index'])
    nbits, maxlen = manifest['nbits'], manifest['doc_maxlen']
    store = manifest['stores']['document']
    n = store['records']
    slot = np.dtype([('centroid', '<u4'), ('residual', 'u1', (16 * nbits,))])
    dtype = np.dtype([('length', '<u4'), ('tokens', slot, (maxlen,))])
    assert dtype.itemsize == store['record_bytes'], (dtype.itemsize, store['record_bytes'])
    W = store['record_bytes']
    assert Path(store['path']).stat().st_size == n * W
    doclens = np.load(root / 'doclens.npy').astype(np.int64)
    assert len(doclens) == n
    report = dict(export=str(args.export), nbits=nbits, documents=n, record_bytes=W,
                  doc_maxlen=maxlen, store=store['path'], token_count=manifest['token_count'])
    if args.rehash_store:
        report['store_sha256_recomputed'] = sha(store['path'])
        report['store_sha256_matches_manifest'] = report['store_sha256_recomputed'] == store['sha256']
        assert report['store_sha256_matches_manifest']
    docs = np.memmap(store['path'], mode='r', dtype=dtype, shape=(n,))
    raw = np.memmap(store['path'], mode='r', dtype=np.uint8, shape=(n, W))

    # ---- A: length headers -------------------------------------------------------------------
    got = np.array(docs['length'])
    report['A_length_headers'] = dict(documents_checked=int(n),
                                      equal=bool(np.array_equal(got, doclens.astype(np.uint32))),
                                      sum_equals_tokens=int(got.sum()) == manifest['token_count'],
                                      max=int(got.max()), min=int(got.min()))
    assert report['A_length_headers']['equal'] and report['A_length_headers']['sum_equals_tokens']
    status(args.out, 'docgate_A_done', elapsed_s=round(time.time() - started, 1))

    # ---- B: everything past the document's own length is zero --------------------------------
    nonzero = 0
    block = 2048
    cols = np.arange(W)
    for start in range(0, n, block):
        stop = min(n, start + block)
        chunk = np.array(raw[start:stop])
        tail_from = 4 + doclens[start:stop] * slot.itemsize
        mask = cols[None, :] >= tail_from[:, None]
        nonzero += int(np.count_nonzero(chunk[mask]))
        if start % (block * 128) == 0:
            status(args.out, 'docgate_B', document=start, elapsed_s=round(time.time() - started, 1))
    report['B_zero_fill'] = dict(nonzero_bytes_past_length=nonzero, all_zero=nonzero == 0,
                                 slot_bytes=int(slot.itemsize))
    assert report['B_zero_fill']['all_zero']
    status(args.out, 'docgate_B_done', elapsed_s=round(time.time() - started, 1))

    # ---- C: every token's fields --------------------------------------------------------------
    chunks = json.loads((root / 'chunks_manifest.json').read_text())
    checked = 0
    next_doc = 0
    for chunk in chunks:
        base = root / 'chunks' / f"{chunk['chunk']:06d}"
        codes = np.fromfile(base / 'codes.u32', dtype='<u4')
        residual = np.fromfile(base / f'residual_b{nbits}.u8', dtype='u1').reshape(-1, 16 * nbits)
        lens = doclens[next_doc:next_doc + chunk['documents']]
        assert len(codes) == chunk['tokens'] == int(lens.sum())
        owners = np.repeat(np.arange(next_doc, next_doc + len(lens), dtype=np.int64), lens)
        token_slots = np.arange(len(codes)) - np.repeat(np.r_[0, np.cumsum(lens)[:-1]], lens)
        assert np.array_equal(docs['tokens']['centroid'][owners, token_slots], codes)
        assert np.array_equal(docs['tokens']['residual'][owners, token_slots], residual)
        checked += len(codes)
        next_doc += len(lens)
        if chunk['chunk'] % 32 == 0:
            status(args.out, 'docgate_C', chunk=chunk['chunk'], tokens_checked=checked,
                   elapsed_s=round(time.time() - started, 1))
    assert next_doc == n and checked == manifest['token_count']
    report['C_full_field'] = dict(tokens_checked=checked, chunks=len(chunks),
                                  centroid_residual_all_equal=True)
    status(args.out, 'docgate_C_done', elapsed_s=round(time.time() - started, 1))

    # ---- D: recovery + byte parity on sampled documents --------------------------------------
    rng = np.random.default_rng(args.seed)
    pick = set(rng.choice(n, min(args.sample_docs, n), replace=False).tolist())
    pick |= {0, n - 1, int(np.argmax(doclens)), int(np.argmin(doclens))}
    pick = sorted(pick)
    want = np.zeros(n, dtype=bool)
    want[pick] = True
    source = {}
    next_doc = 0
    for chunk in chunks:
        lo, hi = next_doc, next_doc + chunk['documents']
        next_doc = hi
        if not want[lo:hi].any():
            continue
        base = root / 'chunks' / f"{chunk['chunk']:06d}"
        codes = np.fromfile(base / 'codes.u32', dtype='<u4')
        residual = np.fromfile(base / f'residual_b{nbits}.u8', dtype='u1').reshape(-1, 16 * nbits)
        lens = doclens[lo:hi]
        offs = np.r_[0, np.cumsum(lens)]
        for j in np.flatnonzero(want[lo:hi]):
            a, b = int(offs[j]), int(offs[j + 1])
            source[lo + int(j)] = (codes[a:b].copy(), residual[a:b].copy())
    recovered = byte_equal = 0
    for d in pick:
        codes, residual = source[d]
        length = int(docs[d]['length'])
        assert length == len(codes) == doclens[d]
        # recover through the layout: trust only the record's own length header
        assert np.array_equal(np.array(docs[d]['tokens']['centroid'][:length]), codes)
        assert np.array_equal(np.array(docs[d]['tokens']['residual'][:length]), residual)
        recovered += length
        rebuilt = np.zeros(1, dtype=dtype)
        rebuilt['length'] = length
        tok = np.zeros(maxlen, dtype=slot)
        tok['centroid'][:length] = codes
        tok['residual'][:length] = residual
        rebuilt['tokens'][0] = tok
        assert rebuilt.tobytes() == bytes(raw[d]), ('byte parity', d)
        byte_equal += 1
    report['D_recovery'] = dict(documents_sampled=len(pick), tokens_recovered_through_layout=recovered,
                                recovered_full_field_equal=True, records_byte_compared=byte_equal,
                                records_byte_equal=byte_equal, byte_parity_all_equal=True,
                                longest_and_shortest_document_included=True)
    report['status'] = 'PASS'
    report['elapsed_s'] = time.time() - started
    report['scope'] = ('Independent re-read of the finished per-document store. A/B/C cover every '
                       'document and every token; D recovers sampled records through the layout and '
                       'compares raw record bytes.')
    save(args.out / 'DOCUMENT_GATE.json', report)
    print(json.dumps({k: v for k, v in report.items() if k != 'scope'}, indent=2))


if __name__ == '__main__':
    main()
