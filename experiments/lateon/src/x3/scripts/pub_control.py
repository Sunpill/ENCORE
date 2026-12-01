"""Control of this job's assignment path: the PUBLISHED codec applied to this job's embeddings.

The published geometry came from chunks of 8192 documents, this job's from chunks of 25000, so
the encoder saw different batches. If the embeddings and the assignment arithmetic are the same,
the published codec must give (nearly) the published cell counts and page geometry. That
separates "my pipeline differs" from "the codec training is not reproducible".
Reads the published run READ ONLY.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

PUB = Path('/encore/runs/lateon_pir_b_0924/work')
PUBLISHED = {
    'nq': dict(index=PUB / 'index_nq', pages={1: PUB / 'pages_nq_b1', 2: PUB / 'pages_nq_b2'},
               tokens=266464562, documents=2681468),
    'climate-fever': dict(index=PUB / 'index_climate-fever',
                          pages={1: PUB / 'pages_climate-fever_b1', 2: PUB / 'pages_climate-fever_b2'},
                          tokens=605272834, documents=5416593),
}
PAGE_BYTES, QUERY_MAXLEN = 65536, 32


def page_geometry(counts, nbits):
    capacity = (PAGE_BYTES - 8) // (8 + 16 * nbits)
    pages = (counts + capacity - 1) // capacity
    ordered = np.sort(pages)
    return dict(page_capacity=capacity, page_count=int(pages.sum()),
                max_pages_per_cell=int(pages.max()),
                fixed_page_batch={str(n): int(ordered[-min(QUERY_MAXLEN * n, len(counts)):].sum())
                                  for n in (1, 2, 4, 8)})


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--dataset', required=True)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--chunk-docs', type=int, default=25000)
    args = p.parse_args()
    ref = PUBLISHED[args.dataset]
    markers = sorted((args.root / 'assign_done').glob('*.json'))
    n_chunks = -(-ref['documents'] // args.chunk_docs)
    assert len(markers) == n_chunks, (len(markers), n_chunks)

    ref_counts = np.load(ref['index'] / 'cell_token_counts.npy').astype(np.int64)
    ref_doclens = np.load(ref['index'] / 'doclens.npy').astype(np.int64)
    cells = len(ref_counts)
    counts = np.zeros(cells, dtype=np.int64)
    codes_all, doclens = [], []
    for c in range(n_chunks):
        codes = np.fromfile(args.root / 'pub' / 'codes' / ('%06d.u32' % c), dtype='<u4')
        lens = np.load(args.root / 's20260915' / 'chunks' / ('%06d' % c) / 'doclens.npy').astype(np.int64)
        assert len(codes) == int(lens.sum())
        counts += np.bincount(codes, minlength=cells)
        codes_all.append(codes)
        doclens.append(lens)
    doclens = np.concatenate(doclens)
    codes_all = np.concatenate(codes_all)
    tokens = int(counts.sum())

    # per-token agreement cannot be checked (the published codes were deleted), but the published
    # per-chunk sha256 of codes.u32 survive: re-slice this job's codes on the published chunk grid
    published_manifest = json.loads((ref['index'] / 'chunks_manifest.json').read_text())
    offsets = np.r_[0, np.cumsum(doclens)]
    same_hash = same_tokens = 0
    for rec in published_manifest:
        lo = int(offsets[rec['first_doc']])
        hi = int(offsets[rec['first_doc'] + rec['documents']])
        same_tokens += int(hi - lo == rec['tokens'])
        digest = hashlib.sha256(codes_all[lo:hi].astype('<u4').tobytes()).hexdigest()
        same_hash += int(digest == rec['files']['codes.u32']['sha256'])

    diff = counts - ref_counts
    report = dict(
        dataset=args.dataset, codec='published codec.npz of lateon_pir_b_0924 (read only)',
        tokens=dict(measured=tokens, published=ref['tokens'], equal=tokens == ref['tokens']),
        documents=dict(measured=int(len(doclens)), published=ref['documents'],
                       equal=len(doclens) == ref['documents']),
        per_document_token_counts_equal=bool(np.array_equal(doclens, ref_doclens)),
        per_document_token_counts_differing=int((doclens != ref_doclens).sum())
        if len(doclens) == len(ref_doclens) else None,
        published_chunks=len(published_manifest),
        published_chunks_same_token_count=same_tokens,
        published_chunks_same_codes_sha256=same_hash,
        cell_counts=dict(cells=cells, identical=bool(np.array_equal(counts, ref_counts)),
                         cells_differing=int((diff != 0).sum()),
                         tokens_moved_lower_bound=int(np.abs(diff).sum() // 2),
                         tokens_moved_fraction_lower_bound=float(np.abs(diff).sum() / 2 / tokens),
                         max_abs_cell_difference=int(np.abs(diff).max()),
                         max_cell_measured=int(counts.max()), max_cell_published=int(ref_counts.max()),
                         empty_measured=int((counts == 0).sum()),
                         empty_published=int((ref_counts == 0).sum())),
        geometry={})
    for nbits in (1, 2):
        mine = page_geometry(counts, nbits)
        theirs_dir = np.load(ref['pages'][nbits] / 'page_directory.npz')
        theirs = page_geometry(theirs_dir['cell_token_counts'].astype(np.int64), nbits)
        assert np.array_equal(theirs_dir['cell_token_counts'].astype(np.int64), ref_counts)
        assert int(theirs_dir['cell_page_counts'].sum()) == theirs['page_count']
        report['geometry']['b%d' % nbits] = dict(measured=mine, published=theirs,
                                                 identical=mine == theirs)
    args.out.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
