"""LateOn NQ padded-page geometry from THIS session's own codebook, as a reproducibility check.

The other session owns the LateOn export and the LateOn PIR measurement. This computes the same
public geometry from an independently trained codebook over an independent encode of the same
corpus, so the Stage-1 bucket count the paper will print comes with a measured spread instead of a
single run's value.

The two codebooks were trained from the identical sample rows (sample_doc_rows.npy sha256
218a5332..., byte-identical in both sessions and to the published ColBERTv2 NQ codebook) with the
identical recipe, seed and iteration count, and they still differ, because faiss spherical k-means
at 131,072 centroids on a GPU is not bit-reproducible. Everything downstream of the centroid table
- the per-cell token counts, the per-cell page counts, fixed_page_batch, the bucket count - moves
with it. That spread is what this quantifies.

Input: the per-shard cell_token_counts accumulated by count_cells.py during the quality-control
encode. Only public geometry is derived; no store was built and no PIR byte was measured here.
"""
import argparse, hashlib, json, math, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, '/encore/runs/pir_completion_0916/source')
from run_inspire_nq_batch import build_directory

PAGE_BYTES, HEADER, QUERY_MAXLEN = 65536, 8, 32
PUBLISHED_TOKENS = 266464562
PUBLISHED_DOCS = 2681468


def public_dim0(records, width):
    limbs = (width * 8 + 14) // 15
    balanced = math.isqrt(records * limbs - 1) + 1
    target = max(2048, min(records, balanced))
    return 1 << (target - 1).bit_length()


def top_bucket(records, buckets):
    d = build_directory(records, buckets)
    i = max(range(len(d)), key=lambda k: len(d[k]))
    ids = d[i]
    del d
    return i, ids


ap = argparse.ArgumentParser()
ap.add_argument('--counts-dir', type=Path, required=True)
ap.add_argument('--shards', type=int, default=6)
ap.add_argument('--other-exports', type=Path, nargs='*', default=[])
ap.add_argument('--out', type=Path, required=True)
a = ap.parse_args()

parts = []
for j in range(a.shards):
    p = a.counts_dir / ('shard_%02d.npy' % j)
    assert p.exists(), 'missing %s' % p
    parts.append(np.load(p).astype(np.int64))
counts = np.sum(parts, axis=0)
cells = len(counts)
tokens = int(counts.sum())

mine = {}
for nbits in (1, 2):
    slot = 4 + (4 + 16 * nbits)
    capacity = (PAGE_BYTES - HEADER) // slot
    page_counts = (counts + capacity - 1) // capacity
    pages = int(page_counts.sum())
    rows = []
    for probe in (1, 2, 4, 8):
        upper = min(QUERY_MAXLEN * probe, cells)
        batch = int(np.sort(page_counts)[-upper:].sum())
        buckets = math.ceil(1.5 * batch)
        idx, ids = top_bucket(pages, buckets)
        rows.append(dict(nprobe=probe, max_selected_unique_cells=upper, fixed_page_batch=batch,
                         stage1_buckets=buckets, measured_bucket_index=idx,
                         bucket_records=len(ids), dim0=public_dim0(len(ids), PAGE_BYTES),
                         directory_sha256=hashlib.sha256(ids.tobytes()).hexdigest()))
    mine[nbits] = dict(page_capacity=capacity, page_count=pages,
                       max_pages_per_cell=int(page_counts.max()),
                       cluster_store_bytes=pages * PAGE_BYTES,
                       page_padding_bytes=pages * PAGE_BYTES - pages * HEADER - tokens * slot,
                       shapes=rows)

out = dict(
    this_session=dict(
        cells=cells, tokens=tokens, cell_capacity=int(counts.max()),
        nonempty_cells=int((counts > 0).sum()), empty_cells=int((counts == 0).sum()),
        tokens_reproduce_published=(tokens == PUBLISHED_TOKENS),
        published_tokens=PUBLISHED_TOKENS,
        tokens_per_document=tokens / PUBLISHED_DOCS,
        codebook='this session, work/index/codec.npz',
        per_nbits=mine),
    comparison={})

for path in a.other_exports:
    if not path.exists():
        out['comparison'][str(path)] = 'MISSING when this ran'
        continue
    m = json.loads(path.read_text())
    nb = m['nbits']
    theirs = {s['nprobe']: s['fixed_page_batch'] for s in m.get('public_page_shapes', [])}
    rows = []
    for r in mine[nb]['shapes']:
        t = theirs.get(r['nprobe'])
        rows.append(dict(nprobe=r['nprobe'],
                         this_session_fixed_page_batch=r['fixed_page_batch'],
                         other_session_fixed_page_batch=t,
                         relative_difference=(round(r['fixed_page_batch'] / t - 1, 6) if t else None),
                         this_session_stage1_buckets=r['stage1_buckets'],
                         other_session_stage1_buckets=(math.ceil(1.5 * t) if t else None)))
    out['comparison']['nbits%d' % nb] = dict(
        other_export=str(path),
        other_tokens=m['token_count'], this_tokens=tokens,
        tokens_identical=(m['token_count'] == tokens),
        other_cells=m['cells'], other_page_count=m['page_count'],
        this_page_count=mine[nb]['page_count'],
        page_count_relative_difference=round(mine[nb]['page_count'] / m['page_count'] - 1, 6),
        other_cell_capacity=m['cell_capacity'], this_cell_capacity=int(counts.max()),
        shapes=rows)

out['labels'] = dict(
    MEASURED='the per-cell token counts (faiss GpuIndexFlatIP argmax over every token of the '
             'corpus, accumulated during this session\'s encode) and the total token count.',
    ARITHMETIC_OVER_MEASURED='page counts, fixed_page_batch, bucket counts, bucket record counts, '
                             'dim0, store sizes.',
    UNMEASURED='no PIR request or response was executed in this file. The LateOn per-bucket byte '
               'lengths belong to the other session.')
out['why'] = ('Two independent runs of the same codebook recipe on the same sample produced '
              'different centroid tables, so this reports how far the public padded-page geometry '
              'moves between them. A difference here is codebook nondeterminism, not a difference '
              'between models: both sessions encode the same corpus with the same LateOn snapshot '
              'and got the same token count.')
a.out.write_text(json.dumps(out, indent=2) + '\n')
print(json.dumps(dict(tokens=tokens, tokens_ok=out['this_session']['tokens_reproduce_published'],
                      cell_capacity=out['this_session']['cell_capacity'],
                      per_nbits={nb: dict(page_count=v['page_count'],
                                          shapes=[{k: s[k] for k in ('nprobe', 'fixed_page_batch',
                                                                     'stage1_buckets', 'bucket_records')}
                                                  for s in v['shapes']])
                                 for nb, v in mine.items()},
                      comparison=out['comparison']), indent=2))
