"""Public Stage-1 geometry of one page layout: fixed_page_batch, PBC buckets, the
maximum-occupancy bucket and its dim0, for nprobe 1/2/4/8.

The bucket rule and the dim0 rule are the harness's own, imported (not re-implemented) from
  pir_completion_0916/source/run_inspire_nq_batch.py  build_directory
  pir_completion_0916/source/parallel_pir.py          public_dim0
exactly as lateon_pir_b_0924/scripts/build_plan.py does.

Per-bucket message lengths are NOT measured here. They were measured by the published run for
the shape (dim0 2048, record 65,536 B): request 311,296 B, response 221,184 B, identical over
all eight published cluster cases. This script only verifies whether each case still has that
shape; a case with another shape is flagged and gets no byte figure.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np

COMMON = Path('/encore/runs/pir_completion_0916')
sys.path.insert(0, str(COMMON / 'source'))
from run_inspire_nq_batch import build_directory  # noqa: E402
from parallel_pir import public_dim0  # noqa: E402

PAGE_BYTES, QUERY_MAXLEN = 65536, 32
MEASURED_SHAPE = dict(dim0=2048, record_bytes=65536, request=311296, response=221184,
                      source='lateon_pir_b_0924, 16 cluster cases, min = mean = max')
MIB = 1 << 20


def bucket_geometry(records, buckets, record_bytes):
    dirs = build_directory(records, buckets)
    sizes = [len(d) for d in dirs]
    bucket = max(range(len(dirs)), key=lambda i: len(dirs[i]))
    ids = dirs[bucket]
    return dict(buckets=buckets, bucket=bucket, records=len(ids),
                directory_sha256=hashlib.sha256(ids.tobytes()).hexdigest(),
                dim0=public_dim0(len(ids), record_bytes), record_bytes=record_bytes,
                occupancy=dict(max=int(max(sizes)), min=int(min(sizes)), mean=float(np.mean(sizes))))


def stage1(counts, nbits, nprobes=(1, 2, 4, 8)):
    counts = counts.astype(np.int64)
    capacity = (PAGE_BYTES - 8) // (8 + 16 * nbits)
    pages = (counts + capacity - 1) // capacity
    page_count = int(pages.sum())
    ordered = np.sort(pages)
    rows = []
    for nprobe in nprobes:
        selected = min(QUERY_MAXLEN * nprobe, len(counts))
        batch = int(ordered[-selected:].sum())
        g = bucket_geometry(page_count, math.ceil(1.5 * batch), PAGE_BYTES)
        same = g['dim0'] == MEASURED_SHAPE['dim0'] and g['record_bytes'] == MEASURED_SHAPE['record_bytes']
        row = dict(nprobe=nprobe, max_selected_unique_cells=selected, fixed_page_batch=batch,
                   stage1_buckets=g['buckets'], max_occupancy_bucket=g['bucket'],
                   bucket_records=g['records'], dim0=g['dim0'], record_bytes=g['record_bytes'],
                   directory_sha256=g['directory_sha256'], occupancy=g['occupancy'],
                   shape_equals_measured_shape=same)
        if same:
            per_bucket = MEASURED_SHAPE['request'] + MEASURED_SHAPE['response']
            row.update(stage1_bytes=g['buckets'] * per_bucket,
                       stage1_mib=g['buckets'] * per_bucket / MIB,
                       stage1_label='ARITHMETIC: buckets x published measured per-bucket lengths')
        else:
            row.update(stage1_bytes=None, stage1_mib=None,
                       stage1_label='UNMEASURED: shape differs from the measured one')
        rows.append(row)
    return dict(nbits=nbits, cells=int(len(counts)), tokens=int(counts.sum()),
                page_capacity=capacity, page_count=page_count,
                max_pages_per_cell=int(pages.max()), cell_capacity=int(counts.max()),
                nonempty_cells=int((counts > 0).sum()),
                padded_page_store_bytes=page_count * PAGE_BYTES, nprobe=rows,
                measured_shape=MEASURED_SHAPE, pbc_rule='buckets = ceil(1.5 * fixed_page_batch)',
                dim0_rule='parallel_pir.public_dim0(bucket_records, record_bytes), imported')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--directory', type=Path, required=True, help='page_directory.npz')
    p.add_argument('--nbits', type=int, required=True)
    p.add_argument('--export', type=Path, help='EXPORT_COMPLETE.json to cross-check against')
    p.add_argument('--label', required=True)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    d = np.load(args.directory)
    counts = d['cell_token_counts'].astype(np.int64)
    result = stage1(counts, args.nbits)
    capacity = result['page_capacity']
    assert np.array_equal(d['cell_page_counts'].astype(np.int64), (counts + capacity - 1) // capacity)
    result.update(label=args.label, directory=str(args.directory),
                  directory_sha256=hashlib.sha256(args.directory.read_bytes()).hexdigest())
    if args.export:
        m = json.loads(args.export.read_text())
        shapes = {s['nprobe']: s['fixed_page_batch'] for s in m['public_page_shapes']}
        assert m['nbits'] == args.nbits and m['page_count'] == result['page_count']
        assert m['token_count'] == result['tokens'] and m['cells'] == result['cells']
        assert m['page_capacity'] == capacity and m['query_maxlen'] == QUERY_MAXLEN
        for row in result['nprobe']:
            assert shapes[row['nprobe']] == row['fixed_page_batch'], (shapes, row)
        result['export_cross_check'] = 'page_count, tokens, cells, capacity and all four fixed_page_batch equal'
        result['cluster_store_sha256'] = m['stores']['cluster'].get('sha256')
        result['codec_sha256'] = m.get('codec_sha256')
    args.out.write_text(json.dumps(result, indent=2))
    for row in result['nprobe']:
        print('%-28s b%d nprobe %d batch %5d buckets %5d records %5d dim0 %5d stage1 %s MiB' % (
            args.label, args.nbits, row['nprobe'], row['fixed_page_batch'], row['stage1_buckets'],
            row['bucket_records'], row['dim0'],
            'n/a' if row['stage1_mib'] is None else '%.2f' % row['stage1_mib']), flush=True)


if __name__ == '__main__':
    main()
