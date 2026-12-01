"""Published-grid control: seed 20260915 of this job against the published run, READ ONLY.

Cell token counts, page directories (1-bit, 2-bit), the store hashes recorded by the exporter and
re-computed by the layout gate, and the per-chunk file hashes: all must be identical if the
published pipeline is deterministic.
"""
import argparse
import json
from pathlib import Path

import numpy as np

PUB = Path('/encore/runs/lateon_pir_b_0924/work')
PUBLISHED = {
    'nq': dict(index=PUB / 'index_nq', pages={1: PUB / 'pages_nq_b1', 2: PUB / 'pages_nq_b2'}),
    'climate-fever': dict(index=PUB / 'index_climate-fever',
                          pages={1: PUB / 'pages_climate-fever_b1', 2: PUB / 'pages_climate-fever_b2'}),
}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--dataset', required=True)
    p.add_argument('--res', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--root', type=Path, help='b2grid work root (for the per-chunk comparison)')
    args = p.parse_args()
    ref = PUBLISHED[args.dataset]
    report = dict(dataset=args.dataset, seed=20260915)
    mine = np.load(args.res / 'cell_token_counts_s20260915.npy').astype(np.int64)
    theirs = np.load(ref['index'] / 'cell_token_counts.npy').astype(np.int64)
    report['cell_token_counts_identical'] = bool(np.array_equal(mine, theirs))
    report['cells_differing'] = int((mine != theirs).sum())
    report['tokens'] = dict(measured=int(mine.sum()), published=int(theirs.sum()))
    for nbits in (1, 2):
        a = np.load(args.res / ('page_directory_s20260915_b%d.npz' % nbits))
        b = np.load(ref['pages'][nbits] / 'page_directory.npz')
        exp_mine = json.loads((args.res / ('EXPORT_COMPLETE_s20260915_b%d.json' % nbits)).read_text())
        exp_pub = json.loads((ref['pages'][nbits] / 'EXPORT_COMPLETE.json').read_text())
        gate = json.loads((args.res / ('gate_s20260915_b%d' % nbits) / 'LAYOUT_GATE.json').read_text())
        report['b%d' % nbits] = dict(
            page_directory_identical=all(np.array_equal(a[k], b[k]) for k in
                                         ['cell_token_counts', 'cell_page_counts', 'cell_page_offsets']),
            page_count=dict(measured=exp_mine['page_count'], published=exp_pub['page_count']),
            fixed_page_batch=dict(measured={s['nprobe']: s['fixed_page_batch'] for s in exp_mine['public_page_shapes']},
                                  published={s['nprobe']: s['fixed_page_batch'] for s in exp_pub['public_page_shapes']}),
            store_sha256=dict(measured_exporter=exp_mine['stores']['cluster']['sha256'],
                              measured_gate_rehash=gate.get('store_sha256_recomputed'),
                              published=exp_pub['stores']['cluster']['sha256']),
            store_bytes=dict(measured=exp_mine['stores']['cluster']['bytes'],
                             published=exp_pub['stores']['cluster']['bytes']))
        report['b%d' % nbits]['store_identical_to_published'] = (
            exp_mine['stores']['cluster']['sha256'] == exp_pub['stores']['cluster']['sha256'])
    done_dir = (args.root or args.res.parent.parent.parent / 'work' / 'b2grid' / args.dataset) / 'done'
    markers = sorted(done_dir.glob('*.json'))
    equal = total = 0
    for m in markers:
        d = json.loads(m.read_text())
        e = d['codecs'].get('s20260915', {}).get('all_published_files_equal')
        if e is not None:
            total += 1
            equal += int(bool(e))
    report['published_chunks_compared'] = total
    report['published_chunks_all_files_equal'] = equal
    report['every_chunk_equal'] = total > 0 and equal == total
    args.out.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
