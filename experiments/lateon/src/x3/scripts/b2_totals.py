"""B2 table: Stage-1 geometry per codec seed and the per-search totals.

Everything here is ARITHMETIC over measured parts:
  Stage-1 buckets come from this job's gated page layouts (one per corpus, seed, nbits).
  Per-bucket message lengths are the PUBLISHED measured ones (lateon_pir_b_0924), reused
  only where the public shape (dim0, record bytes) is the same; geometry.py flags any other shape.
  Stage-2 (R = 8192) and Stage-3 (K = 10) are model-independent and deterministic; their published
  bucket counts and per-bucket lengths are reused unchanged.
  total = sum over stages of buckets * (request + response); key bytes are a prefix of the request.
Regression: the same arithmetic applied to the PUBLISHED page directories must return the
published totals.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from geometry import stage1  # noqa: E402

BASE = Path('/encore/runs/lateon_x3_0930')
PUB = Path('/encore/runs/lateon_pir_b_0924/work')
MIB = 1 << 20
SEEDS = [20260915, 20260916, 20260917]
CORPORA = {
    'nq': dict(pages={1: PUB / 'pages_nq_b1', 2: PUB / 'pages_nq_b2'},
               text=dict(buckets=15, request=557056, response=12288, dim0=32768)),
    'climate-fever': dict(pages={1: PUB / 'pages_climate-fever_b1', 2: PUB / 'pages_climate-fever_b2'},
                          text=dict(buckets=15, request=819200, response=12288, dim0=65536)),
}
DOCUMENT = {1: dict(buckets=12288, request=311296, response=24576, dim0=2048),
            2: dict(buckets=12288, request=311296, response=36864, dim0=2048)}
PUBLISHED_TOTALS = {('nq', 1, 8): 4997.86, ('nq', 2, 8): 5782.21, ('nq', 2, 2): 4697.52,
                    ('nq', 1, 2): 4315.86,
                    ('climate-fever', 2, 8): 6613.18, ('climate-fever', 2, 2): 5051.66,
                    ('climate-fever', 1, 8): 5490.63, ('climate-fever', 1, 2): 4532.89}
PUBLISHED_STAGE1 = {('nq', 1, 8): 1053.71, ('nq', 2, 8): 1694.06, ('nq', 1, 2): 371.72, ('nq', 2, 2): 609.38,
                    ('climate-fever', 1, 8): 1542.73, ('climate-fever', 2, 8): 2521.29,
                    ('climate-fever', 1, 2): 585.00, ('climate-fever', 2, 2): 959.77}


def mib(stage):
    return stage['buckets'] * (stage['request'] + stage['response']) / MIB


def rows_of(ds, nbits, geometry):
    out = {}
    for row in geometry['nprobe']:
        s2, s3 = mib(DOCUMENT[nbits]), mib(CORPORA[ds]['text'])
        total = None if row['stage1_mib'] is None else row['stage1_mib'] + s2 + s3
        out[row['nprobe']] = dict(
            nprobe=row['nprobe'], fixed_page_batch=row['fixed_page_batch'],
            stage1_buckets=row['stage1_buckets'], bucket_records=row['bucket_records'],
            dim0=row['dim0'], shape_equals_measured_shape=row['shape_equals_measured_shape'],
            stage1_mib=row['stage1_mib'], stage2_mib_R8192=s2, stage3_mib_K10=s3,
            total_mib_R8192=total)
    return out


def spread(values):
    return dict(mean=float(np.mean(values)), min=float(min(values)), max=float(max(values)),
                values=[float(v) for v in values])


ap = argparse.ArgumentParser()
ap.add_argument('--variant', choices=['quality', 'grid'], default='quality',
                help='quality: results/b2 (25,000-document encode grid); grid: results/b2grid (published 8192 grid)')
args = ap.parse_args()
RESULTS_SUB = 'b2' if args.variant == 'quality' else 'b2grid'

report = dict(variant=args.variant, results_dir=RESULTS_SUB, accounting='total = sum over stages of buckets * (request + response)',
              labels=dict(page_count='MEASURED (gated store)', fixed_page_batch='MEASURED (public directory)',
                          stage1_buckets='ARITHMETIC ceil(1.5 * fixed_page_batch)',
                          dim0='ARITHMETIC public_dim0(max bucket records, 65536), imported rule',
                          stage1_mib='ARITHMETIC buckets x published measured per-bucket lengths',
                          total_mib='ARITHMETIC Stage-1 + published Stage-2 (R 8192) + published Stage-3 (K 10)'),
              document_stage=DOCUMENT, regression={}, corpora={})

for ds, ref in CORPORA.items():
    report['regression'][ds] = {}
    for nbits in (1, 2):
        d = np.load(ref['pages'][nbits] / 'page_directory.npz')
        published = stage1(d['cell_token_counts'], nbits)
        rows = rows_of(ds, nbits, published)
        check = {}
        for nprobe in (2, 8):
            t = rows[nprobe]['total_mib_R8192']
            check['nprobe%d' % nprobe] = dict(
                fixed_page_batch=rows[nprobe]['fixed_page_batch'], stage1_buckets=rows[nprobe]['stage1_buckets'],
                stage1_mib=rows[nprobe]['stage1_mib'], published_stage1_mib=PUBLISHED_STAGE1[(ds, nbits, nprobe)],
                total_mib=t, published_total_mib=PUBLISHED_TOTALS[(ds, nbits, nprobe)],
                reproduced=abs(t - PUBLISHED_TOTALS[(ds, nbits, nprobe)]) < 0.0101
                and abs(rows[nprobe]['stage1_mib'] - PUBLISHED_STAGE1[(ds, nbits, nprobe)]) < 0.0101)
        report['regression'][ds]['b%d' % nbits] = dict(page_count=published['page_count'], **check)

    res = BASE / 'results' / RESULTS_SUB / ds
    entry = dict(seeds={}, summary={})
    for seed in SEEDS:
        for nbits in (1, 2):
            g = res / ('geometry_s%d_b%d.json' % (seed, nbits))
            gate = res / ('gate_s%d_b%d' % (seed, nbits)) / 'LAYOUT_GATE.json'
            if not (g.exists() and gate.exists()):
                continue
            geometry = json.loads(g.read_text())
            gate = json.loads(gate.read_text())
            control = json.loads((res / ('control_s%d.json' % seed)).read_text())
            entry['seeds'].setdefault(str(seed), {})['b%d' % nbits] = dict(
                codec_sha256=geometry.get('codec_sha256'), cells=geometry['cells'], tokens=geometry['tokens'],
                token_control_equal=control['tokens']['equal'],
                page_capacity=geometry['page_capacity'], page_count=geometry['page_count'],
                max_pages_per_cell=geometry['max_pages_per_cell'], cell_capacity=geometry['cell_capacity'],
                nonempty_cells=geometry['nonempty_cells'],
                padded_page_store_gib=geometry['padded_page_store_bytes'] / (1 << 30),
                layout_gate=dict(status=gate['status'], pages_checked=gate['A_headers']['pages_checked'],
                                 tokens_checked=gate['C_full_field']['tokens_checked'],
                                 padding_all_zero=gate['B_padding']['all_zero'],
                                 cells_recovered=gate['D_recovery']['cells_sampled'],
                                 pages_byte_equal=gate['D_recovery']['pages_byte_equal'],
                                 store_sha256_matches=gate.get('store_sha256_matches_manifest')),
                nprobe=rows_of(ds, nbits, geometry))
    for nbits in (1, 2):
        have = [s for s in SEEDS if 'b%d' % nbits in entry['seeds'].get(str(s), {})]
        if len(have) != len(SEEDS):
            continue
        cells = [entry['seeds'][str(s)]['b%d' % nbits] for s in SEEDS]
        block = dict(page_count=spread([c['page_count'] for c in cells]),
                     cell_capacity=spread([c['cell_capacity'] for c in cells]),
                     max_pages_per_cell=spread([c['max_pages_per_cell'] for c in cells]),
                     cells=[c['cells'] for c in cells], nprobe={})
        for nprobe in (1, 2, 4, 8):
            rows = [c['nprobe'][nprobe] for c in cells]
            item = dict(fixed_page_batch=spread([r['fixed_page_batch'] for r in rows]),
                        stage1_buckets=spread([r['stage1_buckets'] for r in rows]),
                        bucket_records=spread([r['bucket_records'] for r in rows]),
                        dim0=[r['dim0'] for r in rows],
                        shape_unchanged=all(r['shape_equals_measured_shape'] for r in rows))
            if item['shape_unchanged']:
                item['stage1_mib'] = spread([r['stage1_mib'] for r in rows])
                item['total_mib_R8192'] = spread([r['total_mib_R8192'] for r in rows])
            block['nprobe'][str(nprobe)] = item
        entry['summary']['b%d' % nbits] = block
    report['corpora'][ds] = entry

(BASE / 'results' / ('B2_TABLE_%s.json' % args.variant)).write_text(json.dumps(report, indent=2))
print('regression against the published page directories:')
for ds in CORPORA:
    for b in ('b1', 'b2'):
        r = report['regression'][ds][b]
        print('  %-14s %s pages %7d | nprobe 2: batch %5d buckets %5d stage1 %8.2f total %8.2f (published %8.2f) %s | nprobe 8: batch %5d buckets %5d stage1 %8.2f total %8.2f (published %8.2f) %s' % (
            ds, b, r['page_count'],
            r['nprobe2']['fixed_page_batch'], r['nprobe2']['stage1_buckets'], r['nprobe2']['stage1_mib'], r['nprobe2']['total_mib'], r['nprobe2']['published_total_mib'], 'OK' if r['nprobe2']['reproduced'] else 'MISMATCH',
            r['nprobe8']['fixed_page_batch'], r['nprobe8']['stage1_buckets'], r['nprobe8']['stage1_mib'], r['nprobe8']['total_mib'], r['nprobe8']['published_total_mib'], 'OK' if r['nprobe8']['reproduced'] else 'MISMATCH'))
print()
print('%-14s %-9s %4s %6s | %8s %5s | %6s %7s %7s %5s %9s %9s' % (
    'corpus', 'seed', 'bits', 'cells', 'pages', 'gate', 'nprobe', 'batch', 'buckets', 'dim0', 'stage1MiB', 'totalMiB'))
for ds in CORPORA:
    for seed in SEEDS:
        for b in (1, 2):
            cell = report['corpora'][ds]['seeds'].get(str(seed), {}).get('b%d' % b)
            if not cell:
                continue
            for nprobe in (8, 2):
                r = cell['nprobe'][nprobe]
                print('%-14s %-9d %4d %6d | %8d %5s | %6d %7d %7d %5d %9s %9s' % (
                    ds, seed, b, cell['cells'], cell['page_count'], cell['layout_gate']['status'], nprobe,
                    r['fixed_page_batch'], r['stage1_buckets'], r['dim0'],
                    'n/a' if r['stage1_mib'] is None else '%.2f' % r['stage1_mib'],
                    'n/a' if r['total_mib_R8192'] is None else '%.2f' % r['total_mib_R8192']))
print()
for ds in CORPORA:
    for b in ('b1', 'b2'):
        block = report['corpora'][ds]['summary'].get(b)
        if not block:
            continue
        for nprobe in ('8', '2'):
            item = block['nprobe'][nprobe]
            if 'stage1_mib' not in item:
                print('%-14s %s nprobe %s shape changed in at least one seed' % (ds, b, nprobe))
                continue
            print('%-14s %s nprobe %s | pages %.0f [%d, %d] | batch %.1f [%d, %d] | buckets %.1f [%d, %d] | stage1 %.2f [%.2f, %.2f] | total %.2f [%.2f, %.2f]' % (
                ds, b, nprobe, block['page_count']['mean'], block['page_count']['min'], block['page_count']['max'],
                item['fixed_page_batch']['mean'], item['fixed_page_batch']['min'], item['fixed_page_batch']['max'],
                item['stage1_buckets']['mean'], item['stage1_buckets']['min'], item['stage1_buckets']['max'],
                item['stage1_mib']['mean'], item['stage1_mib']['min'], item['stage1_mib']['max'],
                item['total_mib_R8192']['mean'], item['total_mib_R8192']['min'], item['total_mib_R8192']['max']))
