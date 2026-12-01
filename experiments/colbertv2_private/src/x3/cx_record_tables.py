"""Render the provenance / geometry tables of RECORD_ko.md from the job's JSON outputs."""
import json
from pathlib import Path

import numpy as np

from cx_common import DATASETS, PUBLISHED_INDEX, RESULTS, SEEDS, WORK, read, sha

MIB = 1 << 20
lines = []


def table(header, rows):
    lines.append('| ' + ' | '.join(header) + ' |')
    lines.append('|' + '---|' * len(header))
    for row in rows:
        lines.append('| ' + ' | '.join(str(x) for x in row) + ' |')
    lines.append('')


lines.append('### Codebooks (per corpus and run)')
lines.append('')
rows = []
for d in DATASETS:
    pub = read(PUBLISHED_INDEX[d] / 'CODEBOOK.json')
    for r in (1, 2, 3):
        path = WORK / d / f'codec_r{r}' / 'CODEBOOK.json'
        if not path.exists():
            rows.append([d, r, SEEDS[r], 'not built', '', '', '', '', '', ''])
            continue
        b = read(path)
        extra = read(WORK / d / f'codec_r{r}' / 'CODEC_EXTRA.json')
        rows.append([d, r, b['seed'], b['sample_docs'], b['sample_tokens'], '%.2f' % b['estimated_total_tokens'],
                     b['centroids'], b['codec_sha256'][:12], b['sample_doc_rows_sha256'][:12],
                     'identical' if b['codec_sha256'] == pub['codec_sha256'] else ('published %s' % pub['codec_sha256'][:12] if r == 1 else 'n/a')])
table(['corpus', 'run', 'seed', 'sample docs', 'sample tokens', 'estimated tokens', 'centroids', 'codec sha256',
       'sample rows sha256', 'vs published codec'], rows)

lines.append('### Finalized indexes (per corpus and run)')
lines.append('')
rows = []
for d in DATASETS:
    for r in (1, 2, 3):
        path = RESULTS / d / f'run{r}' / 'FINALIZE.json'
        if not path.exists():
            rows.append([d, r, 'missing', '', '', '', '', ''])
            continue
        f = read(path)
        rows.append([d, r, f['tokens'], f['published_tokens'], f['cells'], f['max_cell_tokens'], f['empty_cells'],
                     ('%d/%d byte-identical' % (f['chunks_byte_identical_to_published'], f['chunks_compared_with_published_bytes'])
                      if f['chunks_compared_with_published_bytes'] else 'doclens/doc_ids equal every chunk')])
table(['corpus', 'run', 'tokens', 'published tokens', 'cells', 'max cell tokens', 'empty cells', 'vs published chunks'], rows)

geometry = RESULTS / 'geometry'
if (geometry / 'REFERENCE.json').exists():
    lines.append('### NQ geometry (per run and bit width)')
    lines.append('')
    rows = []
    for b in (1, 2):
        for r in (1, 2, 3):
            path = geometry / f'nq_r{r}_b{b}.json'
            if not path.exists():
                rows.append([b, r, 'missing'] + [''] * 11)
                continue
            g = read(path)
            rows.append([b, r, g['seed'], g['page_count'], g['max_pages_per_cell'], g['cell_capacity'],
                         g['fixed_page_batch_nprobe2'], g['stage1_buckets'], g['stage1_bucket_records'], g['stage1_dim0'],
                         'yes' if g['stage1_shape_equals_published'] else 'NO',
                         '%.2f' % g['stages']['cluster']['stage_total_mib'],
                         '%.2f' % g['totals']['R8192']['mib'] if g['totals'] else 'UNMEASURED',
                         '%.2f' % g['totals']['R256']['mib'] if g['totals'] else 'UNMEASURED',
                         g['layout_gate']['status']])
    table(['nbits', 'run', 'seed', 'pages', 'max pages/cell', 'cell capacity', 'fixed_page_batch(2)', 'Stage-1 buckets',
           'bucket records', 'dim0', 'shape = published', 'Stage-1 MiB', 'total R=8192 MiB', 'total R=256 MiB', 'gate'], rows)
    lines.append('Mean [min, max] over the three runs:')
    lines.append('')
    rows = []
    for b in (1, 2):
        items = [read(geometry / f'nq_r{r}_b{b}.json') for r in (1, 2, 3) if (geometry / f'nq_r{r}_b{b}.json').exists()]
        if len(items) != 3:
            continue
        def agg(values, fmt='%.2f'):
            v = np.array(values, dtype=float)
            return (fmt + ' [' + fmt + ', ' + fmt + ']') % (v.mean(), v.min(), v.max())
        rows.append([b, agg([g['page_count'] for g in items], '%.1f'), agg([g['fixed_page_batch_nprobe2'] for g in items], '%.1f'),
                     agg([g['stage1_buckets'] for g in items], '%.1f'), agg([g['stage1_bucket_records'] for g in items], '%.1f'),
                     agg([g['stages']['cluster']['stage_total_mib'] for g in items]),
                     agg([g['totals']['R8192']['mib'] for g in items]), agg([g['totals']['R256']['mib'] for g in items]),
                     '%.2f / %.2f / %.2f' % (items[0]['published']['stage1_mib'], items[0]['published']['totals_mib']['R8192'],
                                             items[0]['published']['totals_mib']['R256'])])
    table(['nbits', 'pages', 'fixed_page_batch(2)', 'Stage-1 buckets', 'bucket records', 'Stage-1 MiB', 'total R=8192 MiB',
           'total R=256 MiB', 'published Stage-1 / R=8192 / R=256'], rows)

Path(RESULTS / 'aggregate' / 'RECORD_TABLES.md').write_text('\n'.join(lines) + '\n')
print('\n'.join(lines))
