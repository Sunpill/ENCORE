"""Stage-1 geometry straight from per-chunk centroid codes (no page store): cell token counts ->
page counts -> fixed_page_batch -> PBC buckets / dim0. Same arithmetic as export_pages.py and
geometry.py (page_counts = ceil(counts / capacity)); used for early numbers and for the
codes-only B2 mode. Also compares seed 20260915 with the published cell counts.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from geometry import stage1  # noqa: E402

PUB = Path('/encore/runs/lateon_pir_b_0924/work')
PUBLISHED_COUNTS = {'nq': PUB / 'index_nq' / 'cell_token_counts.npy',
                    'climate-fever': PUB / 'index_climate-fever' / 'cell_token_counts.npy'}
TOKENS = {'nq': 266464562, 'climate-fever': 605272834}


def load_codes(root, name, chunk_count):
    """codes of every chunk under codec <name>: either <name>/chunks/<c>/codes.u32 (full mode)
    or <name>/codes/<c>.u32 (codes-only mode)"""
    for c in range(chunk_count):
        full = root / name / 'chunks' / ('%06d' % c) / 'codes.u32'
        only = root / name / 'codes' / ('%06d.u32' % c)
        path = full if full.exists() else only
        assert path.exists(), path
        yield np.fromfile(path, dtype='<u4')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--dataset', required=True)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--chunk-count', type=int, required=True)
    p.add_argument('--codecs', nargs='+', default=['s20260915', 's20260916', 's20260917'])
    p.add_argument('--label', required=True)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    published = np.load(PUBLISHED_COUNTS[args.dataset]).astype(np.int64)
    report = dict(dataset=args.dataset, label=args.label, codecs={})
    for name in args.codecs:
        book = json.loads((args.root / ('codec_%s' % name) / 'CODEBOOK.json').read_text()) \
            if (args.root / ('codec_%s' % name)).exists() else None
        cells = book['centroids'] if book else len(published)
        counts = np.zeros(cells, dtype=np.int64)
        for codes in load_codes(args.root, name, args.chunk_count):
            counts += np.bincount(codes, minlength=cells)
        entry = dict(codec_sha256=book['codec_sha256'] if book else None, cells=cells,
                     tokens=int(counts.sum()), tokens_equal_published=int(counts.sum()) == TOKENS[args.dataset],
                     cell_capacity=int(counts.max()), empty_cells=int((counts == 0).sum()),
                     geometry={'b%d' % b: stage1(counts, b) for b in (1, 2)})
        if name == 's20260915' and len(counts) == len(published):
            diff = counts - published
            entry['against_published_counts'] = dict(
                identical=bool(np.array_equal(counts, published)),
                cells_differing=int((diff != 0).sum()),
                tokens_moved_lower_bound=int(np.abs(diff).sum() // 2),
                max_abs_cell_difference=int(np.abs(diff).max()),
                published_cell_capacity=int(published.max()))
        report['codecs'][name] = entry
        np.save(args.out.with_name(args.out.stem + '_counts_%s.npy' % name), counts)
    args.out.write_text(json.dumps(report, indent=2))
    for name, e in report['codecs'].items():
        for b in ('b1', 'b2'):
            g = e['geometry'][b]
            rows = {r['nprobe']: r for r in g['nprobe']}
            print('%-22s %-10s %s pages %7d capacity %6d | nprobe2 batch %5d buckets %5d dim0 %4d s1 %8.2f | nprobe8 batch %5d buckets %5d dim0 %4d s1 %8.2f' % (
                args.label, name, b, g['page_count'], g['cell_capacity'],
                rows[2]['fixed_page_batch'], rows[2]['stage1_buckets'], rows[2]['dim0'], rows[2]['stage1_mib'] or -1,
                rows[8]['fixed_page_batch'], rows[8]['stage1_buckets'], rows[8]['dim0'], rows[8]['stage1_mib'] or -1))
        if 'against_published_counts' in e:
            print('   ', name, 'vs published counts:', json.dumps(e['against_published_counts']))


if __name__ == '__main__':
    main()
