"""LSWEEP table: per (L, p) the three-seed means of Ettin-17M nDCG@10, Crecall@32 and probed-pool qrels recall, the
cluster round (MiB/search) and the break-even number of searches against downloading the 2-bit index once.
The paper's FAISS L = 4,096 builds (pub_s1, leg_s2, leg_s3) are added as the control.
Cluster round = buckets * (request + response), buckets = (3p+1)//2. Size rule, checked on every measured shape:
response = ceil(limbs / 2048) * 12,288 B with limbs = (8*width + 14)//15; request = 311,296 B whenever dim0 = 2048
(fullest bucket <= 2048 records). Shapes with another dim0 must be measured.
usage: lagg.py RESULTS_DIR
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, '/encore/runs/comm_allcorpora_1103/src')
import measure_shapes as ms  # noqa: E402

N = 8841823
GRID = {4096: [64, 128, 256, 512], 16384: [64, 128, 256, 512, 1024], 65536: [64, 128, 256, 512, 1024, 2048, 4096]}
C4_SHAPES = Path('/encore/runs/comm_allcorpora_1103/out/SHAPES.jsonl')
CELLS = Path('/encore/runs/quality_seeds_0930/results/cells/msmarco')
INDEX_MIB = 2157404812 / 2**20      # unpadded SAQ2 records with IDs, the download alternative
DOWNLOAD_NDCG = 44.41               # index_download_1104 SUMMARY, Ettin 17M, three builds
STAGE2_MIB = 26.06                  # R = 32 text round, the same in both designs


def main():
    res = Path(sys.argv[1])
    quality = json.loads((res / 'LSWEEP_QUALITY.json').read_text())['runs']
    measured = {}
    for line in (res / 'shapes/SHAPES.jsonl').read_text().splitlines():
        r = json.loads(line)
        measured[r['L'], r['batch']] = r
    for line in C4_SHAPES.read_text().splitlines():
        r = json.loads(line)
        if r['name'] == 'msmarco_cluster_saq2_p64':
            measured[4096, 64] = dict(r, L=4096)
    shapes, checks = {}, []
    for L, grid in GRID.items():
        cap = (3 * N + 2 * L - 1) // (2 * L)
        width = cap * 244 + 4
        response = -(-((8 * width + 14) // 15) // 2048) * 12288
        for p in grid:
            buckets, ids, _ = ms.fullest(L, p)
            dim0 = ms.dim0_of(len(ids), width)
            rule = dict(buckets=buckets, dim0=dim0, response=response, request=311296 if dim0 == 2048 else None)
            m = measured.get((L, p))
            if m:
                checks.append(dict(L=L, p=p, width=width, buckets_ok=m['buckets'] == buckets, dim0_ok=m['dim0'] == dim0,
                                   response_ok=m['response'] == response,
                                   request_ok=rule['request'] is None or m['request'] == rule['request']))
                rule.update(request=m['request'], response=m['response'], source='measured')
            else:
                rule['source'] = 'rule'
            assert rule['request'] is not None, f'L={L} p={p} has dim0 {dim0}: measure it'
            rule['mib'] = buckets * (rule['request'] + rule['response']) / 2**20
            shapes[L, p] = rule
    assert all(all(v for k, v in c.items() if k.endswith('_ok')) for c in checks), checks
    groups = defaultdict(list)
    for r in quality.values():
        groups['ours', r['L'], r['p']].append(r)
    for tag in ('pub_s1', 'leg_s2', 'leg_s3'):
        for x in json.loads((CELLS / f'msmarco__{tag}__extended.json').read_text())['results']:
            if x['selector'] == 'saq_b2' and x['policy'] == 'strict_cap1.5' and x['R'] == 32 and x['scorer'] == 'ce17m' \
                    and x['p'] in (64, 128, 256, 512):
                m = x['means']
                groups['paper', 4096, x['p']].append(dict(ndcg_at10=m['ndcg_at10'], qrels_candidate_recall=m['qrels_candidate_recall'],
                                                         pool_qrels_recall=m['probed_pool_qrels_recall'], s=tag))
    rows = []
    for (kind, L, p), runs in sorted(groups.items(), key=lambda kv: (kv[0][1], kv[0][0] != 'paper', kv[0][2])):
        sh = shapes.get((L, p))
        row = dict(kind=kind, L=L, p=p, fraction=p / L, seeds=len(runs),
                   ndcg=100 * np.mean([r['ndcg_at10'] for r in runs]),
                   ndcg_by_seed=[round(100 * r['ndcg_at10'], 2) for r in runs],
                   crecall=100 * np.mean([r['qrels_candidate_recall'] for r in runs]),
                   pool=100 * np.mean([r['pool_qrels_recall'] for r in runs]),
                   stage1_mib=sh['mib'] if sh else None, buckets=sh['buckets'] if sh else None,
                   dim0=sh['dim0'] if sh else None, request=sh['request'] if sh else None,
                   response=sh['response'] if sh else None, size_source=sh['source'] if sh else None)
        row['breakeven'] = INDEX_MIB / row['stage1_mib'] if sh else None
        rows.append(row)
    (res / 'LSWEEP_SUMMARY.json').write_text(json.dumps(dict(index_mib=INDEX_MIB, download_ndcg=DOWNLOAD_NDCG,
                                                              stage2_mib=STAGE2_MIB, size_checks=checks, rows=rows), indent=1))
    f = lambda v, d=2: '-' if v is None else f'{v:,.{d}f}'
    lines = [f'download: index {INDEX_MIB:,.2f} MiB once, nDCG@10 {DOWNLOAD_NDCG}; Stage 2 {STAGE2_MIB} MiB/search in both',
             f'size rule checked on {len(checks)} measured shapes: ' + ', '.join(f"L{c['L']} p{c['p']}" for c in checks), '',
             '| build | L | p | p/L | nDCG@10 | seeds | Crecall@32 | pool recall | buckets | dim0 | Stage 1 MiB | size | break-even |',
             '|---|---|---|---|---|---|---|---|---|---|---|---|---|']
    for r in rows:
        lines.append(f"| {r['kind']} | {r['L']:,} | {r['p']:,} | {100 * r['fraction']:.2f}% | {f(r['ndcg'])} | "
                     f"{' / '.join(map(str, r['ndcg_by_seed']))} | {f(r['crecall'])} | {f(r['pool'])} | {f(r['buckets'], 0)} | "
                     f"{f(r['dim0'], 0)} | {f(r['stage1_mib'])} | {r['size_source'] or '-'} | {f(r['breakeven'], 1)} |")
    (res / 'LSWEEP.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
