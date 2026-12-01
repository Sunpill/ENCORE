"""NSCALE table: per cluster-size family and corpus size, the three-run mean nDCG@10 at each scanned fraction p/L, its gap
to exhaustive FP32 + the same cross-encoder, the fraction f* that closes the gap to within 1.0 and 0.5 points
(log-linear interpolation in p/L), and what that costs: Stage 1 MiB/search (buckets * (request + response), lagg.py's
size rule) against downloading the N*244 B index once.
usage: nscale_agg.py RESULTS_DIR
"""
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, '/encore/runs/comm_allcorpora_1103/src')
import measure_shapes as ms  # noqa: E402

N = 8841823
SIZES = {'n8': 8, 'n4': 4, 'n2': 2, 'n1': 1}
FAMILIES = {'c2159': 4096, 'c540': 16384}
SHARES = [256, 128, 64, 32, 16, 8]


def per_bucket_bytes(n_sub, L):
    cap = (3 * n_sub + 2 * L - 1) // (2 * L)
    width = cap * 244 + 4
    for sh in SHARES:
        _, ids, _ = ms.fullest(L, L // sh)
        assert ms.dim0_of(len(ids), width) == 2048, (n_sub, L, L // sh)
    return 311296 + -(-((8 * width + 14) // 15) // 2048) * 12288


def stage1_mib(n_sub, L, p):
    buckets = (3 * p + 1) // 2 if float(p).is_integer() else (3 * p + 1) / 2
    return buckets * per_bucket_bytes(n_sub, L) / 2**20


def crossing(fracs, gaps, target):
    for (f0, g0), (f1, g1) in zip(zip(fracs, gaps), zip(fracs[1:], gaps[1:])):
        if g0 > target >= g1:
            t = (g0 - target) / (g0 - g1)
            return 2 ** (math.log2(f0) + t * (math.log2(f1) - math.log2(f0)))
    return fracs[0] if gaps[0] <= target else None


def main():
    res = Path(sys.argv[1])
    rows = json.loads((res / 'NSCALE_QUALITY.json').read_text())['rows']
    by = defaultdict(list)
    for r in rows:
        by[r['size'], r['family'], r['p']].append(r)
    out, lines = [], []
    for model in ('150m', '17m'):
        lines += [f'## Ettin {model}', '',
                  '| family | N | L | exhaustive | ' + ' | '.join(f'gap @{100 / sh:.2f}%' for sh in SHARES) +
                  ' | f* (1.0) | f* (0.5) | Stage 1 @ f*(1.0) | Stage 1 @ f*(0.5) | index MiB | break-even (1.0 / 0.5) |',
                  '|' + '---|' * (4 + len(SHARES) + 6)]
        for fam, l_full in FAMILIES.items():
            for size, k in SIZES.items():
                n_sub, L = N // k, l_full // k
                ex = [r[model]['ndcg_at10'] for r in by[size, 'exhaustive', 0]]
                ex_mean = 100 * np.mean(ex)
                fracs, gaps, quality, crec = [], [], [], []
                for sh in SHARES:
                    runs = by[size, fam, L // sh]
                    assert len(runs) == len(ex) == 3, (size, fam, L // sh, len(runs), len(ex))
                    qm = 100 * np.mean([r[model]['ndcg_at10'] for r in runs])
                    fracs.append(1 / sh)
                    quality.append(qm)
                    gaps.append(ex_mean - qm)
                    crec.append(100 * np.mean([r[model]['qrels_candidate_recall'] for r in runs]))
                f1, f05 = crossing(fracs, gaps, 1.0), crossing(fracs, gaps, 0.5)
                index_mib = n_sub * 244 / 2**20
                cost = {name: (None if f is None else stage1_mib(n_sub, L, f * L)) for name, f in (('1.0', f1), ('0.5', f05))}
                row = dict(model=model, family=fam, size=size, N=n_sub, L=L, exhaustive=ex_mean, fractions=fracs,
                           ndcg=quality, gaps=gaps, crecall=crec, f_star_1=f1, f_star_05=f05, stage1_mib=cost,
                           index_mib=index_mib,
                           breakeven={k2: (index_mib / v if v else None) for k2, v in cost.items()},
                           stage1_by_p={L // sh: stage1_mib(n_sub, L, L // sh) for sh in SHARES})
                out.append(row)
                fmt = lambda v, d=2: '-' if v is None else f'{v:,.{d}f}'
                lines.append(f'| {fam} | {n_sub:,} | {L:,} | {ex_mean:.2f} | ' + ' | '.join(f'{g:.2f}' for g in gaps) +
                             f" | {fmt(None if f1 is None else 100 * f1)}% | {fmt(None if f05 is None else 100 * f05)}% | "
                             f"{fmt(cost['1.0'], 1)} | {fmt(cost['0.5'], 1)} | {index_mib:,.1f} | "
                             f"{fmt(row['breakeven']['1.0'], 1)} / {fmt(row['breakeven']['0.5'], 1)} |")
        lines.append('')
    (res / 'NSCALE_SUMMARY.json').write_text(json.dumps(out, indent=1))
    (res / 'NSCALE.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
