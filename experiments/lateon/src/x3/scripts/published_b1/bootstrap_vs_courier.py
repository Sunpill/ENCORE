"""Paired percentile bootstrap of LateOn minus COURIER SAQ2 on the same 400 queries.

Same construction the supplement uses (resample query indices with replacement, take the 2.5/97.5
quantiles of the resampled mean paired difference), with the draws and seed this campaign asked
for. COURIER SAQ2 is the saq_b2 selector with ettin-reranker-17m-v1 from the ce_ladder run, which
is the row that gives NQ 57.92 MRR / 61.65 nDCG.

delta > 0 means LateOn is ahead of COURIER SAQ2.
"""
import argparse, json
from pathlib import Path

import numpy as np

QUALITY400 = Path('/encore/runs/campaign_0915/quality')
LADDER = Path('/encore/runs/ce_ladder_0922')
DRAWS = 10000
SEED = 20260923

ap = argparse.ArgumentParser()
ap.add_argument('dataset')
ap.add_argument('results', type=Path)
ap.add_argument('out', type=Path)
ap.add_argument('--nbits', type=int, nargs='+', default=[1, 2])
a = ap.parse_args()

qids = json.loads((QUALITY400 / a.dataset / 'query_ids.json').read_text())
ladder = json.loads((LADDER / a.dataset / 'ladder.json').read_text())
assert ladder['selector'] == 'saq_b2', ladder['selector']
courier_model = ladder['models']['17m']
courier = {r['qid']: r for r in courier_model['per_query']}
assert set(courier) == set(qids), 'COURIER qids do not match the 400-query set'

rng = np.random.default_rng(SEED)
index = rng.integers(0, len(qids), size=(DRAWS, len(qids)))

out = dict(dataset=a.dataset, queries=len(qids), draws=DRAWS, seed=SEED,
           courier=dict(model=courier_model['model'], selector=ladder['selector'],
                        R=ladder['R'], p=ladder['p'], means=courier_model['means']),
           sign='delta = LateOn minus COURIER SAQ2; positive means LateOn ahead',
           method='paired percentile bootstrap over the 400 shared queries; nominal 95%, no '
                  'multiplicity adjustment',
           comparisons=[])
for nb in a.nbits:
    res = json.loads((a.results / ('%s_b%d.json' % (a.dataset, nb))).read_text())
    assert set(res['per_query']) == set(qids)
    for metric in ('mrr_at10', 'ndcg_at10'):
        d = np.array([res['per_query'][q][metric] - courier[q][metric] for q in qids])
        lo, hi = np.quantile(d[index].mean(1), [.025, .975])
        out['comparisons'].append(dict(
            nbits=nb, metric=metric,
            lateon=100 * float(np.mean([res['per_query'][q][metric] for q in qids])),
            courier=100 * float(np.mean([courier[q][metric] for q in qids])),
            delta=100 * float(d.mean()),
            ci95=[100 * float(lo), 100 * float(hi)],
            excludes_zero=bool(lo > 0 or hi < 0)))
tmp = a.out.with_name(a.out.name + '.tmp')
tmp.write_text(json.dumps(out, indent=2))
tmp.replace(a.out)
for c in out['comparisons']:
    print('%-14s b%d %-10s LateOn %6.2f  COURIER %6.2f  delta %+6.2f  95%% [%+6.2f, %+6.2f] %s'
          % (a.dataset, c['nbits'], c['metric'], c['lateon'], c['courier'], c['delta'],
             c['ci95'][0], c['ci95'][1], 'excludes 0' if c['excludes_zero'] else 'includes 0'),
          flush=True)
