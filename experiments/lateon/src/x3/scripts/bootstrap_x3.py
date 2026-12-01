"""Paired percentile bootstrap of LateOn (per-query mean over three builds) minus COURIER SAQ2.

Construction identical to lateon_allcorpora_0923/scripts/bootstrap_vs_courier.py: resample the
400 query indices with replacement (numpy default_rng(20260923), 10,000 draws, one index matrix
per corpus shared by the four comparisons), 2.5 / 97.5 quantiles of the resampled mean paired
difference. delta > 0 means LateOn is ahead.

Two COURIER references, reported separately and never mixed:
  (i)  published single-seed COURIER: ce_ladder_0922/<corpus>/ladder.json,
       selector saq_b2 + cross-encoder/ettin-reranker-17m-v1
  (ii) three-seed COURIER per-query mean from the sibling job, if it exists:
       quality_seeds_0930/results/per_query/<corpus>__saq2ce__mean3.json
Self-check: the same code applied to the PUBLISHED single-run LateOn per-query scores must
reproduce the published bootstrap files exactly.
"""
import json
from pathlib import Path

import numpy as np

BASE = Path('/encore/runs/lateon_x3_0930')
QUALITY400 = Path('/encore/runs/campaign_0915/quality')
LADDER = Path('/encore/runs/ce_ladder_0922')
SIBLING = Path('/encore/runs/quality_seeds_0930/results/per_query')
PUBLISHED = Path('/encore/runs/lateon_allcorpora_0923/results')
ORDER = ['nq', 'climate-fever', 'fever', 'hotpotqa', 'dbpedia', 'msmarco']
DRAWS, SEED = 10000, 20260923
METRICS = [('mrr_at10', 'mrr10'), ('ndcg_at10', 'ndcg10')]


def contrast(lateon, courier, index):
    d = lateon - courier
    lo, hi = np.quantile(d[index].mean(1), [.025, .975])
    return dict(lateon=100 * float(lateon.mean()), courier=100 * float(courier.mean()),
                delta=100 * float(d.mean()), ci95=[100 * float(lo), 100 * float(hi)],
                excludes_zero=bool(lo > 0 or hi < 0))


def draw(n):
    return np.random.default_rng(SEED).integers(0, n, size=(DRAWS, n))


def ladder_reference(ds, qids):
    ladder = json.loads((LADDER / ds / 'ladder.json').read_text())
    assert ladder['selector'] == 'saq_b2', ladder['selector']
    model = ladder['models']['17m']
    assert model['model'] == 'cross-encoder/ettin-reranker-17m-v1', model['model']
    rows = {r['qid']: r for r in model['per_query']}
    assert set(rows) == set(qids)
    return ({m: np.array([rows[q][m] for q in qids]) for m, _ in METRICS},
            dict(source=str(LADDER / ds / 'ladder.json'), model=model['model'],
                 selector=ladder['selector'], R=ladder['R'], p=ladder['p'], means=model['means']))


def sibling_reference(ds, qids):
    path = SIBLING / ('%s__saq2ce__mean3.json' % ds)
    if not path.exists():
        return None, dict(source=str(path), present=False)
    data = json.loads(path.read_text())
    assert set(data['query_ids']) == set(qids) and len(data['query_ids']) == len(qids)
    pos = {q: i for i, q in enumerate(data['query_ids'])}
    order = [pos[q] for q in qids]
    return ({'ndcg_at10': np.array(data['ndcg10'])[order], 'mrr_at10': np.array(data['mrr10'])[order]},
            dict(source=str(path), present=True,
                 same_query_order=data['query_ids'] == qids,
                 means=dict(ndcg_at10=float(np.mean(data['ndcg10'])), mrr_at10=float(np.mean(data['mrr10'])))))


report = dict(draws=DRAWS, seed=SEED, sign='delta = LateOn minus COURIER SAQ2; positive means LateOn ahead',
              method='paired percentile bootstrap over the 400 shared queries; nominal 95%, no '
                     'multiplicity adjustment; LateOn per-query scores averaged over the three '
                     'builds BEFORE resampling',
              self_check={}, corpora={}, missing=[])

for ds in ORDER:
    qids = json.loads((QUALITY400 / ds / 'query_ids.json').read_text())
    index = draw(len(qids))
    courier_i, info_i = ladder_reference(ds, qids)

    # self-check against the published bootstrap file
    pubboot = json.loads((PUBLISHED / ('%s_bootstrap.json' % ds)).read_text())
    ok = True
    for c in pubboot['comparisons']:
        res = json.loads((PUBLISHED / ('%s_b%d.json' % (ds, c['nbits']))).read_text())
        mine = contrast(np.array([res['per_query'][q][c['metric']] for q in qids]),
                        courier_i[c['metric']], index)
        ok = ok and abs(mine['delta'] - c['delta']) < 1e-9 and \
            abs(mine['ci95'][0] - c['ci95'][0]) < 1e-9 and abs(mine['ci95'][1] - c['ci95'][1]) < 1e-9
    report['self_check'][ds] = dict(published_bootstrap_reproduced_exactly=bool(ok))

    have = all((BASE / 'results' / 'per_query' / ('%s__lateon_b%d__%s.json' % (ds, b, tag))).exists()
               for b in (1, 2) for tag in ('run1', 'run2', 'run3', 'mean3'))
    if not have:
        report['missing'].append(ds)
        continue
    courier_ii, info_ii = sibling_reference(ds, qids)
    entry = dict(reference_i_published_single_seed=info_i, reference_ii_three_seed_mean=info_ii,
                 vs_published_single_seed_courier=[], vs_three_seed_mean_courier=[])
    for b in (1, 2):
        lateon = {}
        for tag in ('run1', 'run2', 'run3', 'mean3'):
            data = json.loads((BASE / 'results' / 'per_query' / ('%s__lateon_b%d__%s.json' % (ds, b, tag))).read_text())
            assert data['query_ids'] == qids
            lateon[tag] = {'ndcg_at10': np.array(data['ndcg10']), 'mrr_at10': np.array(data['mrr10'])}
        for metric, _ in METRICS:
            for name, ref in (('vs_published_single_seed_courier', courier_i),
                              ('vs_three_seed_mean_courier', courier_ii)):
                if ref is None:
                    continue
                row = dict(nbits=b, metric=metric, **contrast(lateon['mean3'][metric], ref[metric], index))
                row['per_build'] = {tag: contrast(lateon[tag][metric], ref[metric], index)
                                    for tag in ('run1', 'run2', 'run3')}
                lows = [row['per_build'][t]['ci95'][0] for t in ('run1', 'run2', 'run3')]
                highs = [row['per_build'][t]['ci95'][1] for t in ('run1', 'run2', 'run3')]
                verdicts = [row['per_build'][t]['excludes_zero'] for t in ('run1', 'run2', 'run3')]
                row['per_build_ci_low_range'] = [min(lows), max(lows)]
                row['per_build_ci_high_range'] = [min(highs), max(highs)]
                row['per_build_verdicts_agree'] = len(set(verdicts)) == 1
                entry[name].append(row)
    report['corpora'][ds] = entry

(BASE / 'results' / 'BOOTSTRAP_x3.json').write_text(json.dumps(report, indent=2))
print('self-check (published bootstrap reproduced exactly):',
      json.dumps({k: v['published_bootstrap_reproduced_exactly'] for k, v in report['self_check'].items()}))
for name, title in (('vs_published_single_seed_courier', '(i) against PUBLISHED SINGLE-SEED COURIER (ce_ladder saq_b2 + ettin 17m)'),
                    ('vs_three_seed_mean_courier', '(ii) against THREE-SEED COURIER MEAN (sibling job)')):
    print('\n' + title)
    for ds in ORDER:
        if ds not in report['corpora']:
            continue
        rows = report['corpora'][ds][name]
        if not rows:
            print('%-14s not available' % ds)
            continue
        for c in rows:
            pb = c['per_build']
            print('%-14s b%d %-9s LateOn %7.3f COURIER %7.3f delta %+7.3f 95%% [%+7.3f, %+7.3f] %-10s | per build: %s' % (
                ds, c['nbits'], c['metric'], c['lateon'], c['courier'], c['delta'], c['ci95'][0], c['ci95'][1],
                'excludes 0' if c['excludes_zero'] else 'includes 0',
                '  '.join('%+.2f [%+.2f,%+.2f]%s' % (pb[t]['delta'], pb[t]['ci95'][0], pb[t]['ci95'][1],
                                                     '*' if pb[t]['excludes_zero'] else '')
                           for t in ('run1', 'run2', 'run3'))))
print('\nmissing corpora:', ', '.join(report['missing']) or 'none')
