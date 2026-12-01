"""Three-run aggregation of the ColBERTv2 quality numbers and the paired bootstrap against COURIER SAQ2.

Aggregates: per (corpus, config) the three per-run means, their mean, min and max (nDCG@10, MRR@10, x100).
Bootstrap: paired percentile bootstrap over the 400 shared queries, 10,000 resamples, seed 20260923,
one index matrix default_rng(20260923).integers(0, 400, (10000, 400)), 2.5/97.5 quantiles of the
resampled mean paired difference (the construction of lateon_allcorpora_0923/bootstrap_vs_courier.py
and baseline_x3_0927/quality/bootstrap_x3.py). ColBERTv2's per-query score is its mean over
the three runs. delta = ColBERTv2 minus COURIER SAQ2; positive means ColBERTv2 is ahead.
  reference (i)  published single-seed COURIER per-query scores, ce_ladder_0922/<corpus>/ladder.json
  reference (ii) the sibling job's three-seed COURIER per-query mean, if present
"""
import argparse
import json
from pathlib import Path

import numpy as np

from cx_common import RUNS_ROOT, CONFIGS, DATASETS, PUBLISHED_RESULTS, QUERY_DIR, RESULTS, SEEDS, read, save, sha

DRAWS, SEED = 10000, 20260923
LADDER = RUNS_ROOT / 'ce_ladder_0922'
SIBLING = RUNS_ROOT / 'quality_seeds_0930/results/per_query'
TABLE_V = {'nq': [54.22, 55.08, 56.46, 56.56], 'hotpotqa': [62.31, 65.10, 64.16, 66.52],
           'msmarco': [42.24, 43.74, 43.39, 44.57], 'fever': [76.77, 77.94, 77.71, 79.06],
           'climate-fever': [17.20, 16.94, 18.25, 18.17], 'dbpedia': [40.64, 43.13, 42.27, 43.99]}
TABLE_V_MRR_CB1_256 = {'nq': 49.63, 'hotpotqa': 83.14, 'msmarco': 36.00, 'fever': 77.26,
                       'climate-fever': 23.92, 'dbpedia': 71.05}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--datasets', nargs='+', default=DATASETS)
    p.add_argument('--out', type=Path, default=RESULTS / 'aggregate')
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    index = rng.integers(0, 400, size=(DRAWS, 400))

    def ci(d):
        lo, hi = np.quantile(d[index].mean(1), [.025, .975])
        return [100 * float(lo), 100 * float(hi)]

    quality, deltas, boot_i, boot_ii, gate, inputs = [], [], [], [], [], {}
    missing_sibling = []
    for dataset in args.datasets:
        qids = read(QUERY_DIR / dataset / 'prepared' / 'query_ids.json')
        per = {}
        for config in CONFIGS:
            runs = []
            for run in (1, 2, 3):
                path = RESULTS / 'per_query' / f'{dataset}__colbert_{config}__run{run}.json'
                item = read(path)
                assert item['query_ids'] == qids and item['seed'] == SEEDS[run]
                inputs[str(path)] = sha(path)
                runs.append(item)
            mean3 = read(RESULTS / 'per_query' / f'{dataset}__colbert_{config}__mean3.json')
            assert mean3['query_ids'] == qids
            for metric in ('ndcg10', 'mrr10'):
                M = np.array([r[metric] for r in runs], dtype=np.float64)
                assert np.allclose(M.mean(0), np.array(mean3[metric]), rtol=0, atol=1e-15)
                values = 100 * M.mean(1)
                quality.append(dict(dataset=dataset, config=config, metric=metric,
                                    per_run=[float(v) for v in values], mean=float(values.mean()),
                                    min=float(values.min()), max=float(values.max()),
                                    spread_max_minus_min=float(values.max() - values.min()),
                                    sd_ddof1=float(values.std(ddof=1)), label='MEASURED'))
                per[(config, metric)] = M
        published = read(PUBLISHED_RESULTS[dataset])
        assert published['query_ids'] == qids
        for i, config in enumerate(CONFIGS):
            old_ndcg = 100 * float(np.mean([published['configs'][config]['per_query'][q]['ndcg_at10'] for q in qids]))
            old_mrr = 100 * float(np.mean([published['configs'][config]['per_query'][q]['mrr_at10'] for q in qids]))
            mine_ndcg = 100 * float(per[(config, 'ndcg10')][0].mean())
            mine_mrr = 100 * float(per[(config, 'mrr10')][0].mean())
            old_rows = published['configs'][config]['per_query']
            same_ndcg = sum(old_rows[q]['ndcg_at10'] == v for q, v in zip(qids, per[(config, 'ndcg10')][0]))
            same_mrr = sum(old_rows[q]['mrr_at10'] == v for q, v in zip(qids, per[(config, 'mrr10')][0]))
            gate.append(dict(dataset=dataset, config=config, run1_ndcg=mine_ndcg, published_record_ndcg=old_ndcg,
                             table_v_ndcg=TABLE_V[dataset][i], run1_mrr=mine_mrr, published_record_mrr=old_mrr,
                             table_v_mrr=TABLE_V_MRR_CB1_256[dataset] if config == 'b1_p2_r256' else None,
                             queries_with_identical_ndcg=int(same_ndcg), queries_with_identical_mrr=int(same_mrr),
                             exact_per_query=bool(same_ndcg == 400 and same_mrr == 400),
                             matches_table_v_two_decimals=bool(round(mine_ndcg, 2) == TABLE_V[dataset][i])))
        for bits in (1, 2):
            for metric in ('ndcg10', 'mrr10'):
                low, high = per[(f'b{bits}_p2_r256', metric)], per[(f'b{bits}_p2_r8192', metric)]
                each = 100 * (low.mean(1) - high.mean(1))
                deltas.append(dict(dataset=dataset, bits=bits, metric=metric,
                                   definition='R=256 minus R=8192, points', per_run=[float(v) for v in each],
                                   mean=float(each.mean()), min=float(each.min()), max=float(each.max()),
                                   label='MEASURED'))
        ladder = read(LADDER / dataset / 'ladder.json')
        inputs[str(LADDER / dataset / 'ladder.json')] = sha(LADDER / dataset / 'ladder.json')
        assert ladder['selector'] == 'saq_b2' and ladder['R'] == 32, (ladder['selector'], ladder['R'])
        model = ladder['models']['17m']
        assert model['model'] == 'cross-encoder/ettin-reranker-17m-v1', model['model']
        courier = {r['qid']: r for r in model['per_query']}
        assert set(courier) == set(qids)
        reference_i = dict(ndcg10=np.array([courier[q]['ndcg_at10'] for q in qids]),
                           mrr10=np.array([courier[q]['mrr_at10'] for q in qids]))
        reference_ii = None
        sibling = SIBLING / f'{dataset}__saq2ce__mean3.json'
        if sibling.exists():
            item = read(sibling)
            inputs[str(sibling)] = sha(sibling)
            assert set(item['query_ids']) == set(qids) and len(item['query_ids']) == 400
            position = {q: i for i, q in enumerate(item['query_ids'])}
            order = [position[q] for q in qids]
            reference_ii = dict(ndcg10=np.array(item['ndcg10'], dtype=np.float64)[order],
                                mrr10=np.array(item['mrr10'], dtype=np.float64)[order])
        else:
            missing_sibling.append(dataset)
        for config in CONFIGS:
            for metric in ('ndcg10', 'mrr10'):
                mine = per[(config, metric)].mean(0)
                for name, reference, target in (('published single-seed COURIER SAQ2 (ladder.json, saq_b2 + ettin-17m)',
                                                 reference_i, boot_i),
                                                ('three-seed COURIER SAQ2 per-query mean (sibling job)',
                                                 reference_ii, boot_ii)):
                    if reference is None:
                        continue
                    d = mine - reference[metric]
                    interval = ci(d)
                    target.append(dict(dataset=dataset, config=config, metric=metric, courier_reference=name,
                                       colbert_three_run_mean=100 * float(mine.mean()),
                                       courier=100 * float(reference[metric].mean()),
                                       delta=100 * float(d.mean()), ci95=interval,
                                       excludes_zero=bool(interval[0] > 0 or interval[1] < 0),
                                       label='MEASURED (bootstrap over measured per-query scores)'))
    out = dict(datasets=args.datasets, configs=CONFIGS, seeds=SEEDS, queries=400, draws=DRAWS, bootstrap_seed=SEED,
               sign='delta = ColBERTv2 (three-run per-query mean) minus COURIER SAQ2; positive means ColBERTv2 ahead',
               method='paired percentile bootstrap over the 400 shared queries, nominal 95%, no multiplicity adjustment',
               quality=quality, r256_minus_r8192=deltas, gate_run1_vs_published=gate,
               bootstrap_vs_published_single_seed_courier=boot_i,
               bootstrap_vs_three_seed_courier=boot_ii,
               three_seed_courier_missing_for=missing_sibling, input_sha256=inputs)
    save(args.out / 'AGGREGATE.json', out)
    lines = []
    names = {'b1_p2_r256': 'CB1/256', 'b1_p2_r8192': 'CB1/8192', 'b2_p2_r256': 'CB2/256', 'b2_p2_r8192': 'CB2/8192'}
    for metric, title in (('ndcg10', 'nDCG@10'), ('mrr10', 'MRR@10')):
        lines += [f'### {title} x100, 400 queries: run1 / run2 / run3, mean [min, max]', '',
                  '| Corpus | ' + ' | '.join(names[c] for c in CONFIGS) + ' |', '|---|' + '---|' * len(CONFIGS)]
        for dataset in args.datasets:
            cells = []
            for config in CONFIGS:
                q = next(x for x in quality if (x['dataset'], x['config'], x['metric']) == (dataset, config, metric))
                cells.append('%.2f / %.2f / %.2f, **%.2f** [%.2f, %.2f]' % (*q['per_run'], q['mean'], q['min'], q['max']))
            lines.append(f'| {dataset} | ' + ' | '.join(cells) + ' |')
        lines.append('')
    lines += ['### R=256 minus R=8192 (points), three-run mean [min, max over runs]', '',
              '| Corpus | 1-bit nDCG | 2-bit nDCG | 1-bit MRR | 2-bit MRR |', '|---|---|---|---|---|']
    for dataset in args.datasets:
        cells = []
        for metric in ('ndcg10', 'mrr10'):
            for bits in (1, 2):
                q = next(x for x in deltas if (x['dataset'], x['bits'], x['metric']) == (dataset, bits, metric))
                cells.append('%+.2f [%+.2f, %+.2f]' % (q['mean'], q['min'], q['max']))
        lines.append(f'| {dataset} | ' + ' | '.join(cells) + ' |')
    lines.append('')
    for metric in ('ndcg10', 'mrr10'):
        for bits in (1, 2):
            values = [x['mean'] for x in deltas if x['bits'] == bits and x['metric'] == metric]
            lines.append('- %s %d-bit: three-run mean change ranges over corpora from %+.2f to %+.2f'
                         % (metric, bits, min(values), max(values)))
    lines.append('')
    for title, rows in (('(i) against the published single-seed COURIER SAQ2', boot_i),
                        ('(ii) against the three-seed COURIER SAQ2 mean', boot_ii)):
        lines += [f'### Bootstrap {title}: delta = ColBERTv2 - COURIER, 95% CI', '']
        if not rows:
            lines += ['not available', '']
            continue
        for metric, label in (('ndcg10', 'nDCG@10'), ('mrr10', 'MRR@10')):
            lines += [f'{label}', '', '| Corpus | COURIER | ' + ' | '.join(names[c] for c in CONFIGS) + ' |',
                      '|---|---|' + '---|' * len(CONFIGS)]
            for dataset in args.datasets:
                mine = [x for x in rows if x['dataset'] == dataset and x['metric'] == metric]
                if not mine:
                    continue
                cells = []
                for config in CONFIGS:
                    x = next(y for y in mine if y['config'] == config)
                    cells.append('%.2f: %+.2f [%+.2f, %+.2f]%s' % (x['colbert_three_run_mean'], x['delta'],
                                 x['ci95'][0], x['ci95'][1], ' *' if x['excludes_zero'] else ''))
                lines.append(f'| {dataset} | %.2f | ' % mine[0]['courier'] + ' | '.join(cells) + ' |')
            lines.append('')
    lines += ['### Gate: run 1 (seed 20260915) against the published record', '',
              '| Corpus | config | run1 nDCG | published nDCG | Table V | identical queries (nDCG / MRR) |',
              '|---|---|---|---|---|---|']
    for g in gate:
        lines.append('| %s | %s | %.4f | %.4f | %.2f | %d / %d |' % (g['dataset'], g['config'], g['run1_ndcg'],
                     g['published_record_ndcg'], g['table_v_ndcg'], g['queries_with_identical_ndcg'],
                     g['queries_with_identical_mrr']))
    (args.out / 'TABLES.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines), flush=True)


if __name__ == '__main__':
    main()
