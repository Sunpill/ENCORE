"""Per-query arrays, three-run means, aggregates and gates.

Reads results/<corpus>_b<nbits>_run<r>.json (merge_score.py output, one per run) and writes
  results/per_query/<corpus>__lateon_b<nbits>__run<r>.json   {"query_ids", "ndcg10", "mrr10"}
  results/per_query/<corpus>__lateon_b<nbits>__mean3.json    per-query mean over the three runs
  results/TABLE_x3.json                                       aggregates and gates
Query order is the campaign's (campaign_0915/quality/<corpus>/query_ids.json).
Published single-run values are read from the published result files, not typed in.
"""
import json
from pathlib import Path

import numpy as np

BASE = Path('/encore/runs/lateon_x3_0930')
QUALITY400 = Path('/encore/runs/campaign_0915/quality')
PUBLISHED = Path('/encore/runs/lateon_allcorpora_0923/results')
ORDER = ['nq', 'climate-fever', 'fever', 'hotpotqa', 'dbpedia', 'msmarco']
TOKENS = {'nq': 266464562, 'dbpedia': 328483283, 'climate-fever': 605272834, 'fever': 605267105,
          'hotpotqa': 343568091, 'msmarco': 626923386}
SEEDS = {1: 42, 2: 43, 3: 44}
GIB = 1024 ** 3
NDCG_BAND = 1.5

out_dir = BASE / 'results' / 'per_query'
out_dir.mkdir(parents=True, exist_ok=True)
table = dict(corpora={}, order=[], missing=[],
             seeds='run 1: PLAID seed not passed (library default 42); run 2: 43; run 3: 44',
             band='a run is flagged when |nDCG@10 - published| > %.1f points' % NDCG_BAND)
for ds in ORDER:
    files = {(b, r): BASE / 'results' / ('%s_b%d_run%d.json' % (ds, b, r)) for b in (1, 2) for r in (1, 2, 3)}
    if not all(f.exists() for f in files.values()):
        table['missing'].append(ds)
        continue
    qids = json.loads((QUALITY400 / ds / 'query_ids.json').read_text())
    entry = dict(queries=len(qids), cells={})
    for b in (1, 2):
        pub = json.loads((PUBLISHED / ('%s_b%d.json' % (ds, b))).read_text())
        assert set(pub['per_query']) == set(qids)
        runs, per_run = [], {}
        for r in (1, 2, 3):
            res = json.loads(files[(b, r)].read_text())
            assert set(res['per_query']) == set(qids) and res['queries'] == len(qids)
            ndcg = np.array([res['per_query'][q]['ndcg_at10'] for q in qids])
            mrr = np.array([res['per_query'][q]['mrr_at10'] for q in qids])
            assert abs(ndcg.mean() - res['ndcg_at10']) < 1e-12 and abs(mrr.mean() - res['mrr_at10']) < 1e-12
            (out_dir / ('%s__lateon_b%d__run%d.json' % (ds, b, r))).write_text(json.dumps(
                dict(query_ids=qids, ndcg10=ndcg.tolist(), mrr10=mrr.tolist())))
            per_run[r] = (ndcg, mrr)
            runs.append(dict(run=r, seed=SEEDS[r], ndcg10=100 * float(ndcg.mean()),
                             mrr10=100 * float(mrr.mean()), tokens=res['tokens'],
                             documents=res['documents'], index_bytes=res['index_bytes'],
                             index_gib=res['index_gib'], payload_gib=res['payload_gib'],
                             tokens_equal_published=res['tokens'] == TOKENS[ds] == pub['tokens'],
                             ndcg_minus_published=100 * (float(ndcg.mean()) - pub['ndcg_at10']),
                             mrr_minus_published=100 * (float(mrr.mean()) - pub['mrr_at10']),
                             outside_band=abs(100 * (float(ndcg.mean()) - pub['ndcg_at10'])) > NDCG_BAND))
        ndcg3 = np.mean([per_run[r][0] for r in (1, 2, 3)], axis=0)
        mrr3 = np.mean([per_run[r][1] for r in (1, 2, 3)], axis=0)
        (out_dir / ('%s__lateon_b%d__mean3.json' % (ds, b))).write_text(json.dumps(
            dict(query_ids=qids, ndcg10=ndcg3.tolist(), mrr10=mrr3.tolist(),
                 note='per-query mean over runs 1,2,3')))
        n = [x['ndcg10'] for x in runs]
        m = [x['mrr10'] for x in runs]
        ib = [x['index_bytes'] for x in runs]
        # how many queries change their top-10 score between builds
        moved = int(sum(1 for i in range(len(qids))
                        if len({round(float(per_run[r][0][i]), 12) for r in (1, 2, 3)}) > 1))
        entry['cells']['b%d' % b] = dict(
            runs=runs,
            ndcg10=dict(mean=float(np.mean(n)), min=float(min(n)), max=float(max(n)),
                        spread=float(max(n) - min(n)), sd=float(np.std(n, ddof=1)),
                        published=100 * pub['ndcg_at10']),
            mrr10=dict(mean=float(np.mean(m)), min=float(min(m)), max=float(max(m)),
                       spread=float(max(m) - min(m)), sd=float(np.std(m, ddof=1)),
                       published=100 * pub['mrr_at10']),
            index_bytes=dict(mean=float(np.mean(ib)), min=int(min(ib)), max=int(max(ib)),
                             published=pub['index_bytes']),
            index_gib=dict(mean=float(np.mean(ib)) / GIB, min=min(ib) / GIB, max=max(ib) / GIB,
                           published=pub['index_bytes'] / GIB),
            payload_gib=runs[0]['payload_gib'],
            tokens=runs[0]['tokens'], tokens_published=TOKENS[ds],
            token_gate=all(x['tokens_equal_published'] for x in runs),
            any_run_outside_band=any(x['outside_band'] for x in runs),
            queries_whose_ndcg_differs_between_runs=moved)
    table['corpora'][ds] = entry
    table['order'].append(ds)
(BASE / 'results' / 'TABLE_x3.json').write_text(json.dumps(table, indent=2))

print('%-14s %4s %-7s | %8s %8s %8s | %8s [%8s, %8s] %6s | %9s | %5s' % (
    'corpus', 'bits', 'metric', 'run1', 'run2', 'run3', 'mean', 'min', 'max', 'spread', 'published', 'flag'))
for ds in table['order']:
    for b in (1, 2):
        cell = table['corpora'][ds]['cells']['b%d' % b]
        for metric in ('ndcg10', 'mrr10'):
            v = [x[metric] for x in cell['runs']]
            a = cell[metric]
            flag = 'OUT' if metric == 'ndcg10' and cell['any_run_outside_band'] else ''
            print('%-14s %4d %-7s | %8.4f %8.4f %8.4f | %8.4f [%8.4f, %8.4f] %6.4f | %9.4f | %5s' % (
                ds, b, metric, v[0], v[1], v[2], a['mean'], a['min'], a['max'], a['spread'],
                a['published'], flag))
print()
print('%-14s %4s | %13s %6s | %9s | %10s %10s %10s | %9s' % (
    'corpus', 'bits', 'tokens', 'gate', 'payload', 'idx GiB r1', 'r2', 'r3', 'published'))
for ds in table['order']:
    for b in (1, 2):
        cell = table['corpora'][ds]['cells']['b%d' % b]
        g = [x['index_gib'] for x in cell['runs']]
        print('%-14s %4d | %13d %6s | %9.2f | %10.4f %10.4f %10.4f | %9.4f' % (
            ds, b, cell['tokens'], 'PASS' if cell['token_gate'] else 'FAIL', cell['payload_gib'],
            g[0], g[1], g[2], cell['index_gib']['published']))
print('\ncomplete corpora:', ', '.join(table['order']), '| missing:', ', '.join(table['missing']) or 'none')
