"""Three-seed aggregation: per-seed cells, mean [min, max], paired bootstrap, baseline contrasts, per-query files.

Bootstrap = the manuscript's and 20260927 bootstrap_x3.py's: one index matrix
default_rng(20260923).integers(0, 400, (10000, 400)), 2.5 / 97.5 quantiles of the resampled mean paired
difference, per-query scores averaged over the three seeds first, queries in the campaign order
(query_ids.json, which is the sorted string order).
usage: aggregate.py MAPPING.json OUTDIR
MAPPING: {"name":..., "scope":"core", "builds": {corpus: {"1": tag, "2": tag, "3": tag}}}
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

RUNS = Path('/encore/runs')
R = RUNS / 'quality_seeds_0930'
QUALITY = RUNS / 'campaign_0915/quality'
PACMANN = RUNS / 'baseline_x3_0927/quality/ARMS.json'
TIPTOE_RANK = RUNS / 'tiptoe_pca192_0922/tiptoe_results/queries.jsonl'
TIPTOE_CE = RUNS / 'review_calcs_0923/baseline_ce/tiptoe_ce17m_per_query.json'
PREP_NQ = RUNS / 'eval_0916/quality_campaign_1789487160/fresh_nq/sweep_prepared'
ORDER = ['nq', 'hotpotqa', 'msmarco', 'fever', 'climate-fever', 'dbpedia']
SELECTED_P = {'nq': 128, 'hotpotqa': 128, 'msmarco': 64, 'fever': 128, 'climate-fever': 64, 'dbpedia': 128}
DRAWS, SEED = 10000, 20260923
ARMS = {  # arm: (policy, selector, scorer)
    'estionly': ('strict_cap1.5', 'saq_b2', 'estimator_only'),
    'fp32ce': ('strict_cap1.5', 'exact_fp32', 'ce17m'),
    'saq1ce': ('strict_cap1.5', 'saq_b1', 'ce17m'),
    'saq2ce': ('strict_cap1.5', 'saq_b2', 'ce17m'),
    'saq2ce_unbounded': ('raw', 'saq_b2', 'ce17m'),
    'fp32ce_unbounded': ('raw', 'exact_fp32', 'ce17m'),
    'exhaustive': ('none', 'exhaustive', 'bi_encoder')}
EXTRA = ['qrels_candidate_recall', 'ann_recall_at10', 'ann_top10_agreement', 'probed_pool_qrels_recall', 'probed_pool_size']


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def spread(values):
    v = np.asarray(values, dtype=float)
    return dict(per_seed=[float(x) for x in v], mean=float(v.mean()), min=float(v.min()), max=float(v.max()),
                spread=float(v.max() - v.min()), sd_ddof1=float(v.std(ddof=1)) if len(v) > 1 else 0.0)


def main():
    mapping, out = json.loads(Path(sys.argv[1]).read_text()), Path(sys.argv[2])
    scope = mapping['scope']
    (out / 'per_query').mkdir(parents=True, exist_ok=True)
    index = np.random.default_rng(SEED).integers(0, 400, size=(DRAWS, 400))

    def ci(d):
        lo, hi = np.quantile(np.asarray(d)[index].mean(1), [.025, .975])
        return [100 * float(lo), 100 * float(hi)]

    def contrast(a, b):
        d = np.asarray(a) - np.asarray(b)
        lo_hi = ci(d)
        return dict(delta_pp=100 * float(d.mean()), ci95_pp=lo_hi, excludes_zero=bool(lo_hi[0] > 0 or lo_hi[1] < 0))

    report = dict(mapping=mapping, bootstrap=dict(draws=DRAWS, seed=SEED, quantiles=[2.5, 97.5],
                  order='campaign query_ids.json order (sorted string order)',
                  unit='per-query score averaged over the three seeds, then paired difference'), corpora={})
    manifest, per_query_all = {}, {}
    for ds in ORDER:
        if ds not in mapping['builds']:
            continue
        qids = json.loads((QUALITY / ds / 'query_ids.json').read_text())
        assert qids == sorted(qids) and len(qids) == 400
        p = SELECTED_P[ds]
        seeds, cells, sources = {}, {}, {}
        for s, tag in sorted(mapping['builds'][ds].items()):
            path = R / 'results/cells' / ds / f'{ds}__{tag}__{scope}.json'
            obj = json.loads(path.read_text())
            assert obj['qids'] == qids
            rows = {(r['policy'], r['selector'], r['p'], r['R'], r['scorer']): r for r in obj['results']}
            seeds[s] = dict(tag=tag, system_seed=obj['system_seed'], perm_seed=obj['perm_seed'],
                            saq_srand_seed=obj['saq_srand_seed'], centroids_sha256=obj['centroids_sha256'],
                            assignment=obj['assignment'], pair_counts=obj['pair_counts'])
            sources[s] = dict(path=str(path), sha256=sha(path))
            for arm, (policy, selector, scorer) in ARMS.items():
                key = (policy, selector, 0, 10, scorer) if arm == 'exhaustive' else (policy, selector, p, 32, scorer)
                cells[arm, s] = rows[key]
        block = dict(p=p, R=32, seeds=seeds, sources=sources, arms={}, contrasts={}, assignment={})
        for arm in ARMS:
            entry = {}
            for metric, short in (('ndcg_at10', 'ndcg10'), ('mrr_at10', 'mrr10')):
                M = np.array([[cells[arm, s]['per_query'][q][metric] for q in qids] for s in sorted(seeds)])
                entry[short] = spread(100 * M.mean(1))
                per_query_all[ds, arm, short] = M
            for metric in EXTRA:
                entry[metric] = spread([(100 if 'size' not in metric else 1) * cells[arm, s]['means'][metric] for s in sorted(seeds)])
            block['arms'][arm] = entry
            for i, s in enumerate(sorted(seeds)):
                name = f'{ds}__{arm}__seed{s}.json'
                payload = dict(query_ids=qids, ndcg10=[float(v) for v in per_query_all[ds, arm, 'ndcg10'][i]],
                               mrr10=[float(v) for v in per_query_all[ds, arm, 'mrr10'][i]])
                (out / 'per_query' / (name + '.tmp')).write_text(json.dumps(payload))
                (out / 'per_query' / (name + '.tmp')).replace(out / 'per_query' / name)
                manifest[name] = dict(build=seeds[s]['tag'], cells=sources[s]['path'])
            name = f'{ds}__{arm}__mean3.json'
            payload = dict(query_ids=qids, ndcg10=[float(v) for v in per_query_all[ds, arm, 'ndcg10'].mean(0)],
                           mrr10=[float(v) for v in per_query_all[ds, arm, 'mrr10'].mean(0)])
            (out / 'per_query' / (name + '.tmp')).write_text(json.dumps(payload))
            (out / 'per_query' / (name + '.tmp')).replace(out / 'per_query' / name)
            manifest[name] = dict(build=[seeds[s]['tag'] for s in sorted(seeds)], note='per-query mean over the three seeds')
        for name, a, b in (('saq2ce_minus_fp32ce', 'saq2ce', 'fp32ce'), ('saq1ce_minus_fp32ce', 'saq1ce', 'fp32ce'),
                           ('saq2ce_minus_saq1ce', 'saq2ce', 'saq1ce'), ('saq2ce_minus_estionly', 'saq2ce', 'estionly'),
                           ('saq2ce_minus_exhaustive', 'saq2ce', 'exhaustive'),
                           ('saq2ce_minus_saq2ce_unbounded', 'saq2ce', 'saq2ce_unbounded'),
                           ('fp32ce_minus_fp32ce_unbounded', 'fp32ce', 'fp32ce_unbounded')):
            block['contrasts'][name] = {}
            for short in ('ndcg10', 'mrr10'):
                A, B = per_query_all[ds, a, short], per_query_all[ds, b, short]
                c = contrast(A.mean(0), B.mean(0))
                c['per_seed_delta_pp'] = [100 * float((A[i] - B[i]).mean()) for i in range(len(A))]
                c['per_seed_ci95_pp'] = [ci(A[i] - B[i]) for i in range(len(A))]
                block['contrasts'][name][short] = c
        for key in ('spill_fraction', 'fallback_count', 'max', 'cells_at_cap'):
            block['assignment'][key] = [seeds[s]['assignment']['strict_cap1.5'][key] for s in sorted(seeds)]
        block['assignment']['raw_max_over_mean'] = [seeds[s]['assignment']['raw']['max_over_mean'] for s in sorted(seeds)]
        block['assignment']['raw_max'] = [seeds[s]['assignment']['raw']['max'] for s in sorted(seeds)]
        block['assignment']['capacity'] = seeds['1']['assignment']['strict_cap1.5']['cap']
        report['corpora'][ds] = block

    if 'nq' in report['corpora']:
        qids = json.loads((QUALITY / 'nq' / 'query_ids.json').read_text())
        qrels = json.loads((QUALITY / 'nq' / 'qrels.json').read_text())
        arms = json.loads(PACMANN.read_text())
        baselines = {}
        for dim in (192, 768):
            for arm, key in (('own', 'own_per_query'), ('+CE', 'ce17m_per_query')):
                for short, metric in (('ndcg10', 'ndcg_at10'), ('mrr10', 'mrr_at10')):
                    M = np.array([[arms[f'p{dim}_s{r}'][key][q][metric] for q in qids] for r in (1, 2, 3)])
                    baselines[f'Pacmann {dim} {arm}', short] = M.mean(0)
        doc_ids = json.loads((PREP_NQ / 'doc_ids.json').read_text())
        weight = [1 / np.log2(i + 2) for i in range(10)]
        tip_n, tip_m = [], []
        ranks = {}
        for line in TIPTOE_RANK.read_text().splitlines():
            rec = json.loads(line)
            ranks[rec['query_index']] = [x['Row'] for x in sorted(rec['scores'], key=lambda x: -x['Score'])]
        for i, q in enumerate(qids):
            rel = {d: g for d, g in qrels[q].items() if g > 0}
            ideal = sum(a * b for a, b in zip(sorted(rel.values(), reverse=True), weight))
            grades = [rel.get(doc_ids[r], 0) for r in ranks[i][:10]]
            tip_n.append(sum(a * b for a, b in zip(grades, weight)) / ideal)
            tip_m.append(next((1 / (k + 1) for k, v in enumerate(grades) if v > 0), 0.))
        baselines['Tiptoe own', 'ndcg10'], baselines['Tiptoe own', 'mrr10'] = np.array(tip_n), np.array(tip_m)
        tce = {r['qid']: r for r in json.loads(TIPTOE_CE.read_text())}
        baselines['Tiptoe +CE', 'ndcg10'] = np.array([tce[q]['ndcg_at10'] for q in qids])
        baselines['Tiptoe +CE', 'mrr10'] = np.array([tce[q]['mrr_at10'] for q in qids])
        rows = []
        for (name, short), b in baselines.items():
            A = per_query_all['nq', 'saq2ce', short]
            c = contrast(A.mean(0), b)
            rows.append(dict(baseline=name, metric=short, baseline_mean=100 * float(b.mean()),
                             courier_three_seed_mean=100 * float(A.mean()), **c,
                             per_seed_delta_pp=[100 * float((A[i] - b).mean()) for i in range(len(A))],
                             per_seed_ci95_pp=[ci(A[i] - b) for i in range(len(A))]))
        report['nq_baseline_contrasts'] = dict(
            sign='COURIER SAQ2 CE minus baseline; positive = COURIER ahead', rows=rows,
            sources=dict(pacmann=str(PACMANN), pacmann_sha256=sha(PACMANN), tiptoe_rankings=str(TIPTOE_RANK),
                         tiptoe_ce=str(TIPTOE_CE), tiptoe='deterministic, single run',
                         pacmann_unit='per-query mean over its three runs (p192_s1..3, p768_s1..3)'))
    (out / 'per_query' / 'MANIFEST.json').write_text(json.dumps(manifest, indent=1))
    (out / 'TABLES.json').write_text(json.dumps(report, indent=1))

    lines = [f'# mapping {mapping["name"]}', '']
    lines += ['| corpus | p | arm | metric | s=1 | s=2 | s=3 | mean | min | max |', '|---|---|---|---|---|---|---|---|---|---|']
    for ds, block in report['corpora'].items():
        for arm, entry in block['arms'].items():
            for short in ('ndcg10', 'mrr10', 'qrels_candidate_recall', 'ann_recall_at10', 'ann_top10_agreement'):
                e = entry[short]
                lines.append(f'| {ds} | {block["p"]} | {arm} | {short} | ' + ' | '.join(f'{v:.2f}' for v in e['per_seed'])
                             + f' | {e["mean"]:.2f} | {e["min"]:.2f} | {e["max"]:.2f} |')
    lines += ['', '| corpus | contrast | metric | delta (3-seed mean) | 95% CI | per-seed delta |', '|---|---|---|---|---|---|']
    for ds, block in report['corpora'].items():
        for name, entry in block['contrasts'].items():
            for short, c in entry.items():
                lines.append(f'| {ds} | {name} | {short} | {c["delta_pp"]:+.2f} | [{c["ci95_pp"][0]:+.2f}, {c["ci95_pp"][1]:+.2f}] | '
                             + ', '.join(f'{v:+.2f}' for v in c['per_seed_delta_pp']) + ' |')
    lines += ['', '| corpus | spill % s=1 | s=2 | s=3 | fallback | raw max/mean |', '|---|---|---|---|---|---|']
    for ds, block in report['corpora'].items():
        a = block['assignment']
        lines.append(f'| {ds} | ' + ' | '.join(f'{100 * v:.4f}' for v in a['spill_fraction']) + f' | {a["fallback_count"]} | '
                     + ', '.join(f'{v:.2f}' for v in a['raw_max_over_mean']) + ' |')
    if 'nq_baseline_contrasts' in report:
        lines += ['', '| baseline | metric | baseline | COURIER 3-seed | delta | 95% CI | per-seed delta |', '|---|---|---|---|---|---|---|']
        for r in report['nq_baseline_contrasts']['rows']:
            lines.append(f'| {r["baseline"]} | {r["metric"]} | {r["baseline_mean"]:.2f} | {r["courier_three_seed_mean"]:.2f} | '
                         f'{r["delta_pp"]:+.2f} | [{r["ci95_pp"][0]:+.2f}, {r["ci95_pp"][1]:+.2f}] | '
                         + ', '.join(f'{v:+.2f}' for v in r['per_seed_delta_pp']) + ' |')
    (out / 'TABLES.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
