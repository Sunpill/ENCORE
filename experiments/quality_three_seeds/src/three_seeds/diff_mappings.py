"""Quantify how far one 3-seed mapping moved from another, cell by cell.

Used for A2: the legacy-input primary (pub_s1, leg_s2, leg_s3) against the substitute-input primary
reported on 2026-09-30 (pub_s1, sub_s2, sub_s3 for the five corpora; NQ unchanged).
usage: diff_mappings.py OLD_TABLES.json NEW_TABLES.json OUT_PREFIX
"""
import json
import sys
from pathlib import Path

ARMS = ['exhaustive', 'estionly', 'fp32ce', 'saq1ce', 'saq2ce', 'saq2ce_unbounded', 'fp32ce_unbounded']
CONTRASTS = ['saq2ce_minus_fp32ce', 'saq1ce_minus_fp32ce', 'saq2ce_minus_saq1ce', 'saq2ce_minus_estionly',
             'saq2ce_minus_exhaustive', 'saq2ce_minus_saq2ce_unbounded', 'fp32ce_minus_fp32ce_unbounded']
RECALLS = ['qrels_candidate_recall', 'ann_recall_at10', 'ann_top10_agreement']

old = json.loads(Path(sys.argv[1]).read_text())
new = json.loads(Path(sys.argv[2]).read_text())
prefix = Path(sys.argv[3])
report = dict(old_mapping=old['mapping'], new_mapping=new['mapping'], corpora={})
lines = ['# A2 delta: legacy-input primary minus substitute-input primary (2026-09-30)', '',
         f"old = {old['mapping']['name']}", f"new = {new['mapping']['name']}", '',
         '## per-arm nDCG@10 and MRR@10 (x100): seed values, mean [min, max], and the change',
         '| corpus | arm | metric | old s=1/2/3 | new s=1/2/3 | old mean [min,max] | new mean [min,max] | d(mean) | d(s2) | d(s3) |',
         '|---|---|---|---|---|---|---|---|---|---|']
for ds in new['corpora']:
    if ds not in old['corpora']:
        continue
    o, n = old['corpora'][ds], new['corpora'][ds]
    block = dict(seeds_old={k: v['tag'] for k, v in o['seeds'].items()},
                 seeds_new={k: v['tag'] for k, v in n['seeds'].items()}, arms={}, contrasts={}, assignment={})
    for arm in ARMS:
        block['arms'][arm] = {}
        for metric in ['ndcg10', 'mrr10'] + RECALLS:
            a, b = o['arms'][arm][metric], n['arms'][arm][metric]
            d = dict(old=a, new=b, delta_mean=b['mean'] - a['mean'],
                     delta_per_seed=[y - x for x, y in zip(a['per_seed'], b['per_seed'])])
            block['arms'][arm][metric] = d
            if metric in ('ndcg10', 'mrr10'):
                lines.append(f"| {ds} | {arm} | {metric} | " + '/'.join(f'{v:.2f}' for v in a['per_seed'])
                             + ' | ' + '/'.join(f'{v:.2f}' for v in b['per_seed'])
                             + f" | {a['mean']:.2f} [{a['min']:.2f}, {a['max']:.2f}]"
                             + f" | {b['mean']:.2f} [{b['min']:.2f}, {b['max']:.2f}]"
                             + f" | {d['delta_mean']:+.2f} | {d['delta_per_seed'][1]:+.2f} | {d['delta_per_seed'][2]:+.2f} |")
    for name in CONTRASTS:
        block['contrasts'][name] = {}
        for metric in ('ndcg10', 'mrr10'):
            a, b = o['contrasts'][name][metric], n['contrasts'][name][metric]
            block['contrasts'][name][metric] = dict(
                old_delta_pp=a['delta_pp'], new_delta_pp=b['delta_pp'], change_pp=b['delta_pp'] - a['delta_pp'],
                old_ci95_pp=a['ci95_pp'], new_ci95_pp=b['ci95_pp'],
                old_per_seed=a['per_seed_delta_pp'], new_per_seed=b['per_seed_delta_pp'])
    for key in ('spill_fraction', 'fallback_count', 'raw_max_over_mean'):
        block['assignment'][key] = dict(old=o['assignment'][key], new=n['assignment'][key])
    report['corpora'][ds] = block

lines += ['', '## contrasts (pp): 3-seed per-query-mean difference and its 95% interval',
          '| corpus | contrast | metric | old | new | change |', '|---|---|---|---|---|---|']
for ds, block in report['corpora'].items():
    for name in CONTRASTS:
        for metric in ('ndcg10', 'mrr10'):
            c = block['contrasts'][name][metric]
            lines.append(f"| {ds} | {name} | {metric} | {c['old_delta_pp']:+.2f} [{c['old_ci95_pp'][0]:+.2f}, {c['old_ci95_pp'][1]:+.2f}] "
                         f"| {c['new_delta_pp']:+.2f} [{c['new_ci95_pp'][0]:+.2f}, {c['new_ci95_pp'][1]:+.2f}] | {c['change_pp']:+.2f} |")
lines += ['', '## spill % (per seed) and fallback', '| corpus | old spill | new spill | old fallback | new fallback |', '|---|---|---|---|---|']
for ds, block in report['corpora'].items():
    a = block['assignment']
    lines.append(f"| {ds} | " + '/'.join(f'{100 * v:.4f}' for v in a['spill_fraction']['old'])
                 + ' | ' + '/'.join(f'{100 * v:.4f}' for v in a['spill_fraction']['new'])
                 + f" | {a['fallback_count']['old']} | {a['fallback_count']['new']} |")

if 'nq_baseline_contrasts' in new and 'nq_baseline_contrasts' in old:
    lines += ['', '## NQ baseline contrasts (COURIER SAQ2 CE minus baseline, pp)',
              '| baseline | metric | old | new | change |', '|---|---|---|---|---|']
    om = {(r['baseline'], r['metric']): r for r in old['nq_baseline_contrasts']['rows']}
    rows = []
    for r in new['nq_baseline_contrasts']['rows']:
        a = om[r['baseline'], r['metric']]
        rows.append(dict(baseline=r['baseline'], metric=r['metric'], old_delta_pp=a['delta_pp'],
                         new_delta_pp=r['delta_pp'], change_pp=r['delta_pp'] - a['delta_pp'],
                         old_ci95_pp=a['ci95_pp'], new_ci95_pp=r['ci95_pp']))
        lines.append(f"| {r['baseline']} | {r['metric']} | {a['delta_pp']:+.2f} [{a['ci95_pp'][0]:+.2f}, {a['ci95_pp'][1]:+.2f}] "
                     f"| {r['delta_pp']:+.2f} [{r['ci95_pp'][0]:+.2f}, {r['ci95_pp'][1]:+.2f}] | {r['delta_pp'] - a['delta_pp']:+.2f} |")
    report['nq_baseline_contrasts'] = rows

worst = []
for ds, block in report['corpora'].items():
    for arm in ARMS:
        for metric in ('ndcg10', 'mrr10'):
            d = block['arms'][arm][metric]
            worst.append((abs(d['delta_mean']), ds, arm, metric, d['delta_mean']))
worst.sort(reverse=True)
report['largest_mean_changes'] = [dict(corpus=w[1], arm=w[2], metric=w[3], delta=w[4]) for w in worst[:12]]
lines += ['', '## largest changes in a 3-seed mean (pp)'] + \
         [f"- {w[1]} {w[2]} {w[3]}: {w[4]:+.2f}" for w in worst[:12]]
prefix.parent.mkdir(parents=True, exist_ok=True)
Path(str(prefix) + '.json').write_text(json.dumps(report, indent=1))
Path(str(prefix) + '.md').write_text('\n'.join(lines) + '\n')
print('\n'.join(lines[-16:]))
print('wrote', str(prefix) + '.json', str(prefix) + '.md')
