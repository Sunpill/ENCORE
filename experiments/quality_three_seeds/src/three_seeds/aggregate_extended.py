"""Extended scope, three seeds: candidate budget R sweep and probe p sweep (quality only).

R sweep: SAQ1 and SAQ2 at the selected p, R in {32, 64, 128, 256}; SAQ2 also at the other of p = 64 / 128.
p sweep: FP32, SAQ1, SAQ2 at every p of the published grid, R = 32.
Contrasts use the per-query mean over the three seeds and the same bootstrap as aggregate.py.
usage: aggregate_extended.py MAPPING.json OUTDIR
"""
import json
import sys
from pathlib import Path

import numpy as np

RUNS = Path('/encore/runs')
R = RUNS / 'quality_seeds_0930'
QUALITY = RUNS / 'campaign_0915/quality'
ORDER = ['nq', 'hotpotqa', 'msmarco', 'fever', 'climate-fever', 'dbpedia']
SELECTED_P = {'nq': 128, 'hotpotqa': 128, 'msmarco': 64, 'fever': 128, 'climate-fever': 64, 'dbpedia': 128}
GRID = [1, 4, 16, 32, 64, 100, 128, 256, 512]
BUDGETS = [32, 64, 128, 256]
KEYS = ['ndcg_at10', 'mrr_at10', 'qrels_candidate_recall', 'ann_recall_at10', 'ann_top10_agreement']
DRAWS, SEED = 10000, 20260923


def spread(values):
    v = np.asarray(values, dtype=float)
    return dict(per_seed=[float(x) for x in v], mean=float(v.mean()), min=float(v.min()), max=float(v.max()))


def main():
    mapping, out = json.loads(Path(sys.argv[1]).read_text()), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    index = np.random.default_rng(SEED).integers(0, 400, size=(DRAWS, 400))

    def contrast(A, B):
        d = A.mean(0) - B.mean(0)
        lo, hi = np.quantile(d[index].mean(1), [.025, .975])
        return dict(delta_pp=100 * float(d.mean()), ci95_pp=[100 * float(lo), 100 * float(hi)],
                    per_seed_delta_pp=[100 * float((A[i] - B[i]).mean()) for i in range(len(A))])

    report = dict(mapping=mapping, corpora={})
    lines = [f'# extended scope, mapping {mapping["name"]}', '']
    for ds in ORDER:
        if ds not in mapping['builds']:
            continue
        qids = json.loads((QUALITY / ds / 'query_ids.json').read_text())
        p = SELECTED_P[ds]
        other = 64 if p == 128 else 128
        rows = {}
        for s, tag in sorted(mapping['builds'][ds].items()):
            obj = json.loads((R / 'results/cells' / ds / f'{ds}__{tag}__extended.json').read_text())
            assert obj['qids'] == qids
            for r in obj['results']:
                rows[s, r['policy'], r['selector'], r['p'], r['R'], r['scorer']] = r
        seeds = sorted(mapping['builds'][ds])

        def cell(selector, probe, budget, scorer='ce17m'):
            got = [rows[s, 'strict_cap1.5', selector, probe, budget, scorer] for s in seeds]
            entry = {k: spread([100 * g['means'][k] for g in got]) for k in KEYS}
            per = {k: np.array([[g['per_query'][q][k] for q in qids] for g in got]) for k in ('ndcg_at10', 'mrr_at10')}
            return entry, per

        block = dict(p=p, r_sweep={}, p_sweep={}, contrasts={})
        keep = {}
        for selector, probe in (('saq_b1', p), ('saq_b2', p), ('saq_b2', other)):
            for budget in BUDGETS:
                entry, per = cell(selector, probe, budget)
                block['r_sweep'][f'{selector}__p{probe}__R{budget}'] = entry
                keep[selector, probe, budget] = per
        for selector in ('exact_fp32', 'saq_b1', 'saq_b2'):
            for probe in GRID:
                entry, per = cell(selector, probe, 32)
                block['p_sweep'][f'{selector}__p{probe}__R32'] = entry
                keep[selector, probe, 32] = per
        for metric in ('ndcg_at10', 'mrr_at10'):
            for probe in (p, other):
                block['contrasts'][f'saq_b2__p{probe}__R32_minus_R256__{metric}'] = contrast(
                    keep['saq_b2', probe, 32][metric], keep['saq_b2', probe, 256][metric])
            for budget in BUDGETS:
                block['contrasts'][f'saq_b2_minus_saq_b1__p{p}__R{budget}__{metric}'] = contrast(
                    keep['saq_b2', p, budget][metric], keep['saq_b1', p, budget][metric])
            for a, b in ((64, 128), (128, 256), (256, 512)):
                block['contrasts'][f'exact_fp32__R32__p{b}_minus_p{a}__{metric}'] = contrast(
                    keep['exact_fp32', b, 32][metric], keep['exact_fp32', a, 32][metric])
        report['corpora'][ds] = block

        def fmt(e):
            return f'{e["mean"]:.2f} [{e["min"]:.2f}, {e["max"]:.2f}]'

        lines += [f'## {ds} (selected p = {p})', '', '### R sweep, mean [min, max] over three seeds',
                  '| selector | p | R | nDCG@10 | MRR@10 | CR@R | ANN recall (top-10 within R) |', '|---|---|---|---|---|---|---|']
        for selector, probe in (('saq_b1', p), ('saq_b2', p), ('saq_b2', other)):
            for budget in BUDGETS:
                e = block['r_sweep'][f'{selector}__p{probe}__R{budget}']
                lines.append(f'| {selector} | {probe} | {budget} | {fmt(e["ndcg_at10"])} | {fmt(e["mrr_at10"])} | '
                             f'{fmt(e["qrels_candidate_recall"])} | {fmt(e["ann_recall_at10"])} |')
        lines += ['', '### p sweep at R = 32, mean [min, max] over three seeds',
                  '| selector | p | nDCG@10 | MRR@10 | ANN top-10 agreement | CR@32 |', '|---|---|---|---|---|---|']
        for selector in ('exact_fp32', 'saq_b1', 'saq_b2'):
            for probe in GRID:
                e = block['p_sweep'][f'{selector}__p{probe}__R32']
                lines.append(f'| {selector} | {probe} | {fmt(e["ndcg_at10"])} | {fmt(e["mrr_at10"])} | '
                             f'{fmt(e["ann_top10_agreement"])} | {fmt(e["qrels_candidate_recall"])} |')
        lines += ['', '### contrasts (3-seed per-query mean, paired bootstrap)', '| contrast | delta | 95% CI | per-seed |', '|---|---|---|---|']
        for name, c in block['contrasts'].items():
            lines.append(f'| {name} | {c["delta_pp"]:+.2f} | [{c["ci95_pp"][0]:+.2f}, {c["ci95_pp"][1]:+.2f}] | '
                         + ', '.join(f'{v:+.2f}' for v in c['per_seed_delta_pp']) + ' |')
        lines.append('')
    (out / 'TABLES_extended.json').write_text(json.dumps(report, indent=1))
    (out / 'TABLES_extended.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
