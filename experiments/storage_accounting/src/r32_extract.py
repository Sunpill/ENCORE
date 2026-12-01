"""Assemble the R=32 evaluation from the campaign A1/A2 arms plus the new bit sweep.

Everything is re-derived from per-query records; a mean that disagrees with the
recorded mean by more than 1e-9 aborts. Output: extract/r32_extract.json and
extract/r32_summary.md under the run directory.
"""
import hashlib
import json
import sys
from pathlib import Path

RUN = Path(sys.argv[1])
CAMPAIGN = Path('/encore/runs/eval_0916/quality_campaign_1789487160')
ARM = {'nq': 'fresh_nq', 'hotpotqa': 'fresh_hotpotqa', 'msmarco': 'fresh_msmarco', 'fever': 'fresh_fever',
       'climate-fever': 'fresh_climate-fever', 'dbpedia': 'fresh_dbpedia'}  # fresh_fp32 arms, as data.json sources
ORDER = ['nq', 'hotpotqa', 'msmarco', 'fever', 'climate-fever', 'dbpedia']
R = 32
TOL = 0.005
BITS = [0.5, 1, 1.5, 2, 3, 4]
GRID = [1, 4, 16, 32, 64, 100, 128, 256, 512]
# Committed Table VIII values (manuscript/evaluation/table_native.tex), nDCG@10 x100, ColBERTv2 two-bit residuals.
COLBERT2_NDCG = {'nq': 56.56, 'hotpotqa': 66.52, 'msmarco': 44.57, 'fever': 79.06, 'climate-fever': 18.17, 'dbpedia': 43.99}
TIPTOE_NQ_NDCG = 30.86  # DenseOn768 adapter, Table VI
KEYS = ['mrr_at10', 'ndcg_at10', 'ann_top10_agreement', 'ann_recall_at10', 'qrels_candidate_recall']


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def load_rows(path):
    d = json.loads(Path(path).read_text())
    rows = []
    for r in d['results']:
        if r['policy'] != 'strict_cap1.5' or r['R'] != R:
            continue
        pq = r['per_query']
        values = list(pq.values()) if isinstance(pq, dict) else pq
        recomputed = {k: sum(v[k] for v in values) / len(values) for k in KEYS if k in values[0]}
        for k, v in recomputed.items():
            assert abs(v - r['means'][k]) < 1e-9, (path, r['selector'], r['p'], k, v, r['means'][k])
        rows.append(dict(selector=r['selector'], p=r['p'], R=r['R'], n=len(values),
                         means={k: r['means'][k] for k in KEYS if k in r['means']},
                         source_path=str(path), source_sha256=sha(path)))
    return rows


def select(rows, allowed=None):
    """PLAN.json rule: smallest p within TOL of the best MRR and nDCG; else smallest maximum regret."""
    cand = [r for r in rows if allowed is None or r['p'] in allowed]
    best = {k: max(r['means'][k] for r in cand) for k in ('mrr_at10', 'ndcg_at10')}
    feasible = [r for r in cand if all(best[k] - r['means'][k] <= TOL + 1e-12 for k in best)]
    chosen = min(feasible, key=lambda r: r['p']) if feasible else \
        min(cand, key=lambda r: (max(best[k] - r['means'][k] for k in best), r['p']))
    return chosen['p'], bool(feasible), best


def main():
    out = RUN / 'extract'
    out.mkdir(exist_ok=True)
    report, lines = {}, []
    for ds in ORDER:
        a1 = load_rows(CAMPAIGN / ARM[ds] / 'A1/results.json')
        new = load_rows(RUN / 'bitsweep' / ds / 'R32/results.json')
        fp32 = {r['p']: r for r in a1 if r['selector'] == 'exact_fp32'}
        saq1 = {r['p']: r for r in a1 if r['selector'] == 'saq_b1'}
        assert sorted(fp32) == GRID and sorted(saq1) == GRID, ds
        newmap = {(r['selector'], r['p']): r for r in new}
        p_yk, feas_yk, best_yk = select(list(fp32.values()), allowed={64, 128})
        p_all, feas_all, _ = select(list(fp32.values()))
        p_s1, feas_s1, _ = select(list(saq1.values()), allowed={64, 128})

        def cell(bits, p):
            return saq1[p] if bits == 1 else newmap[(f'saq_b{bits:g}', p)]

        p = p_yk
        ref = fp32[p]['means']
        quant = []
        for b in BITS:
            m = cell(b, p)['means']
            quant.append(dict(bits=b, **m, ndcg_pct_of_fp32=100 * m['ndcg_at10'] / ref['ndcg_at10'],
                              mrr_pct_of_fp32=100 * m['mrr_at10'] / ref['mrr_at10']))
        table2 = {name: {k: 100 * v for k, v in cell_m.items() if k in ('mrr_at10', 'ndcg_at10')}
                  for name, cell_m in (('fp32', ref), ('saq1', saq1[p]['means']), ('saq2', newmap[('saq_b2', p)]['means']))}
        probe = [dict(p=q, **fp32[q]['means']) for q in GRID]
        probe_saq1 = [dict(p=q, **saq1[q]['means']) for q in GRID]
        report[ds] = dict(selected_p=p, selection=dict(restricted_to_64_128=dict(p=p_yk, jointly_feasible=feas_yk, best=best_yk),
                                                        unrestricted=dict(p=p_all, jointly_feasible=feas_all),
                                                        saq1_restricted=dict(p=p_s1, jointly_feasible=feas_s1)),
                          table2=table2, quantization=quant, probe_fp32=probe, probe_saq1=probe_saq1,
                          sources=dict(A1=fp32[p]['source_path'], A1_sha256=fp32[p]['source_sha256'],
                                       new=newmap[('saq_b2', p)]['source_path'], new_sha256=newmap[('saq_b2', p)]['source_sha256']))
        b1, b4 = quant[1], quant[5]
        lines += [f'## {ds}: selected p={p} (restricted rule; unrestricted would pick {p_all}; SAQ1-based restricted {p_s1})',
                  f'- Table II (R=32): FP32 {table2["fp32"]["mrr_at10"]:.2f}/{table2["fp32"]["ndcg_at10"]:.2f} | '
                  f'SAQ1 {table2["saq1"]["mrr_at10"]:.2f}/{table2["saq1"]["ndcg_at10"]:.2f} | '
                  f'SAQ2 {table2["saq2"]["mrr_at10"]:.2f}/{table2["saq2"]["ndcg_at10"]:.2f} '
                  f'(SAQ2 = {100 * table2["saq2"]["ndcg_at10"] / table2["fp32"]["ndcg_at10"]:.2f}% of FP32 nDCG)',
                  f'- 1 -> 4 bits at p={p}: ANN top-10 agreement {100 * b1["ann_top10_agreement"]:.2f}% -> {100 * b4["ann_top10_agreement"]:.2f}%, '
                  f'nDCG {100 * b1["ndcg_at10"]:.2f} -> {100 * b4["ndcg_at10"]:.2f} ({100 * (b4["ndcg_at10"] - b1["ndcg_at10"]):+.2f} pp)',
                  f'- FP32 probe sweep (R=32) nDCG: ' + ', '.join(f'p{q}={100 * fp32[q]["means"]["ndcg_at10"]:.2f}' for q in GRID),
                  f'- p=1 FP32 nDCG {100 * fp32[1]["means"]["ndcg_at10"]:.2f}; 256->512: {100 * (fp32[512]["means"]["ndcg_at10"] - fp32[256]["means"]["ndcg_at10"]):+.2f} pp; '
                  f'64->128: {100 * (fp32[128]["means"]["ndcg_at10"] - fp32[64]["means"]["ndcg_at10"]):+.2f} pp',
                  f'- vs ColBERTv2 2-bit nDCG {COLBERT2_NDCG[ds]:.2f}: COURIER SAQ2 {table2["saq2"]["ndcg_at10"]:.2f} ({table2["saq2"]["ndcg_at10"] - COLBERT2_NDCG[ds]:+.2f})', '']
    # claims across corpora
    ratios = {ds: 100 * report[ds]['table2']['saq2']['ndcg_at10'] / report[ds]['table2']['fp32']['ndcg_at10'] for ds in ORDER}
    wins = [ds for ds in ORDER if report[ds]['table2']['saq2']['ndcg_at10'] > COLBERT2_NDCG[ds]]
    deltas = {ds: report[ds]['table2']['saq2']['ndcg_at10'] - COLBERT2_NDCG[ds] for ds in ORDER}
    claims = dict(min_saq2_pct_of_fp32=min(ratios.values()), saq2_pct_by_corpus=ratios,
                  colbert_wins=wins, colbert_deltas=deltas,
                  nq_p1_fp32_ndcg=100 * report['nq']['probe_fp32'][0]['ndcg_at10'], tiptoe_nq_ndcg=TIPTOE_NQ_NDCG)
    lines = ['# R=32 extraction', '',
             f'- min SAQ2/FP32 nDCG over six corpora: {claims["min_saq2_pct_of_fp32"]:.2f}%',
             f'- COURIER SAQ2 (R=32, selected p) beats ColBERTv2 2-bit on {len(wins)}/6: {wins}; deltas ' +
             ', '.join(f'{ds} {d:+.2f}' for ds, d in deltas.items()),
             f'- NQ p=1 FP32 nDCG (R=32): {claims["nq_p1_fp32_ndcg"]:.2f} vs Tiptoe {TIPTOE_NQ_NDCG}', ''] + lines
    (out / 'r32_extract.json').write_text(json.dumps(dict(R=R, tolerance=TOL, datasets=report, claims=claims), indent=2))
    (out / 'r32_summary.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
