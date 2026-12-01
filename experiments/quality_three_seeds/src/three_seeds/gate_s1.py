"""Correctness gate: the rebuilt s=1 build against the published artefacts and per-query results.

Compares, for one corpus and one build tag (pub_s1, or leg_s1 when the centroids were retrained):
  index artefacts  centroids, centroids_pca.f32, assignment_raw/strict .u32, probes (512 per query),
                   exact FP32 candidate lists (both policies, nine p), pool metrics, exhaustive top-10
  codecs           SAQ1 / SAQ2 packed and parameter files (sha256 recorded before deletion)
  candidates       SAQ1 at nine p (campaign A1), SAQ2 at p 64/128 (20260922 R=32 sweep): lists and TSV sha256
  metrics          every per-query field of every published cell that this job also computed,
                   and the Table II cells to two decimals
usage: gate_s1.py DATASET TAG CELLS.json OUT.json
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

RUNS = Path('/encore/runs')
R = RUNS / 'quality_seeds_0930'
CAMPAIGN = RUNS / 'eval_0916/quality_campaign_1789487160'
SWEEP = RUNS / 'r32_sweep_0922/bitsweep'
QUALITY = RUNS / 'campaign_0915/quality'
TABLE2 = {  # corpus: p, Exhaustive, Esti-only, FP32 CE, SAQ1 CE, SAQ2 CE  (nDCG@10 x100), then MRR FP32/SAQ1/SAQ2
    'nq': (128, 57.81, 54.35, 61.76, 61.31, 61.65, 58.03, 57.96, 57.92),
    'hotpotqa': (128, 75.00, 69.86, 76.55, 75.71, 76.25, 91.58, 91.36, 91.35),
    'msmarco': (64, 44.21, 42.20, 41.93, 40.72, 41.96, 35.84, 34.94, 35.85),
    'fever': (128, 90.94, 86.75, 89.04, 88.88, 88.96, 90.39, 90.42, 90.51),
    'climate-fever': (64, 36.78, 36.29, 40.80, 40.19, 40.33, 53.96, 53.76, 53.34),
    'dbpedia': (128, 44.55, 39.96, 42.03, 41.97, 42.13, 74.51, 74.73, 73.68)}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def main():
    ds, tag, cells_path, out = sys.argv[1], sys.argv[2], Path(sys.argv[3]), Path(sys.argv[4])
    build = R / 'work/builds' / ds / tag
    mine, arm = build / 'prepared', CAMPAIGN / f'fresh_{ds}'
    pub, pub_sweep = arm / 'fp32_prepared', arm / 'sweep_prepared'
    checks, failures = {}, []

    def check(name, ok, **detail):
        checks[name] = dict(ok=bool(ok), **detail)
        if not ok:
            failures.append(name)

    c = np.load(mine / 'centroids.npy')
    ref = np.load(QUALITY / ds / 'quantizer_raw.npz')['centroids'].astype(np.float32)
    check('centroids_bit_identical', np.array_equal(c, ref), rows_identical=int(np.all(c == ref, axis=1).sum()),
          max_abs_diff=float(np.abs(c - ref).max()))
    for name in ('centroids_pca.f32', 'assignment_raw.u32', 'assignment_strict_cap1.5.u32'):
        check('file_' + name, sha(mine / name) == sha(pub / name), sha256=sha(mine / name))
    check('probes_512', sha(mine / 'probes.u32') == sha(pub_sweep / 'probes.u32'), sha256=sha(mine / 'probes.u32'))
    stats = json.loads((mine / 'assignment_stats.json').read_text())['strict_cap1.5']
    pstats = json.loads((pub / 'assignment_stats.json').read_text())['strict_cap1.5']
    check('spill_fraction', stats['spill_fraction'] == pstats['spill_fraction'], mine=stats['spill_fraction'],
          published=pstats['spill_fraction'], fallback=stats['fallback_count'], published_fallback=pstats['fallback_count'])
    for name in ('exact_top10.json', 'pool_metrics.json', 'exact_candidates.json'):
        a, b = json.loads((mine / name).read_text()), json.loads((pub_sweep / name).read_text())
        check('content_' + name, a == b)
    done = json.loads((build / 'codec_search.done.json').read_text())
    for bits in ('1', '2'):
        info = done['codecs'][f'strict_cap1.5__saq_b{bits}']
        prefix = arm / 'codecs' / f'strict_cap1.5__saq_b{bits}'
        check(f'codec_b{bits}_packed', info['packed_sha256'] == sha(str(prefix) + '.packed.bin'), sha256=info['packed_sha256'])
        check(f'codec_b{bits}_parameters', info['parameters_sha256'] == sha(str(prefix) + '.parameters.bin'),
              sha256=info['parameters_sha256'])
    saq = {x['name']: x for x in json.loads((build / 'saq_candidates.json').read_text())['configs']}
    published = {x['name']: x for x in json.loads((arm / 'A1_candidates.json').read_text())['configs']}
    published.update({x['name']: x for x in json.loads((SWEEP / ds / 'R32_candidates.json').read_text())['configs']})
    compared = 0
    for name, x in saq.items():
        if name not in published:
            continue
        compared += 1
        y = published[name]
        if x['routed'] != y['routed'] or x['candidate_file_sha256'] != y['candidate_file_sha256']:
            differing = sum(x['routed'][q] != y['routed'][q] for q in x['routed'])
            check('candidates_' + name, False, differing_queries=differing)
    check('saq_candidate_lists', not any(k.startswith('candidates_') for k in failures), compared=compared)

    cells = json.loads(cells_path.read_text())
    assert cells['dataset'] == ds and cells['tag'] == tag
    rows = {}
    for path in (arm / 'A1/results.json', arm / 'A2/results.json', SWEEP / ds / 'R32/results.json'):
        for r in json.loads(path.read_text())['results']:
            rows[r['config'], r['R']] = (r, str(path))
    cell_checks, worst = [], 0.0
    for r in cells['results']:
        if r['scorer'] != 'ce17m' or (r['config'], r['R']) not in rows:
            continue
        ref_row, source = rows[r['config'], r['R']]
        delta = 0.0
        for q in cells['qids']:
            for key, value in r['per_query'][q].items():
                delta = max(delta, abs(value - ref_row['per_query'][q][key]))
        worst = max(worst, delta)
        cell_checks.append(dict(config=r['config'], R=r['R'], max_abs_per_query_difference=delta,
                                ndcg=100 * r['means']['ndcg_at10'], published_ndcg=100 * ref_row['means']['ndcg_at10'],
                                mrr=100 * r['means']['mrr_at10'], published_mrr=100 * ref_row['means']['mrr_at10'],
                                source=source))
    check('per_query_metrics_equal_published', bool(cell_checks) and worst < 1e-12, cells=len(cell_checks),
          worst_abs_difference=worst)

    p, exh, esti, fp32, saq1, saq2, mfp32, msaq1, msaq2 = TABLE2[ds]
    got = {(r['selector'], r['policy'], r['p'], r['R'], r['scorer']): r['means'] for r in cells['results']}
    table = {'Exhaustive': (got['exhaustive', 'none', 0, 10, 'bi_encoder']['ndcg_at10'], exh),
             'Esti-only': (got['saq_b2', 'strict_cap1.5', p, 32, 'estimator_only']['ndcg_at10'], esti),
             'FP32 CE': (got['exact_fp32', 'strict_cap1.5', p, 32, 'ce17m']['ndcg_at10'], fp32),
             'SAQ1 CE': (got['saq_b1', 'strict_cap1.5', p, 32, 'ce17m']['ndcg_at10'], saq1),
             'SAQ2 CE': (got['saq_b2', 'strict_cap1.5', p, 32, 'ce17m']['ndcg_at10'], saq2),
             'FP32 CE MRR': (got['exact_fp32', 'strict_cap1.5', p, 32, 'ce17m']['mrr_at10'], mfp32),
             'SAQ1 CE MRR': (got['saq_b1', 'strict_cap1.5', p, 32, 'ce17m']['mrr_at10'], msaq1),
             'SAQ2 CE MRR': (got['saq_b2', 'strict_cap1.5', p, 32, 'ce17m']['mrr_at10'], msaq2)}
    table_out = {}
    for name, (value, want) in table.items():
        ok = f'{100 * value:.2f}' == f'{want:.2f}'
        table_out[name] = dict(measured=100 * value, measured_2dp=f'{100 * value:.2f}', published=f'{want:.2f}', ok=ok)
        if not ok:
            failures.append('table2_' + name)
    saq2_row = got['saq_b2', 'strict_cap1.5', p, 32, 'ce17m']
    extra = dict(candidate_recall_at32=100 * saq2_row['qrels_candidate_recall'],
                 ann_recall_at10=100 * saq2_row['ann_recall_at10'],
                 ann_top10_agreement=100 * saq2_row['ann_top10_agreement'],
                 fp32_bounded_minus_unbounded_ndcg_pp=100 * (got['exact_fp32', 'strict_cap1.5', p, 32, 'ce17m']['ndcg_at10']
                                                            - got['exact_fp32', 'raw', p, 32, 'ce17m']['ndcg_at10']),
                 saq2_bounded_minus_unbounded_ndcg_pp=100 * (saq2_row['ndcg_at10']
                                                            - got['saq_b2', 'raw', p, 32, 'ce17m']['ndcg_at10']))
    result = dict(dataset=ds, tag=tag, status='PASS' if not failures else 'FAIL', failures=failures, checks=checks,
                  table2=table_out, cell_checks=cell_checks, extra=extra, pair_counts=cells['pair_counts'])
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1))
    print(json.dumps(dict(dataset=ds, tag=tag, status=result['status'], failures=failures, table2=table_out,
                          extra=extra, cells=len(cell_checks), worst=worst, pair_counts=cells['pair_counts']), indent=1))


if __name__ == '__main__':
    main()
