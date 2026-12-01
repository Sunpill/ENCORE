"""Full-split summary: means, paired bootstrap intervals, and the held-out complement.

The 400 queries used to choose p and R are a subset of each evaluation split, so the split mean is
not an independent check of that choice. The complement (split minus those 400) is reported beside it.
"""
import json, random
from pathlib import Path

BASE = Path('/encore/runs/misc_0923/fullsplit')
QUALITY400 = Path('/encore/runs/campaign_0915/quality')
ORDER = ['nq', 'hotpotqa', 'msmarco', 'fever', 'climate-fever', 'dbpedia']
DRAWS, SEED = 10000, 20260923


def boot(diffs, rng):
    n = len(diffs)
    out = []
    for _ in range(DRAWS):
        s = 0.0
        for _ in range(n):
            s += diffs[rng.randrange(n)]
        out.append(100 * s / n)
    out.sort()
    return out[int(0.025 * DRAWS)], out[int(0.975 * DRAWS) - 1]


summary = {}
for ds in ORDER:
    path = BASE / ds / 'scores/results.json'
    if not path.exists():
        continue
    d = json.loads(path.read_text())
    qids = d['qids']
    selection = set(json.loads((QUALITY400 / ds / 'query_ids.json').read_text()))
    held = [q for q in qids if q not in selection]
    arms = {}
    for r in d['results']:
        key = {'saq_b2': 'saq2_ce', 'exact_fp32': 'fp32_ce', 'saq_b2_estimator_only': 'esti_only',
               'exhaustive': 'exhaustive'}[r['selector']]
        arms[key] = r['per_query']
    row = dict(dataset=ds, NQ=len(qids), selection_queries=len(selection & set(qids)), held_out=len(held), p=d['p'])
    for name, per in arms.items():
        row[name] = 100 * sum(per[q]['ndcg_at10'] for q in qids) / len(qids)
        row[name + '_mrr'] = 100 * sum(per[q]['mrr_at10'] for q in qids) / len(qids)
        row[name + '_heldout'] = (100 * sum(per[q]['ndcg_at10'] for q in held) / len(held)) if held else None
    row['candidate_recall'] = 100 * sum(arms['saq2_ce'][q]['qrels_candidate_recall'] for q in qids) / len(qids)
    row['ann_agreement'] = 100 * sum(arms['saq2_ce'][q]['ann_top10_agreement'] for q in qids) / len(qids)
    row['retention_pct'] = 100 * row['saq2_ce'] / row['fp32_ce']
    rng = random.Random(SEED)
    row['quantization_interval'] = boot([arms['saq2_ce'][q]['ndcg_at10'] - arms['fp32_ce'][q]['ndcg_at10'] for q in qids], rng)
    row['reranker_interval'] = boot([arms['saq2_ce'][q]['ndcg_at10'] - arms['esti_only'][q]['ndcg_at10'] for q in qids], rng)
    row['exhaustive_interval'] = boot([arms['saq2_ce'][q]['ndcg_at10'] - arms['exhaustive'][q]['ndcg_at10'] for q in qids], rng)
    summary[ds] = row
    print('%-14s NQ=%5d p=%3d  SAQ2=%.2f FP32=%.2f Esti=%.2f Exh=%.2f  ret=%.2f%%  '
          'CE-Esti=%+.2f %s  SAQ2-FP32=%+.2f %s  held-out SAQ2=%s' % (
              ds, row['NQ'], row['p'], row['saq2_ce'], row['fp32_ce'], row['esti_only'], row['exhaustive'],
              row['retention_pct'], row['saq2_ce'] - row['esti_only'],
              '[%+.2f,%+.2f]' % row['reranker_interval'], row['saq2_ce'] - row['fp32_ce'],
              '[%+.2f,%+.2f]' % row['quantization_interval'], ('%.2f' % row['saq2_ce_heldout']) if row['saq2_ce_heldout'] is not None else 'n/a'))

out = BASE / 'FULLSPLIT_SUMMARY.json'
out.write_text(json.dumps(dict(seed=SEED, draws=DRAWS, datasets=summary,
                               scope='complete evaluation splits; the 400 operating-point queries are a '
                                     'subset, so the split mean is not independent of that choice'),
                          indent=2))
print('wrote', out)
print('minimum retention %.4f%% on %s' % min((v['retention_pct'], k) for k, v in summary.items()))
