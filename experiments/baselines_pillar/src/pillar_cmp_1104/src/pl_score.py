"""Score our PILLAR re-implementation on one corpus: each variant's own ranking (cosine of DenseOn over its pool) and its
top 32 reranked by Ettin 17M (the campaign's signature and caches) and by Ettin 150M; nDCG@10, MRR@10, Crecall@32 as
score_seed.py. Tree variants are averaged over the three clustered orders (pub_s1, leg_s2, leg_s3).
usage: pl_score.py DATASET WORKDIR OUTDIR [ENCODER] [PART]  (one visible GPU; ENCODER as pl_run.py, PART bin or tree)
"""
import hashlib
import json
import math
import sqlite3
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pl_common import CAMPAIGN, CORPUS, QUALITY, RUNS, SEEDS, TAGS, queries  # noqa: E402

SRC = RUNS / 'eval_0916/quality_source_1789487068'
HUB = Path('/encore/base/hf_cache/hub')
R = 32


def text_prefix(text):
    return text.encode('utf-8')[:2048].decode('utf-8', errors='ignore')


def metrics(rels, ranked, candidates):
    relevant = {d: g for d, g in rels.items() if g > 0}
    weight = [1 / math.log2(i + 2) for i in range(10)]
    ideal = sum(a * b for a, b in zip(sorted(relevant.values(), reverse=True), weight))
    grades = [relevant.get(d, 0) for d in ranked[:10]]
    return dict(ndcg_at10=sum(a * b for a, b in zip(grades, weight)) / ideal,
                mrr_at10=next((1 / (i + 1) for i, g in enumerate(grades) if g > 0), 0.),
                recall_at10=len(set(ranked[:10]) & set(relevant)) / len(relevant),
                qrels_candidate_recall=len(set(candidates) & set(relevant)) / len(relevant))


def main():
    ds, work, out = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
    encoder = sys.argv[4] if len(sys.argv) > 4 else 'denseon'
    part = sys.argv[5] if len(sys.argv) > 5 else 'all'
    suffix = ('' if encoder == 'denseon' else f'_{encoder}') + ('' if part == 'all' else f'_{part}')
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    qids, qtext, qrels = queries(ds)
    variants = json.loads((work / ds / f'CANDIDATES{suffix}.json').read_text())['variants']
    tops = {v: {q: d['ranked'][q][:R] for q in qids} for v, d in variants.items()}
    wanted = {doc for t in tops.values() for docs in t.values() for doc in docs}
    texts = {}
    with (CORPUS / ds / 'docs_ordered.jsonl').open() as f:
        for line in f:
            row = json.loads(line)
            if row['id'] in wanted:
                texts[row['id']] = text_prefix(row['t'])
    assert wanted == texts.keys()
    pairs = sorted({(q, d) for t in tops.values() for q, docs in t.items() for d in docs})

    old = json.loads((QUALITY / ds / 'ettin-reranker-17m-v1/model_metadata.json').read_text())
    keys = ('model', 'revision', 'cached_revision', 'snapshot', 'model_files_sha256', 'dtype', 'max_length',
            'tokenizer_max_length', 'query_sha256', 'prefix_mode', 'special_tokens')
    identity = {k: old[k] for k in keys}
    identity_hash = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    caches = [SEEDS / 'results/cells' / ds / 'scores.sqlite', QUALITY / ds / 'ettin-reranker-17m-v1/scores.sqlite',
              CAMPAIGN / f'fresh_{ds}' / 'A1/scores.sqlite', CAMPAIGN / f'fresh_{ds}' / 'A2/scores.sqlite',
              RUNS / 'efficient_followup_0917/quality' / ds / 'quality/scores.sqlite',
              RUNS / 'r32_sweep_0922/bitsweep' / ds / 'R32/scores.sqlite']
    caches = [sqlite3.connect(f'file:{p}?mode=ro&immutable=1', uri=True) for p in caches if p.exists()]
    value = {'17m': {}, '150m': {}}
    pending = []
    for q, d in pairs:
        sig = hashlib.sha256((identity_hash + '\0' + qtext[q] + '\0' + texts[d]).encode()).hexdigest()
        hit = next((r[0] for c in caches for r in [c.execute('SELECT value FROM score WHERE signature=?', (sig,)).fetchone()] if r), None)
        if hit is None:
            pending.append((q, d))
        else:
            value['17m'][q, d] = hit
    import torch
    from sentence_transformers import CrossEncoder
    torch.backends.cuda.matmul.allow_tf32 = False
    ce = CrossEncoder(identity['snapshot'], device='cuda:0')
    ce.model.eval()
    assert ce.max_length == identity['max_length']
    for lo in range(0, len(pending), 8192):
        batch = pending[lo:lo + 8192]
        value['17m'].update(zip(batch, map(float, ce.predict([(qtext[q], texts[d]) for q, d in batch], batch_size=64,
                                                             show_progress_bar=False))))
    del ce
    snap = next(iter((HUB / 'models--cross-encoder--ettin-reranker-150m-v1/snapshots').iterdir()))
    ce = CrossEncoder(str(snap), device='cuda:0', max_length=json.loads((SRC / 'PLAN.json').read_text())['scorer']['max_length'])
    ce.model.eval()
    value['150m'] = dict(zip(pairs, map(float, ce.predict([(qtext[q], texts[d]) for q, d in pairs], batch_size=64,
                                                          show_progress_bar=False))))
    assert all(np.isfinite(v) for m in value.values() for v in m.values())
    print(json.dumps(dict(phase='scored', dataset=ds, pairs=len(pairs), cached17=len(pairs) - len(pending))), flush=True)

    per_variant = {}
    for v, d in variants.items():
        own = [metrics(qrels[q], d['ranked'][q], d['ranked'][q][:R]) for q in qids]
        row = dict(own={k: float(np.mean([m[k] for m in own])) for k in own[0]},
                   mean_pool=float(np.mean([d['pool'][q] for q in qids])) if 'pool' in d else None)
        for model in ('17m', '150m'):
            ce_m = [metrics(qrels[q], sorted(tops[v][q], key=lambda x: (-value[model][q, x], x)), tops[v][q]) for q in qids]
            row[model] = {k: float(np.mean([m[k] for m in ce_m])) for k in ce_m[0]}
        per_variant[v] = row
    grouped = defaultdict(list)
    for v, row in per_variant.items():
        base = v
        for tag in TAGS + ['s1', 's2', 's3']:
            if v.endswith('_' + tag):
                base = v[:-len(tag) - 1]
                break
        grouped[base].append(row)
    summary = {}
    for base, rows in grouped.items():
        summary[base] = dict(runs=len(rows), mean_pool=float(np.mean([r['mean_pool'] for r in rows])) if rows[0]['mean_pool'] is not None else None,
                             **{part: {k: float(np.mean([r[part][k] for r in rows])) for k in rows[0][part]} for part in ('own', '17m', '150m')})
    (out / f'{ds}_PILLAR_QUALITY{suffix}.json').write_text(json.dumps(dict(dataset=ds, encoder=encoder, pairs=len(pairs), per_variant=per_variant,
                                                                   summary=summary, seconds=time.time() - t0), indent=1))
    for base, s in sorted(summary.items()):
        print(json.dumps(dict(dataset=ds, variant=base, runs=s['runs'], pool=s['mean_pool'],
                              own_ndcg=round(100 * s['own']['ndcg_at10'], 2), crec=round(100 * s['own']['qrels_candidate_recall'], 2),
                              ce17=round(100 * s['17m']['ndcg_at10'], 2), ce150=round(100 * s['150m']['ndcg_at10'], 2))), flush=True)


if __name__ == '__main__':
    main()
