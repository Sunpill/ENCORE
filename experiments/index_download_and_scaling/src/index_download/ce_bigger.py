"""Rerank every system's own top 32 with a larger Ettin cross-encoder (150M), on the 400-query subsets.

Arms per corpus (three runs each unless noted): COURIER (COURIER_CANDS.json), exhaustive SAQ2 scan (INDEX_SCAN.json),
exhaustive FP32 (one, deterministic), Tiptoe adaptation (seeds_pacimg tiptoe_s1..3), PACMANN PCA-192 and 768
adaptations (the run directories behind Table IV). Baseline rankings are mapped through the campaign's
sweep_prepared doc_ids; each arm's own nDCG@10 must reproduce its ARMS.json value before it is reranked.
Scorer: FP32, the paper's max_length, the same 2 KiB prefixes as the 17M runs; ranking ties by document id.
usage: ce_bigger.py DATASET OUTDIR [MODEL]   MODEL = 150m (default) | 400m
"""
import fcntl
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

RUNS = Path('/encore/runs')
QUALITY = RUNS / 'campaign_0915/quality'
CAMPAIGN = RUNS / 'eval_0916/quality_campaign_1789487160'
SRC = RUNS / 'eval_0916/quality_source_1789487068'
CORPUS = Path('/encore/base/encbench/data')
HUB = Path('/encore/base/hf_cache/hub')
TAGS = ['pub_s1', 'leg_s2', 'leg_s3']
R = 32
GPU_UUID = 'GPU-4ed2b07d-8b87-040c-7d41-069f56a7e760'


def text_prefix(text):
    return text.encode('utf-8')[:2048].decode('utf-8', errors='ignore')


def metrics(rels, ranked, candidates):
    relevant = {d: g for d, g in rels.items() if g > 0}
    weight = [1 / math.log2(i + 2) for i in range(10)]
    ideal = sum(a * b for a, b in zip(sorted(relevant.values(), reverse=True), weight))
    grades = [relevant.get(d, 0) for d in ranked[:10]]
    return dict(ndcg_at10=sum(a * b for a, b in zip(grades, weight)) / ideal,
                mrr_at10=next((1 / (i + 1) for i, g in enumerate(grades) if g > 0), 0.),
                qrels_candidate_recall=len(set(candidates) & set(relevant)) / len(relevant))


def baseline_files(ds):
    seeds = RUNS / 'seeds_pacimg_1103' / ds
    files = [(f'tiptoe/s{s}', seeds / f'tiptoe_s{s}/rankings.txt', seeds / 'quality/ARMS.json', f'tiptoe_s{s}') for s in (1, 2, 3)]
    for dim in (192, 768):
        for s in (1, 2, 3):
            if ds == 'nq':
                base = RUNS / 'baseline_x3_0927'
                files.append((f'pac{dim}/s{s}', base / f'pacmann/runs/pac{dim}_s{s}_a1/rankings.txt', base / 'quality/ARMS.json', f'p{dim}_s{s}'))
            elif ds == 'msmarco':
                base = RUNS / 'msmarco_baselines_1103'
                files.append((f'pac{dim}/s{s}', base / f'pacmann_runs/pac{dim}_s{s}/rankings.txt', base / 'quality/ARMS.json', f'pac{dim}_s{s}'))
            else:
                base = RUNS / 'beir4_baselines_1103' / ds
                files.append((f'pac{dim}/s{s}', base / f'pacmann_runs/pac{dim}_s{s}/rankings.txt', base / 'quality/ARMS.json', f'pac{dim}_s{s}'))
    return files


def main():
    ds, outdir = sys.argv[1], Path(sys.argv[2])
    model_tag = sys.argv[3] if len(sys.argv) > 3 else '150m'
    started = time.time()
    source = QUALITY / ds
    qids = json.loads((source / 'query_ids.json').read_text())
    qtext = json.loads((source / 'query_texts.json').read_text())
    qrels = json.loads((source / 'qrels.json').read_text())

    arms = {}
    courier = json.loads((outdir / ds / 'COURIER_CANDS.json').read_text())
    scan = json.loads((outdir / ds / 'INDEX_SCAN.json').read_text())
    for tag in TAGS:
        arms[f'courier/{tag}'] = {q: courier['candidates'][tag][q][:R] for q in qids}
        arms[f'exhaustive/{tag}'] = {q: scan['runs'][tag]['candidates'][q][:R] for q in qids}
    arms['fp32_exhaustive/one'] = {q: scan['fp32_exhaustive_candidates'][q][:R] for q in qids}

    prep = CAMPAIGN / f'fresh_{ds}' / 'sweep_prepared'
    pq = json.loads((prep / 'query_ids.json').read_text())
    doc_ids = json.loads((prep / 'doc_ids.json').read_text())
    if isinstance(doc_ids, dict):
        doc_ids = [doc_ids[str(i)] for i in range(len(doc_ids))]
    assert sorted(pq) == sorted(qids)
    own, checks = {}, {}
    for name, path, arms_json, key in baseline_files(ds):
        lines = [l for l in path.read_text().splitlines() if l.strip()]
        assert len(lines) == len(pq), (name, len(lines))
        full = {pq[i]: [doc_ids[int(x)] for x in line.split()][:100] for i, line in enumerate(lines)}
        mine = 100 * np.mean([metrics(qrels[q], full[q], full[q][:R])['ndcg_at10'] for q in qids])
        published = json.loads(arms_json.read_text())[key]['own_means']['ndcg_at10']
        checks[name] = dict(own_ndcg_recomputed=float(mine), own_ndcg_published=published)
        assert abs(mine - published) < 1e-6, (name, mine, published)
        arms[name] = {q: full[q][:R] for q in qids}
        own[name] = {k: float(np.mean([metrics(qrels[q], full[q], full[q][:R])[k] for q in qids])) for k in ('ndcg_at10', 'mrr_at10', 'qrels_candidate_recall')}

    wanted = {d for a in arms.values() for v in a.values() for d in v}
    texts = {}
    with (CORPUS / ds / 'docs_ordered.jsonl').open() as f:
        for line in f:
            row = json.loads(line)
            if row['id'] in wanted:
                texts[row['id']] = text_prefix(row['t'])
    assert wanted == texts.keys(), len(wanted - texts.keys())
    pairs = sorted({(q, d) for a in arms.values() for q, v in a.items() for d in v})
    print(json.dumps(dict(phase='arms', dataset=ds, arms=len(arms), pairs=len(pairs), checks=checks)), flush=True)

    lock = (outdir.parent / 'gpu.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX)
    import torch
    from sentence_transformers import CrossEncoder
    assert 'GPU-' + str(torch.cuda.get_device_properties(0).uuid) == GPU_UUID
    torch.backends.cuda.matmul.allow_tf32 = False
    snap = next(iter((HUB / f'models--cross-encoder--ettin-reranker-{model_tag}-v1/snapshots').iterdir()))
    max_length = json.loads((SRC / 'PLAN.json').read_text())['scorer']['max_length']
    ce = CrossEncoder(str(snap), device='cuda:0', max_length=max_length)
    ce.model.eval()
    assert str(next(ce.model.parameters()).dtype) == 'torch.float32'
    nparam = sum(p.numel() for p in ce.model.parameters())
    t0 = time.time()
    scores = ce.predict([(qtext[q], texts[d]) for q, d in pairs], batch_size=64, show_progress_bar=False)
    assert np.isfinite(scores).all()
    value = {pair: float(s) for pair, s in zip(pairs, scores)}
    score_s = time.time() - t0

    result = dict(dataset=ds, model=str(snap), model_tag=model_tag, parameters=nparam, max_length=max_length, R=R,
                  pairs=len(pairs), score_s=score_s, checks=checks, own=own, arms={})
    for name, a in arms.items():
        per = {q: metrics(qrels[q], sorted(a[q], key=lambda d: (-value[q, d], d)), a[q]) for q in qids}
        result['arms'][name] = {k: float(np.mean([per[q][k] for q in qids])) for k in next(iter(per.values()))}
    systems = sorted({n.split('/')[0] for n in arms})
    result['systems'] = {s: {k: float(np.mean([v[k] for n, v in result['arms'].items() if n.split('/')[0] == s]))
                             for k in ('ndcg_at10', 'mrr_at10', 'qrels_candidate_recall')} for s in systems}
    result['own_systems'] = {s: {k: float(np.mean([v[k] for n, v in own.items() if n.split('/')[0] == s]))
                                 for k in ('ndcg_at10', 'mrr_at10', 'qrels_candidate_recall')}
                             for s in sorted({n.split('/')[0] for n in own})}
    result['elapsed_s'] = time.time() - started
    path = outdir / ds / f'CE_{model_tag}.json'
    tmp = Path(str(path) + '.tmp')
    tmp.write_text(json.dumps(result, indent=1))
    tmp.replace(path)
    print(json.dumps(dict(phase='complete', dataset=ds, systems={s: round(100 * v['ndcg_at10'], 2) for s, v in result['systems'].items()},
                          parameters=nparam, score_s=round(score_s))), flush=True)


if __name__ == '__main__':
    main()
