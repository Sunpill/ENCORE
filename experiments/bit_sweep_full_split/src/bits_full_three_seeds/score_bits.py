"""Cross-encoder scoring for the bit-width sweep cells (0.5, 1.5, 3, 4 bits) of one corpus.

Copy of quality_seeds_0930/src/score_seed.py with: cells = the four extra bit widths at the selected p
and R=32; their candidate lists come from bits_full_1029/work/bits/<ds>/<tag>/saq_candidates_bits.json;
the seed job's own score cache is added read-only; the GPU is whatever CUDA_VISIBLE_DEVICES names (UUID recorded).


Scorer, texts, score signature, cache lookup order, ranking rule and metric definitions are those of
quality_source_1789487068/score.py (sha256 56cae798...); estimator-only and exhaustive are those of
20260923 fullsplit/source/score_full.py. Differences: several builds share one corpus scan and one
own score cache; only the cells of the requested scope are scored; published caches are opened
read-only and immutable; --fresh ignores every cache (environment gate).

Metric definitions (per query, campaign names):
  ndcg_at10, mrr_at10      on the final order (cross-encoder score desc, doc id asc; estimator order for Esti-only)
  qrels_candidate_recall   |first R candidates AND relevant| / |relevant|                 (CR@R)
  ann_recall_at10          |first R candidates AND exhaustive FP32 top-10| / 10
  ann_top10_agreement      |first 10 candidates AND exhaustive FP32 top-10| / 10   (the manuscript's "ANN recall@10")

usage: score_seed.py DATASET SCOPE OUTDIR [--fresh] TAG [TAG ...]      SCOPE = core | extended
"""
import argparse
import gzip
import hashlib
import json
import math
import os
import shutil
import sqlite3
import time
from pathlib import Path

R = Path('/encore/runs/quality_seeds_0930')
JOB = Path('/encore/runs/bits_full_1029')
BITS = ['0.5', '1.5', '3', '4']
ROOT = Path('/encore/base')
RUNS = ROOT / 'runs'
QUALITY = RUNS / 'campaign_0915/quality'
CAMPAIGN = RUNS / 'eval_0916/quality_campaign_1789487160'
CORPUS = ROOT / 'encbench/data'
SELECTED_P = {'nq': 128, 'hotpotqa': 128, 'msmarco': 64, 'fever': 128, 'climate-fever': 64, 'dbpedia': 128}
GRID = [1, 4, 16, 32, 64, 100, 128, 256, 512]
SCORER = dict(model='cross-encoder/ettin-reranker-17m-v1', revision='9e4aa35321a6dd1a43ca313f500c4b4f7cfb5cc6',
              max_length=7999, parameters=16797440)
FLOOR = 12 << 30
OWN_UUID = 'GPU-4ed2b07d-8b87-040c-7d41-069f56a7e760'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def save(path, value):
    path = Path(path)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(value, indent=1, ensure_ascii=False), encoding='utf-8')
    tmp.replace(path)


def text_prefix(text):
    return text.encode('utf-8')[:2048].decode('utf-8', errors='ignore')


def metrics(rels, ranked, candidates, dense10, pool):
    relevant = {d: grade for d, grade in rels.items() if grade > 0}
    weight = [1 / math.log2(i + 2) for i in range(10)]
    ideal = sum(a * b for a, b in zip(sorted(relevant.values(), reverse=True), weight))
    grades = [relevant.get(d, 0) for d in ranked[:10]]
    oracle = sorted((relevant.get(d, 0) for d in candidates), reverse=True)
    return dict(ndcg_at10=sum(a * b for a, b in zip(grades, weight)) / ideal,
                mrr_at10=next((1 / (i + 1) for i, value in enumerate(grades) if value > 0), 0.),
                recall_at10=sum(v > 0 for v in grades) / len(relevant),
                oracle_ndcg_at10=sum(a * b for a, b in zip(oracle, weight)) / ideal,
                ann_recall_at10=len(set(candidates).intersection(dense10)) / len(dense10),
                ann_top10_agreement=len(set(candidates[:10]).intersection(dense10)) / len(dense10),
                qrels_candidate_recall=len(set(candidates).intersection(relevant)) / len(relevant),
                probed_pool_qrels_recall=pool['qrels_recall'],
                actual_candidates=len(candidates), probed_pool_size=pool['size'])


def cells_for(ds, scope):
    p = SELECTED_P[ds]
    if scope == 'bits':
        return [('strict_cap1.5', 'saq_b' + b, p, 32) for b in BITS]
    cells = [('strict_cap1.5', 'exact_fp32', p, 32), ('strict_cap1.5', 'saq_b1', p, 32),
             ('strict_cap1.5', 'saq_b2', p, 32), ('raw', 'saq_b2', p, 32), ('raw', 'exact_fp32', p, 32)]
    if scope == 'extended':
        for selector in ('saq_b1', 'saq_b2'):
            for budget in (64, 128, 256):
                cells.append(('strict_cap1.5', selector, p, budget))
        for selector in ('exact_fp32', 'saq_b1', 'saq_b2'):
            for probe in GRID:
                if probe != p:
                    cells.append(('strict_cap1.5', selector, probe, 32))
        other = 64 if p == 128 else 128
        for budget in (64, 128, 256):
            cells.append(('strict_cap1.5', 'saq_b2', other, budget))
    return cells


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('dataset')
    ap.add_argument('scope', choices=['core', 'extended', 'bits'])
    ap.add_argument('output', type=Path)
    ap.add_argument('--fresh', action='store_true')
    ap.add_argument('tags', nargs='+')
    a = ap.parse_args()
    import numpy as np
    import torch
    from sentence_transformers import CrossEncoder
    import sentence_transformers

    ds = a.dataset
    out = a.output / ds
    out.mkdir(parents=True, exist_ok=True)
    started = time.time()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    gpu = 'GPU-' + str(torch.cuda.get_device_properties(0).uuid)
    source = QUALITY / ds
    qids = json.loads((source / 'query_ids.json').read_text())
    qtext = json.loads((source / 'query_texts.json').read_text())
    qrels = json.loads((source / 'qrels.json').read_text())
    cells = cells_for(ds, a.scope)

    def checkpoint(phase, **extra):
        print(json.dumps(dict(phase=phase, dataset=ds, elapsed=round(time.time() - started, 1), **extra)), flush=True)

    builds = {}
    for tag in a.tags:
        build = R / 'work/builds' / ds / tag
        prepared = build / 'prepared'
        meta = json.loads((prepared / 'prepared.done.json').read_text())
        assert json.loads((prepared / 'query_ids.json').read_text()) == qids
        assert json.loads((prepared / 'qrels.json').read_text()) == qrels
        configs = {}
        for path in (JOB / 'work/bits' / ds / tag / 'saq_candidates_bits.json',):
            obj = json.loads(path.read_text())
            assert obj['qids'] == qids
            for c in obj['configs']:
                configs[c['policy'], c['selector'], c['p']] = c
        builds[tag] = dict(meta=meta, configs=configs, dense10=json.loads((prepared / 'exact_top10.json').read_text()),
                           pools=json.loads((prepared / 'pool_metrics.json').read_text()),
                           done=json.loads((JOB / 'work/bits' / ds / tag / 'bits_search.done.json').read_text()))
        for cell in cells:
            assert cell[:3] in configs, (tag, cell)
    needed = {q: sorted({d for b in builds.values() for (pol, sel, p, budget) in cells
                         for d in b['configs'][pol, sel, p]['routed'][q][:budget]}) for q in qids}
    wanted = {d for docs in needed.values() for d in docs}
    checkpoint('read_candidate_texts', unique_docs=len(wanted), pairs=sum(map(len, needed.values())), tags=a.tags)
    texts = {}
    with (CORPUS / ds / 'docs_ordered.jsonl').open() as f:
        for line in f:
            d = json.loads(line)
            if d['id'] in wanted:
                texts[d['id']] = text_prefix(d['t'])
    assert wanted == texts.keys()

    old_meta = json.loads((source / 'ettin-reranker-17m-v1/model_metadata.json').read_text())
    keys = ('model', 'revision', 'cached_revision', 'snapshot', 'model_files_sha256', 'dtype',
            'max_length', 'tokenizer_max_length', 'query_sha256', 'prefix_mode', 'special_tokens')
    identity = {k: old_meta[k] for k in keys}
    assert identity['model'] == SCORER['model'] and identity['cached_revision'] == SCORER['revision']
    assert identity['query_sha256'] == sha(source / 'query_texts.json')
    for relative, expected in identity['model_files_sha256'].items():
        assert sha(Path(identity['snapshot']) / relative) == expected, relative
    ce = CrossEncoder(identity['snapshot'], device='cuda:0')
    ce.model.eval()
    parameters = sum(t.numel() for t in ce.model.parameters())
    assert parameters == SCORER['parameters'], parameters
    assert str(next(ce.model.parameters()).dtype) == identity['dtype'] == 'torch.float32'
    assert ce.max_length == identity['max_length'] == SCORER['max_length']
    identity_hash = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()

    cache_paths = []
    if not a.fresh:
        cache_paths = [source / 'ettin-reranker-17m-v1/scores.sqlite',
                       CAMPAIGN / f'fresh_{ds}' / 'A1/scores.sqlite', CAMPAIGN / f'fresh_{ds}' / 'A2/scores.sqlite',
                       RUNS / 'efficient_followup_0917/quality' / ds / 'quality/scores.sqlite',
                       QUALITY / 'protocol_aligned/datasets' / ds / 'core/scores/scores.sqlite',
                       QUALITY / 'protocol_aligned/datasets' / ds / 'followup/scores/scores.sqlite',
                       QUALITY / 'probe_extension_run_20260915_180302' / ds / 'scores/scores.sqlite',
                       RUNS / 'r32_sweep_0922/bitsweep' / ds / 'R32/scores.sqlite']
        cache_paths.append(R / 'results/cells' / ds / 'scores.sqlite')
        cache_paths = [p for p in cache_paths if p.exists()]
    caches = [sqlite3.connect(f'file:{p}?mode=ro&immutable=1', uri=True) for p in cache_paths]
    assert shutil.disk_usage(out).free > FLOOR, 'free space below the 80 GiB floor'
    if a.fresh and (out / 'scores_fresh.sqlite').exists():
        (out / 'scores_fresh.sqlite').unlink()
    own = sqlite3.connect(out / ('scores_fresh.sqlite' if a.fresh else 'scores.sqlite'))
    own.execute('CREATE TABLE IF NOT EXISTS score(signature TEXT PRIMARY KEY,value REAL NOT NULL,origin TEXT)')
    pending, pending_keys, pending_set = [], [], set()
    counts = dict(new=0, own=0, published=0)
    value_of = {}

    def flush():
        if not pending:
            return
        scores = ce.predict(pending, batch_size=64, show_progress_bar=False)
        assert np.isfinite(scores).all()
        own.executemany('INSERT OR REPLACE INTO score VALUES (?,?,?)',
                        [(s, float(v), 'new') for s, v in zip(pending_keys, scores)])
        own.commit()
        for s, v in zip(pending_keys, scores):
            value_of[s] = float(v)
        counts['new'] += len(pending)
        checkpoint('score_pairs', **counts)
        pending.clear()
        pending_keys.clear()
        pending_set.clear()

    signature_of = {}
    for query in qids:
        for document in needed[query]:
            signature = hashlib.sha256((identity_hash + '\0' + qtext[query] + '\0' + texts[document]).encode()).hexdigest()
            signature_of[query, document] = signature
            if signature in pending_set or signature in value_of:
                continue
            found = own.execute('SELECT value FROM score WHERE signature=?', (signature,)).fetchone()
            if found is not None:
                counts['own'] += 1
            else:
                for cache, path in zip(caches, cache_paths):
                    found = cache.execute('SELECT value FROM score WHERE signature=?', (signature,)).fetchone()
                    if found is not None:
                        own.execute('INSERT OR REPLACE INTO score VALUES (?,?,?)', (signature, found[0], str(path)))
                        counts['published'] += 1
                        break
            if found is not None:
                value_of[signature] = found[0]
            else:
                pending.append((qtext[query], texts[document]))
                pending_keys.append(signature)
                pending_set.add(signature)
            if len(pending) >= 4096:
                flush()
        own.commit()
    flush()
    del ce
    torch.cuda.empty_cache()
    scores = {q: {d: value_of[signature_of[q, d]] for d in needed[q]} for q in qids}

    for tag, b in builds.items():
        results = []
        for pol, sel, p, budget in cells:
            config = b['configs'][pol, sel, p]
            per_query, esti = {}, {}
            for qid in qids:
                docs = config['routed'][qid][:budget]
                assert len(docs) == len(set(docs))
                ranked = sorted(docs, key=lambda d: (-scores[qid][d], d))
                pool = b['pools'][pol][qid][str(p)]
                per_query[qid] = metrics(qrels[qid], ranked, docs, b['dense10'][qid], pool)
                assert per_query[qid]['ndcg_at10'] <= per_query[qid]['oracle_ndcg_at10'] + 1e-12
                esti[qid] = metrics(qrels[qid], docs, docs, b['dense10'][qid], pool)
            for scorer, pq in (('ce17m', per_query), ('estimator_only', esti)):
                if scorer == 'estimator_only' and sel == 'exact_fp32':
                    scorer = 'fp32_order_only'
                means = {k: float(np.mean([pq[q][k] for q in qids])) for k in next(iter(pq.values()))}
                results.append(dict(config=config['name'], policy=pol, selector=sel, p=p, R=budget, scorer=scorer,
                                    candidate_file_sha256=config.get('candidate_file_sha256'), means=means, per_query=pq))
        exhaustive = {q: metrics(qrels[q], b['dense10'][q], b['dense10'][q], b['dense10'][q],
                                 dict(qrels_recall=1.0, size=b['meta']['N'])) for q in qids}
        results.append(dict(config='exhaustive_fp32_whole_corpus', policy='none', selector='exhaustive', p=0, R=10,
                            scorer='bi_encoder',
                            means={k: float(np.mean([exhaustive[q][k] for q in qids])) for k in next(iter(exhaustive.values()))},
                            per_query=exhaustive))
        name = f'{ds}__{tag}__{a.scope}' + ('__fresh' if a.fresh else '')
        save(out / (name + '.json'), dict(
            dataset=ds, tag=tag, scope=a.scope, fresh=a.fresh, selected_p=SELECTED_P[ds], qids=qids,
            system_seed=b['done']['system_seed'], saq_srand_seed=b['done']['saq_srand_seed'],
            perm_seed=b['meta']['perm_seed'], centroids_sha256=b['meta']['centroids_sha256'],
            assignment=b['meta']['assignment'], results=results,
            scorer=dict(identity=identity, parameters=parameters, batch_size=64,
                        sentence_transformers=sentence_transformers.__version__, torch=torch.__version__, gpu_uuid=gpu),
            caches=[str(p) for p in cache_paths], pair_counts=counts, script_sha256=sha(__file__),
            started=started, finished=time.time()))
        with gzip.open(out / (name + '.scores.json.gz'), 'wt', encoding='utf-8') as stream:
            json.dump({q: {d: scores[q][d] for c in cells for d in b['configs'][c[0], c[1], c[2]]['routed'][q][:c[3]]}
                       for q in qids}, stream)
        checkpoint('build_scored', tag=tag, cells=len(results))
    own.close()
    for cache in caches:
        cache.close()
    checkpoint('complete', pid=os.getpid(), **counts)


if __name__ == '__main__':
    main()
