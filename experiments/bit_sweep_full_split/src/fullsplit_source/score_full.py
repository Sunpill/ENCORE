"""Cross-encoder scoring for the full-split candidates.

Same model identity, same 2 KiB UTF-8-safe text prefixes, same score signature and the same
sqlite caches as the campaign's score.py, so the 400 queries already scored are reused rather
than recomputed. Two deviations, both recorded in model_metadata.json:
  - the query file is the full split, so the campaign's 400-query hash binding is recorded, not asserted;
  - only R=32 is scored, because the candidate lists are already truncated to 32.
"""
import argparse, gzip, hashlib, json, math, os, sqlite3, sys, time
from pathlib import Path

ROOT = Path('/encore/base')
QUALITY = ROOT / 'runs/campaign_0915/quality'
PLAN_SCORER = dict(model='cross-encoder/ettin-reranker-17m-v1',
                   revision='9e4aa35321a6dd1a43ca313f500c4b4f7cfb5cc6', max_length=7999)
R_VALUES = (32,)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def save(path, value):
    path = Path(path)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding='utf-8')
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('prepared', type=Path)
    ap.add_argument('candidates', type=Path)
    ap.add_argument('output', type=Path)
    ap.add_argument('--extra-cache', type=Path, action='append', default=[])
    ap.add_argument('--esti-only', type=Path, help='optional json of estimator-ranked candidate lists')
    args = ap.parse_args()
    import numpy as np
    import torch
    from sentence_transformers import CrossEncoder

    args.output.mkdir(parents=True, exist_ok=True)
    started = time.time()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    prepared = json.loads((args.prepared / 'prepared.done.json').read_text())
    dataset = prepared['dataset']
    source = QUALITY / dataset
    qids = json.loads((args.prepared / 'query_ids.json').read_text())
    qtext = json.loads((args.prepared / 'query_texts.json').read_text())
    qrels = json.loads((args.prepared / 'qrels.json').read_text())
    dense10 = json.loads((args.prepared / 'exact_top10.json').read_text())
    pools = json.loads((args.prepared / 'pool_metrics.json').read_text())
    candidate_object = json.loads(args.candidates.read_text())
    assert candidate_object['qids'] == qids
    configs = candidate_object['configs']
    assert len({c['name'] for c in configs}) == len(configs)
    for config in configs:
        for q in qids:
            assert len(config['routed'][q]) <= 32, 'candidate lists must be truncated to R=32'
    needed = {q: sorted({d for config in configs for d in config['routed'][q]}) for q in qids}
    wanted = {d for docs in needed.values() for d in docs}

    def checkpoint(phase, **extra):
        save(args.output / 'status.json', dict(phase=phase, pid=os.getpid(), updated=time.time(), **extra))
        print(json.dumps(dict(phase=phase, **extra)), flush=True)

    checkpoint('read_candidate_texts', unique_docs=len(wanted), pairs=sum(map(len, needed.values())))
    sys.path.insert(0, str(ROOT / 'encbench'))
    from bench import data
    texts = {did: text_prefix(text) for _, did, text in data.iter_docs(dataset) if did in wanted}
    assert wanted == texts.keys()
    save(args.output / 'text_hashes.json', {d: hashlib.sha256(t.encode()).hexdigest() for d, t in texts.items()})

    old_meta = json.loads((source / 'ettin-reranker-17m-v1/model_metadata.json').read_text())
    keys = ('model', 'revision', 'cached_revision', 'snapshot', 'model_files_sha256', 'dtype',
            'max_length', 'tokenizer_max_length', 'query_sha256', 'prefix_mode', 'special_tokens')
    identity = {k: old_meta[k] for k in keys}
    assert identity['model'] == PLAN_SCORER['model']
    assert identity['cached_revision'] == PLAN_SCORER['revision']
    for relative, expected in identity['model_files_sha256'].items():
        assert sha(Path(identity['snapshot']) / relative) == expected
    ce = CrossEncoder(identity['snapshot'], device='cuda:0')
    ce.model.eval()
    assert str(next(ce.model.parameters()).dtype) == identity['dtype'] == 'torch.float32'
    assert ce.max_length == identity['max_length'] == PLAN_SCORER['max_length']
    identity_hash = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    # The 400 shared queries must carry the identical text the cached scores were computed from.
    source_queries = json.loads((source / 'query_texts.json').read_text())
    shared = [q for q in source_queries if q in qtext]
    assert len(shared) == len(source_queries)
    assert all(qtext[q] == source_queries[q] for q in shared)

    cache_paths = [source / 'ettin-reranker-17m-v1/scores.sqlite'] + list(args.extra_cache)
    cache_paths = [p for p in dict.fromkeys(cache_paths) if Path(p).exists()]
    caches = [sqlite3.connect('file:%s?mode=ro' % path, uri=True) for path in cache_paths]
    own = sqlite3.connect(args.output / 'scores.sqlite')
    own.execute('CREATE TABLE IF NOT EXISTS score(signature TEXT PRIMARY KEY,value REAL NOT NULL)')
    own.execute('CREATE TABLE IF NOT EXISTS pair(qid TEXT,did TEXT,signature TEXT,PRIMARY KEY(qid,did))')
    metadata = dict(model_identity=identity,
                    source_model_metadata_sha256=sha(source / 'ettin-reranker-17m-v1/model_metadata.json'),
                    query_file_sha256=sha(args.prepared / 'query_texts.json'),
                    campaign_400_query_sha256=identity['query_sha256'],
                    query_binding='full split; the campaign 400-query hash is recorded, not asserted',
                    shared_query_texts_identical=True,
                    text_hashes_sha256=sha(args.output / 'text_hashes.json'),
                    candidates_sha256=sha(args.candidates),
                    source_caches=[{'path': str(p), 'sha256': sha(p)} for p in cache_paths],
                    batch_size=64, script_sha256=sha(__file__),
                    scope='full evaluation split; R=32 only; 2 KiB UTF-8-safe text prefixes')
    save(args.output / 'model_metadata.json', metadata)

    signatures, pending, pending_keys, pending_set = {}, [], [], set()
    new_count = reused_count = 0

    def flush():
        nonlocal new_count
        if not pending:
            return
        scores = ce.predict(pending, batch_size=64, show_progress_bar=False)
        assert np.isfinite(scores).all()
        own.executemany('INSERT OR REPLACE INTO score VALUES (?,?)',
                        [(s, float(v)) for s, v in zip(pending_keys, scores)])
        own.commit()
        new_count += len(pending)
        checkpoint('score_pairs', new_pairs=new_count, reused_pairs=reused_count)
        pending.clear()
        pending_keys.clear()
        pending_set.clear()

    for query in qids:
        for document in needed[query]:
            signature = hashlib.sha256((identity_hash + '\0' + qtext[query] + '\0' + texts[document]).encode()).hexdigest()
            signatures[query, document] = signature
            own.execute('INSERT OR REPLACE INTO pair VALUES (?,?,?)', (query, document, signature))
            if signature in pending_set:
                continue
            found = own.execute('SELECT value FROM score WHERE signature=?', (signature,)).fetchone()
            if found is None:
                for cache in caches:
                    found = cache.execute('SELECT value FROM score WHERE signature=?', (signature,)).fetchone()
                    if found is not None:
                        own.execute('INSERT OR REPLACE INTO score VALUES (?,?)', (signature, found[0]))
                        break
            if found is not None:
                reused_count += 1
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

    scores = {query: {} for query in qids}
    for qid, did, value in own.execute('SELECT pair.qid,pair.did,score.value FROM pair JOIN score USING(signature)'):
        scores[qid][did] = value
    assert all(set(scores[q]) == set(needed[q]) for q in qids)
    with gzip.open(args.output / 'scores.json.gz', 'wt', encoding='utf-8') as stream:
        json.dump(scores, stream)

    results = []
    for config in configs:
        for budget in R_VALUES:
            per_query = {}
            for qid in qids:
                docs = config['routed'][qid][:budget]
                assert len(docs) == len(set(docs))
                ranked = sorted(docs, key=lambda d: (-scores[qid][d], d))
                per_query[qid] = metrics(qrels[qid], ranked, docs, dense10[qid],
                                         pools[config['policy']][qid][str(config['p'])])
                assert per_query[qid]['ndcg_at10'] <= per_query[qid]['oracle_ndcg_at10'] + 1e-12
            means = {k: float(np.mean([per_query[q][k] for q in qids])) for k in next(iter(per_query.values()))}
            results.append(dict(config=config['name'], policy=config['policy'], selector=config['selector'],
                                p=config['p'], R=budget, text_policy='utf8_2KiB', scorer='ce17m',
                                means=means, per_query=per_query))

    # Estimator-only and exhaustive references need no cross-encoder.
    if args.esti_only:
        for config in json.loads(args.esti_only.read_text())['configs']:
            per_query = {}
            for qid in qids:
                docs = config['routed'][qid][:32]
                per_query[qid] = metrics(qrels[qid], docs, docs, dense10[qid],
                                         pools[config['policy']][qid][str(config['p'])])
            means = {k: float(np.mean([per_query[q][k] for q in qids])) for k in next(iter(per_query.values()))}
            results.append(dict(config=config['name'], policy=config['policy'], selector=config['selector'],
                                p=config['p'], R=32, text_policy='none', scorer='estimator_only',
                                means=means, per_query=per_query))

    exhaustive = {}
    for qid in qids:
        docs = dense10[qid]
        exhaustive[qid] = metrics(qrels[qid], docs, docs, dense10[qid], dict(qrels_recall=1.0, size=prepared['N']))
    results.append(dict(config='exhaustive_fp32_whole_corpus', policy='none', selector='exhaustive', p=0, R=10,
                        text_policy='none', scorer='bi_encoder',
                        means={k: float(np.mean([exhaustive[q][k] for q in qids])) for k in next(iter(exhaustive.values()))},
                        per_query=exhaustive))

    result = dict(dataset=dataset, N=prepared['N'], full_N=prepared['full_N'], NQ=len(qids), qids=qids,
                  p=prepared['p'], configurations=len(results), results=results, metadata=metadata,
                  raw_score_pairs=sum(map(len, scores.values())),
                  raw_scores_sha256=sha(args.output / 'scores.json.gz'),
                  new_pairs=new_count, reused_inputs=reused_count, started=started, finished=time.time())
    save(args.output / 'results.json', result)
    own.close()
    for cache in caches:
        cache.close()
    save(args.output / 'scores.done.json', dict(status='complete', result_sha256=sha(args.output / 'results.json'),
                                                raw_scores_sha256=result['raw_scores_sha256'], cells=len(results)))
    checkpoint('complete', cells=len(results))


if __name__ == '__main__':
    main()
