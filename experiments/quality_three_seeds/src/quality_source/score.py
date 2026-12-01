import argparse
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import sqlite3
import sys
import time

from common import HERE, QUALITY, ROOT, R_VALUES, bind_identity, require_release, save, sha, source_identity, text_prefix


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
    parser = argparse.ArgumentParser()
    parser.add_argument('prepared', type=Path)
    parser.add_argument('candidates', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--extra-cache', type=Path, action='append', default=[])
    args = parser.parse_args()
    require_release()
    import numpy as np
    import torch
    from sentence_transformers import CrossEncoder

    args.output.mkdir(parents=True, exist_ok=True)
    bind_identity(args.output, dict(**source_identity(), prepared_sha256=sha(args.prepared / 'prepared.done.json'),
                                   candidates_sha256=sha(args.candidates)))
    if (args.output / 'scores.done.json').exists():
        completed = json.loads((args.output / 'scores.done.json').read_text())
        assert completed['result_sha256'] == sha(args.output / 'results.json')
        assert completed['raw_scores_sha256'] == sha(args.output / 'scores.json.gz')
        return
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
    needed = {q: sorted({d for config in configs for d in config['routed'][q]}) for q in qids}
    wanted = {d for docs in needed.values() for d in docs}

    def checkpoint(phase, **extra):
        record = dict(phase=phase, pid=os.getpid(), updated=time.time(), **extra)
        save(args.output / 'status.json', record)
        print(json.dumps(record), flush=True)

    checkpoint('read_actual_candidate_texts', unique_docs=len(wanted), pairs=sum(map(len, needed.values())))
    sys.path.insert(0, str(ROOT / 'encbench'))
    from bench import data
    texts = {did: text_prefix(text) for _, did, text in data.iter_docs(dataset) if did in wanted}
    assert wanted == texts.keys()
    text_hashes = {d: hashlib.sha256(t.encode()).hexdigest() for d, t in texts.items()}
    save(args.output / 'text_hashes.json', text_hashes)
    old_meta = json.loads((source / 'ettin-reranker-17m-v1/model_metadata.json').read_text())
    identity_keys = ('model', 'revision', 'cached_revision', 'snapshot', 'model_files_sha256', 'dtype',
                     'max_length', 'tokenizer_max_length', 'query_sha256', 'prefix_mode', 'special_tokens')
    identity = {key: old_meta[key] for key in identity_keys}
    expected_model = json.loads((HERE / 'PLAN.json').read_text())['scorer']
    assert identity['model'] == expected_model['model']
    assert identity['cached_revision'] == expected_model['revision']
    assert identity['query_sha256'] == sha(source / 'query_texts.json')
    source_queries = json.loads((source / 'query_texts.json').read_text())
    assert all(qtext[q] == source_queries[q] for q in qids)
    for relative, expected in identity['model_files_sha256'].items():
        assert sha(Path(identity['snapshot']) / relative) == expected
    ce = CrossEncoder(identity['snapshot'], device='cuda:0')
    ce.model.eval()
    assert str(next(ce.model.parameters()).dtype) == identity['dtype'] == 'torch.float32'
    assert ce.max_length == identity['max_length'] == expected_model['max_length']
    identity_hash = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    cache_paths = [source / 'ettin-reranker-17m-v1/scores.sqlite']
    cache_paths.extend(args.extra_cache)
    cache_paths = list(dict.fromkeys(cache_paths))
    caches = [sqlite3.connect(f'file:{path}?mode=ro', uri=True) for path in cache_paths]
    cache_info = [{'path': str(path), 'sha256': sha(path)} for path in cache_paths]
    own = sqlite3.connect(args.output / 'scores.sqlite')
    own.execute('CREATE TABLE IF NOT EXISTS score(signature TEXT PRIMARY KEY,value REAL NOT NULL)')
    own.execute('CREATE TABLE IF NOT EXISTS pair(qid TEXT,did TEXT,signature TEXT,PRIMARY KEY(qid,did))')
    metadata = dict(model_identity=identity, source_model_metadata_sha256=sha(source / 'ettin-reranker-17m-v1/model_metadata.json'),
                    query_file_sha256=sha(args.prepared / 'query_texts.json'), text_hashes_sha256=sha(args.output / 'text_hashes.json'),
                    candidates_sha256=sha(args.candidates), source_caches=cache_info,
                    batch_size=64, script_sha256=sha(__file__), pinned_snapshot_loaded=True,
                    scope='New protocol-aligned candidates; exact2KiB inputs, native7999 tokens, no client timing claim')
    save(args.output / 'model_metadata.json', metadata)
    signatures, pending, pending_keys, pending_set = {}, [], [], set()
    new_count = reused_count = 0

    def flush():
        nonlocal new_count
        if not pending:
            return
        scores = ce.predict(pending, batch_size=64, show_progress_bar=False)
        assert np.isfinite(scores).all()
        own.executemany('INSERT OR REPLACE INTO score VALUES (?,?)', [(s, float(v)) for s, v in zip(pending_keys, scores)])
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
                per_query[qid] = metrics(qrels[qid], ranked, docs, dense10[qid], pools[config['policy']][qid][str(config['p'])])
                assert per_query[qid]['ndcg_at10'] <= per_query[qid]['oracle_ndcg_at10'] + 1e-12
            means = {key: float(np.mean([per_query[q][key] for q in qids])) for key in next(iter(per_query.values()))}
            results.append(dict(config=config['name'], policy=config['policy'], selector=config['selector'],
                                p=config['p'], R=budget, text_policy='utf8_2KiB', means=means, per_query=per_query))
    result = dict(dataset=dataset, gate=prepared['gate'], N=prepared['N'], full_N=prepared['full_N'], qids=qids,
                  configurations=len(configs), results=results, metadata=metadata,
                  raw_score_pairs=sum(map(len, scores.values())), raw_scores_sha256=sha(args.output / 'scores.json.gz'),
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
