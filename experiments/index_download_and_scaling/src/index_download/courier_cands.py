"""Regenerate COURIER's own first-stage candidates (strict_cap1.5 SAQ2 at the selected p, top 32) per primary build,
with the encoder seed and frozen search binary of codec_search.py (its saq_candidates.json files were deleted), and
check them against the published cross-encoder nDCG@10 of results/cells through the cached scores.
usage: courier_cands.py DATASET OUTDIR
"""
import csv
import hashlib
import json
import math
import os
import shutil
import sqlite3
import sys
from pathlib import Path

import numpy as np

from index_scan import (CAMPAIGN, CORPUS, ENCODER, FLOOR, L, LIB, QUALITY, R, RUNS, SEEDS, SRC, TAGS, log, metrics,
                        run, save, sha, text_prefix)

SELECTED_P = {'nq': 128, 'hotpotqa': 128, 'msmarco': 64, 'fever': 128, 'climate-fever': 64, 'dbpedia': 128}
CPUS = os.environ.get('SCAN_CPUS', '36-39')


def candidates(ds, tag, work):
    build = SEEDS / 'work/builds' / ds / tag
    prepared = build / 'prepared'
    meta = json.loads((prepared / 'prepared.done.json').read_text())
    done = json.loads((build / 'codec_search.done.json').read_text())
    n, nq, p = meta['N'], meta['NQ'], SELECTED_P[ds]
    ids = json.loads((prepared / 'doc_ids.json').read_text())
    qids = json.loads((prepared / 'query_ids.json').read_text())
    env = dict(os.environ, LD_LIBRARY_PATH=LIB, COURIER_SAQ_SEED=str(done['saq_srand_seed']), OMP_NUM_THREADS='4')
    d = work / (tag + '_courier')
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True)
    assert shutil.disk_usage(d).free > FLOOR
    prefix = d / 'strict_cap1.5__saq_b2'
    run(['taskset', '-c', CPUS, ENCODER, 'encode', prepared, n, 768, L, 'strict_cap1.5', 2, prefix], env)
    assert sha(str(prefix) + '.packed.bin') == done['codecs']['strict_cap1.5__saq_b2']['packed_sha256']
    target = d / f'p{p}'
    run(['taskset', '-c', CPUS, SRC / 'search', prepared, n, nq, 'strict_cap1.5', prefix, prepared / 'probes.u32', p, target], env)
    routed = {q: [] for q in qids}
    with Path(str(target) + '.candidates.tsv').open() as f:
        for row in csv.DictReader(f, delimiter='\t'):
            routed[qids[int(row['query_row'])]].append(ids[int(row['document_row'])])
    shutil.rmtree(d)
    return {q: v[:R] for q, v in routed.items()}


def main():
    ds, outdir = sys.argv[1], Path(sys.argv[2])
    work = outdir.parent / 'work' / ds
    source = QUALITY / ds
    qids = json.loads((source / 'query_ids.json').read_text())
    qtext = json.loads((source / 'query_texts.json').read_text())
    qrels = json.loads((source / 'qrels.json').read_text())
    cands = {tag: candidates(ds, tag, work) for tag in TAGS}

    wanted = {d for c in cands.values() for v in c.values() for d in v}
    texts = {}
    with (CORPUS / ds / 'docs_ordered.jsonl').open() as f:
        for line in f:
            row = json.loads(line)
            if row['id'] in wanted:
                texts[row['id']] = text_prefix(row['t'])
    old = json.loads((source / 'ettin-reranker-17m-v1/model_metadata.json').read_text())
    keys = ('model', 'revision', 'cached_revision', 'snapshot', 'model_files_sha256', 'dtype', 'max_length',
            'tokenizer_max_length', 'query_sha256', 'prefix_mode', 'special_tokens')
    identity_hash = hashlib.sha256(json.dumps({k: old[k] for k in keys}, sort_keys=True).encode()).hexdigest()
    cache = sqlite3.connect(f"file:{SEEDS / 'results/cells' / ds / 'scores.sqlite'}?mode=ro&immutable=1", uri=True)

    check = {}
    for tag, c in cands.items():
        per = []
        for q in qids:
            score = {}
            for d in c[q]:
                sig = hashlib.sha256((identity_hash + '\0' + qtext[q] + '\0' + texts[d]).encode()).hexdigest()
                score[d] = cache.execute('SELECT value FROM score WHERE signature=?', (sig,)).fetchone()[0]
            per.append(metrics(qrels[q], sorted(c[q], key=lambda d: (-score[d], d)), c[q])['ndcg_at10'])
        published = json.loads((SEEDS / 'results/cells' / ds / f'{ds}__{tag}__core.json').read_text())
        pub = next(r for r in published['results'] if (r['policy'], r['selector'], r['p'], r['R'], r['scorer'])
                   == ('strict_cap1.5', 'saq_b2', SELECTED_P[ds], R, 'ce17m'))['means']['ndcg_at10']
        check[tag] = dict(regenerated=float(np.mean(per)), published=pub)
        assert abs(np.mean(per) - pub) < 1e-9, (tag, np.mean(per), pub)
    save(outdir / ds / 'COURIER_CANDS.json', dict(dataset=ds, p=SELECTED_P[ds], R=R, check=check, candidates=cands))
    log(phase='courier_candidates', dataset=ds, check=check)


if __name__ == '__main__':
    main()
