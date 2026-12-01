"""Ettin 17M reranking of the top 32 of every (L, seed, p) from lbuild.py, with the campaign's score signature and
caches (index_scan.py's code) and score_seed.py's metrics. Writes OUTDIR/LSWEEP_QUALITY.json.
usage: lscore.py WORKROOT OUTDIR
"""
import fcntl
import hashlib
import json
import math
import sqlite3
import sys
import time
from pathlib import Path

import numpy as np

RUNS = Path('/encore/runs')
QUALITY = RUNS / 'campaign_0915/quality'
CAMPAIGN = RUNS / 'eval_0916/quality_campaign_1789487160'
SEEDS = RUNS / 'quality_seeds_0930'
CORPUS = Path('/encore/base/encbench/data')
GPU_UUID = 'GPU-4ed2b07d-8b87-040c-7d41-069f56a7e760'
GPU_LOCK = RUNS / 'index_download_1104/gpu.lock'
DS, R = 'msmarco', 32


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


def main():
    root, outdir = Path(sys.argv[1]), Path(sys.argv[2])
    outdir.mkdir(parents=True, exist_ok=True)
    source = QUALITY / DS
    qids = json.loads((source / 'query_ids.json').read_text())
    qtext = json.loads((source / 'query_texts.json').read_text())
    qrels = json.loads((source / 'qrels.json').read_text())
    cands, pools = {}, {}
    for path in sorted(root.glob('L*/s*/BUILD.json')):
        b = json.loads(path.read_text())
        routed = json.loads((path.parent / 'candidates.json').read_text())['routed']
        for p, lists in routed.items():
            key = (b['L'], b['system_seed'], int(p))
            cands[key] = {q: lists[q][:R] for q in qids}
            pools[key] = float(np.mean([b['pool'][p][q]['qrels_recall'] for q in qids]))

    wanted = {d for v in cands.values() for docs in v.values() for d in docs}
    texts = {}
    with (CORPUS / DS / 'docs_ordered.jsonl').open() as f:
        for line in f:
            row = json.loads(line)
            if row['id'] in wanted:
                texts[row['id']] = text_prefix(row['t'])
    assert wanted == texts.keys()

    old = json.loads((source / 'ettin-reranker-17m-v1/model_metadata.json').read_text())
    keys = ('model', 'revision', 'cached_revision', 'snapshot', 'model_files_sha256', 'dtype', 'max_length',
            'tokenizer_max_length', 'query_sha256', 'prefix_mode', 'special_tokens')
    identity = {k: old[k] for k in keys}
    identity_hash = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    caches = [SEEDS / 'results/cells' / DS / 'scores.sqlite', source / 'ettin-reranker-17m-v1/scores.sqlite',
              CAMPAIGN / f'fresh_{DS}' / 'A1/scores.sqlite', CAMPAIGN / f'fresh_{DS}' / 'A2/scores.sqlite',
              RUNS / 'efficient_followup_0917/quality' / DS / 'quality/scores.sqlite',
              RUNS / 'r32_sweep_0922/bitsweep' / DS / 'R32/scores.sqlite']
    caches = [sqlite3.connect(f'file:{p}?mode=ro&immutable=1', uri=True) for p in caches if p.exists()]
    pairs = sorted({(q, d) for v in cands.values() for q, docs in v.items() for d in docs})
    value, pending = {}, []
    for q, d in pairs:
        sig = hashlib.sha256((identity_hash + '\0' + qtext[q] + '\0' + texts[d]).encode()).hexdigest()
        hit = next((r[0] for c in caches for r in [c.execute('SELECT value FROM score WHERE signature=?', (sig,)).fetchone()] if r), None)
        if hit is None:
            pending.append((q, d))
        else:
            value[q, d] = hit
    cached = len(value)
    if pending:
        lock = GPU_LOCK.open('w')
        fcntl.flock(lock, fcntl.LOCK_EX)
        import torch
        from sentence_transformers import CrossEncoder
        assert 'GPU-' + str(torch.cuda.get_device_properties(0).uuid) == GPU_UUID
        torch.backends.cuda.matmul.allow_tf32 = False
        ce = CrossEncoder(identity['snapshot'], device='cuda:0')
        ce.model.eval()
        assert ce.max_length == identity['max_length']
        for lo in range(0, len(pending), 4096):
            batch = pending[lo:lo + 4096]
            scores = ce.predict([(qtext[q], texts[d]) for q, d in batch], batch_size=64, show_progress_bar=False)
            assert np.isfinite(scores).all()
            value.update({pair: float(s) for pair, s in zip(batch, scores)})
    print(json.dumps(dict(phase='scored', pairs=len(pairs), cached=cached, new=len(pending))), flush=True)

    runs = {}
    for (L, s, p), cand in sorted(cands.items()):
        per = [metrics(qrels[q], sorted(cand[q], key=lambda d: (-value[q, d], d)), cand[q]) for q in qids]
        runs[f'L{L}_s{s}_p{p}'] = dict(L=L, s=s, p=p, pool_qrels_recall=pools[L, s, p],
                                       **{k: float(np.mean([m[k] for m in per])) for k in per[0]})
    tmp = outdir / 'LSWEEP_QUALITY.json.tmp'
    tmp.write_text(json.dumps(dict(dataset=DS, R=R, scorer='ettin-reranker-17m-v1', identity_hash=identity_hash,
                                   pairs=len(pairs), cached=cached, new=len(pending), runs=runs, finished=time.time()), indent=1))
    tmp.replace(outdir / 'LSWEEP_QUALITY.json')


if __name__ == '__main__':
    main()
