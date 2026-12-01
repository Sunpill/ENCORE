"""Cross-encoder ladder at the paper's setting.

For one corpus: take the SAQ2 candidates at the selected p from the R=32 sweep
(run r32_sweep_0922), keep the first R=32 per query, and rerank them
with ettin-reranker-17m / 150m / 400m (FP32, the paper's max_length, the same 2 KiB
UTF-8-safe text prefixes). Report nDCG@10 and MRR@10 with score.py's definitions
(the 17m row must reproduce Table II), then time each model's R=32 forward pass on
four CPU cores for a few queries.
"""
import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

SRC = Path('/encore/runs/eval_0916/quality_source_1789487068')
sys.path.insert(0, str(SRC))
from common import ROOT, text_prefix, sha  # noqa: E402

CAMPAIGN = Path('/encore/runs/eval_0916/quality_campaign_1789487160')
R32 = Path('/encore/runs/r32_sweep_0922/bitsweep')
ARM = {'nq': 'fresh_nq', 'hotpotqa': 'fresh_hotpotqa', 'msmarco': 'fresh_msmarco', 'fever': 'fresh_fever',
       'climate-fever': 'fresh_climate-fever', 'dbpedia': 'fresh_dbpedia'}
SELECTED_P = {'nq': 128, 'hotpotqa': 128, 'msmarco': 64, 'fever': 128, 'climate-fever': 64, 'dbpedia': 128}
MODELS = {'17m': 'cross-encoder/ettin-reranker-17m-v1',
          '150m': 'cross-encoder/ettin-reranker-150m-v1',
          '400m': 'cross-encoder/ettin-reranker-400m-v1'}
R = 32
TIMING_QUERIES = 5


def metrics(rels, ranked):
    relevant = {d: g for d, g in rels.items() if g > 0}
    weight = [1 / math.log2(i + 2) for i in range(10)]
    ideal = sum(a * b for a, b in zip(sorted(relevant.values(), reverse=True), weight))
    grades = [relevant.get(d, 0) for d in ranked[:10]]
    return dict(ndcg_at10=sum(a * b for a, b in zip(grades, weight)) / ideal,
                mrr_at10=next((1 / (i + 1) for i, v in enumerate(grades) if v > 0), 0.))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('dataset')
    ap.add_argument('output', type=Path)
    ap.add_argument('--models', default='17m,150m,400m')
    ap.add_argument('--cpu-threads', type=int, default=4)
    a = ap.parse_args()
    out = a.output
    out.mkdir(parents=True, exist_ok=False)
    import numpy as np
    import torch
    from sentence_transformers import CrossEncoder
    torch.backends.cuda.matmul.allow_tf32 = False
    plan = json.loads((SRC / 'PLAN.json').read_text())['scorer']
    max_length = plan['max_length']

    prepared = CAMPAIGN / ARM[a.dataset] / 'sweep_prepared'
    qids = json.loads((prepared / 'query_ids.json').read_text())
    qtext = json.loads((prepared / 'query_texts.json').read_text())
    qrels = json.loads((prepared / 'qrels.json').read_text())
    p = SELECTED_P[a.dataset]
    cand_file = R32 / a.dataset / 'R32_candidates.json'
    cands = json.loads(cand_file.read_text())
    assert cands['qids'] == qids
    config = [c for c in cands['configs'] if c['name'] == f'strict_cap1.5__saq_b2__p{p}']
    assert len(config) == 1, [c['name'] for c in cands['configs']]
    config = config[0]
    routed = {q: config['routed'][q][:R] for q in qids}
    assert all(len(v) == R for v in routed.values()), 'fewer than R candidates for some query'
    wanted = {d for docs in routed.values() for d in docs}

    sys.path.insert(0, str(ROOT / 'encbench'))
    from bench import data
    texts = {did: text_prefix(text) for _, did, text in data.iter_docs(a.dataset) if did in wanted}
    assert wanted == texts.keys()
    text_hashes = {d: hashlib.sha256(t.encode()).hexdigest() for d, t in texts.items()}
    pairs = [(qtext[q], texts[d]) for q in qids for d in routed[q]]
    print(json.dumps(dict(dataset=a.dataset, p=p, R=R, queries=len(qids), pairs=len(pairs), max_length=max_length)), flush=True)

    result = dict(dataset=a.dataset, p=p, R=R, selector='saq_b2', candidates_file=str(cand_file),
                  candidates_sha256=sha(cand_file), candidate_file_sha256=config.get('candidate_file_sha256'),
                  text_policy='utf8_2KiB', text_hashes_sha256=hashlib.sha256(json.dumps(text_hashes, sort_keys=True).encode()).hexdigest(),
                  max_length=max_length, dtype='torch.float32', queries=len(qids), pairs=len(pairs), models={})
    for tag in a.models.split(','):
        model_id = MODELS[tag]
        t0 = time.time()
        ce = CrossEncoder(model_id, device='cuda:0', max_length=max_length)
        ce.model.eval()
        assert str(next(ce.model.parameters()).dtype) == 'torch.float32'
        n_params = sum(t.numel() for t in ce.model.parameters())
        revision = getattr(getattr(ce.model, 'config', None), '_commit_hash', None)
        with torch.no_grad():
            scores = ce.predict(pairs, batch_size=64, show_progress_bar=False)
        assert np.isfinite(scores).all()
        gpu_seconds = time.time() - t0
        per_query = []
        k = 0
        for q in qids:
            docs = routed[q]
            s = scores[k:k + len(docs)]
            k += len(docs)
            order = sorted(range(len(docs)), key=lambda i: (-float(s[i]), i))
            ranked = [docs[i] for i in order]
            m = metrics(qrels[q], ranked)
            per_query.append(dict(qid=q, **m))
        means = {key: float(np.mean([x[key] for x in per_query])) for key in ('ndcg_at10', 'mrr_at10')}
        # client-side timing: R=32 pairs of a query on four CPU cores, after one warmup
        del ce
        torch.cuda.empty_cache()
        torch.set_num_threads(a.cpu_threads)
        ce_cpu = CrossEncoder(model_id, device='cpu', max_length=max_length)
        ce_cpu.model.eval()
        times = []
        with torch.no_grad():
            for qi, q in enumerate(qids[:TIMING_QUERIES + 1]):
                batch = [(qtext[q], texts[d]) for d in routed[q]]
                t1 = time.perf_counter()
                ce_cpu.predict(batch, batch_size=R, show_progress_bar=False)
                dt = time.perf_counter() - t1
                if qi > 0:
                    times.append(dt)
        del ce_cpu
        result['models'][tag] = dict(model=model_id, revision=revision, parameters=int(n_params), means=means,
                                     gpu_scoring_seconds=gpu_seconds,
                                     cpu_seconds_per_query_R32=dict(threads=a.cpu_threads, queries=len(times),
                                                                    mean=float(np.mean(times)), values=times),
                                     per_query=per_query)
        print(json.dumps(dict(model=tag, parameters=int(n_params), ndcg_at10=round(100 * means['ndcg_at10'], 2),
                              mrr_at10=round(100 * means['mrr_at10'], 2), cpu_s_per_query=round(float(np.mean(times)), 3))), flush=True)
        (out / 'ladder.json').write_text(json.dumps(result, indent=1))
    (out / 'COMPLETE.json').write_text(json.dumps(dict(status='PASS', dataset=a.dataset, finished=time.time())))


if __name__ == '__main__':
    main()
