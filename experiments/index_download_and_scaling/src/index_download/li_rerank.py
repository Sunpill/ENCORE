"""Late interaction as the second-stage scorer: LateOn MaxSim over the same 2 KiB texts the cross-encoder reads.

Per corpus and primary build (pub_s1, leg_s2, leg_s3): rerank (a) COURIER's candidates, strict_cap1.5 SAQ2 top 32
at the selected p (COURIER_CANDS.json, regenerated and checked), and (b) the exhaustive SAQ2 top 32 of INDEX_SCAN.json, by LateOn MaxSim.
LateOn = the checkpoint and pylate settings of lateon_allcorpora_0923 (document_length 300, query_length 32).
Metrics are score_seed.py's. usage: li_rerank.py DATASET OUTDIR
"""
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

SEEDS = Path('/encore/runs/quality_seeds_0930')
QUALITY = Path('/encore/runs/campaign_0915/quality')
CORPUS = Path('/encore/base/encbench/data')
SNAP = next(iter(Path('/encore/base/hf_cache/hub/models--lightonai--LateOn/snapshots').iterdir()))
SELECTED_P = {'nq': 128, 'hotpotqa': 128, 'msmarco': 64, 'fever': 128, 'climate-fever': 64, 'dbpedia': 128}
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


def main():
    ds, outdir = sys.argv[1], Path(sys.argv[2])
    import fcntl
    lock = (outdir.parent / 'gpu.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX)
    import torch
    from pylate import models
    assert 'GPU-' + str(torch.cuda.get_device_properties(0).uuid) == GPU_UUID
    torch.set_num_threads(4)
    started = time.time()
    source = QUALITY / ds
    qids = json.loads((source / 'query_ids.json').read_text())
    qtext = json.loads((source / 'query_texts.json').read_text())
    qrels = json.loads((source / 'qrels.json').read_text())
    scan = json.loads((outdir / ds / 'INDEX_SCAN.json').read_text())
    courier = json.loads((outdir / ds / 'COURIER_CANDS.json').read_text())
    assert courier['p'] == SELECTED_P[ds]
    sets = {}
    for tag in TAGS:
        sets['courier', tag] = {q: courier['candidates'][tag][q][:R] for q in qids}
        sets['exhaustive', tag] = {q: scan['runs'][tag]['candidates'][q][:R] for q in qids}
    wanted = {d for c in sets.values() for v in c.values() for d in v}
    texts = {}
    with (CORPUS / ds / 'docs_ordered.jsonl').open() as f:
        for line in f:
            row = json.loads(line)
            if row['id'] in wanted:
                texts[row['id']] = text_prefix(row['t'])
    assert wanted == texts.keys()

    model = models.ColBERT(model_name_or_path=str(SNAP), device='cuda')
    model.eval()
    order = sorted(texts)
    with torch.inference_mode():
        qe = model.encode([qtext[q] for q in qids], batch_size=32, is_query=True, show_progress_bar=False, convert_to_numpy=True)
        de = model.encode([texts[d] for d in order], batch_size=64, is_query=False, show_progress_bar=False, convert_to_numpy=True)
    qemb = {q: torch.from_numpy(np.asarray(e, dtype=np.float32)).cuda() for q, e in zip(qids, qe)}
    demb = {d: torch.from_numpy(np.asarray(e, dtype=np.float32)).cuda() for d, e in zip(order, de)}
    score = {}
    for c in sets.values():
        for q, docs in c.items():
            for d in docs:
                if (q, d) not in score:
                    score[q, d] = float((qemb[q] @ demb[d].T).max(dim=1).values.sum())

    result = dict(dataset=ds, R=R, selected_p=SELECTED_P[ds], model=str(SNAP), document_length=model.document_length,
                  query_length=model.query_length, docs_encoded=len(order), runs={})
    for (kind, tag), c in sets.items():
        per = {}
        for q in qids:
            ranked = sorted(c[q], key=lambda d: (-score[q, d], d))
            per[q] = metrics(qrels[q], ranked, c[q])
        result['runs'].setdefault(kind, {})[tag] = {k: float(np.mean([per[q][k] for q in qids])) for k in next(iter(per.values()))}
    result['means'] = {kind: {k: float(np.mean([result['runs'][kind][t][k] for t in TAGS])) for k in result['runs'][kind][TAGS[0]]}
                       for kind in result['runs']}
    result['elapsed_s'] = time.time() - started
    path = outdir / ds / 'LI_RERANK.json'
    tmp = Path(str(path) + '.tmp')
    tmp.write_text(json.dumps(result, indent=1))
    tmp.replace(path)
    print(json.dumps(dict(phase='complete', dataset=ds, means=result['means'])), flush=True)


if __name__ == '__main__':
    main()
