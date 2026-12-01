"""Quality of the Pacmann PCA-192 run: its own ranking, candidate recall@32, and its top-32
reranked with COURIER's 17M cross-encoder, on the same 400 NQ queries and 2 KiB texts."""
import json, math, sys, time
from pathlib import Path

SRC = Path('/encore/runs/eval_0916/quality_source_1789487068')
sys.path.insert(0, str(SRC))
from common import ROOT, text_prefix  # noqa: E402

PREP = Path('/encore/runs/eval_0916/quality_campaign_1789487160/fresh_nq/sweep_prepared')
RANK = Path(sys.argv[1])
OUT = Path(sys.argv[2])
R = 32
MODEL = 'cross-encoder/ettin-reranker-17m-v1'


def metrics(rels, ranked):
    relevant = {d: g for d, g in rels.items() if g > 0}
    w = [1 / math.log2(i + 2) for i in range(10)]
    ideal = sum(a * b for a, b in zip(sorted(relevant.values(), reverse=True), w))
    grades = [relevant.get(d, 0) for d in ranked[:10]]
    return dict(ndcg_at10=(sum(a * b for a, b in zip(grades, w)) / ideal) if ideal else 0.0,
                mrr_at10=next((1 / (i + 1) for i, v in enumerate(grades) if v > 0), 0.))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    qids = json.loads((PREP / 'query_ids.json').read_text())
    qtext = json.loads((PREP / 'query_texts.json').read_text())
    qrels = json.loads((PREP / 'qrels.json').read_text())
    doc_ids = json.loads((PREP / 'doc_ids.json').read_text())
    lists = {}
    for i, line in enumerate(RANK.read_text().splitlines()):
        if line.strip():
            lists[qids[i]] = [doc_ids[int(x)] for x in line.split()][:100]
    assert len(lists) == len(qids)
    own = [metrics(qrels[q], lists[q]) for q in qids]
    summary = {'own': {m: 100 * sum(x[m] for x in own) / len(own) for m in ('ndcg_at10', 'mrr_at10')}}
    def crec(q):
        pos = [d for d, g in qrels[q].items() if g > 0]
        return sum(1 for d in pos if d in set(lists[q][:R])) / len(pos) if pos else 0.0
    summary['cand_recall_at32'] = 100 * sum(crec(q) for q in qids) / len(qids)
    print('own:', json.dumps(summary), flush=True)

    wanted = {d for v in lists.values() for d in v[:R]}
    sys.path.insert(0, str(ROOT / 'encbench'))
    from bench import data
    t0 = time.time()
    texts = {did: text_prefix(t) for _, did, t in data.iter_docs('nq') if did in wanted}
    assert wanted == texts.keys(), len(wanted - texts.keys())
    print('texts %d in %.0fs' % (len(texts), time.time() - t0), flush=True)

    import torch
    from sentence_transformers import CrossEncoder
    torch.backends.cuda.matmul.allow_tf32 = False
    max_length = json.loads((SRC / 'PLAN.json').read_text())['scorer']['max_length']
    ce = CrossEncoder(MODEL, device='cuda:0' if torch.cuda.is_available() else 'cpu', max_length=max_length)
    pairs = [(qtext[q], texts[d]) for q in qids for d in lists[q][:R]]
    scores = ce.predict(pairs, batch_size=64, show_progress_bar=False)
    per, k = [], 0
    for q in qids:
        c = lists[q][:R]
        s = scores[k:k + len(c)]; k += len(c)
        ranked = [d for _, d in sorted(zip(s, c), key=lambda x: -float(x[0]))]
        per.append(dict(qid=q, **metrics(qrels[q], ranked)))
    summary['ce17m'] = {m: 100 * sum(x[m] for x in per) / len(per) for m in ('ndcg_at10', 'mrr_at10')}
    summary['source_rankings'] = str(RANK)
    summary['model'] = MODEL
    (OUT / 'per_query_ce17m.json').write_text(json.dumps(per))
    (OUT / 'SUMMARY.json').write_text(json.dumps(summary, indent=2))
    print('DONE', json.dumps(summary, indent=1), flush=True)


if __name__ == '__main__':
    main()
