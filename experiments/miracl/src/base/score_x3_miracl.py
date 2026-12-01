"""(Copy for baseline_x3_0927: identical scoring; only the CE parameter-count assertion added.)
Score several Pacmann ranking files in one process: the run's own ranking, candidate
recall@32, and its top-32 reranked with COURIER's 17M cross-encoder. Emits per-query values
for every arm so the paired bootstrap can use them. Definitions are copied unchanged from
score_pacmann_pca192.py / baseline_ce_rerank.py."""
import json, math, sys, time
from pathlib import Path

SRC = Path('/encore/runs/eval_0916/quality_source_1789487068')
sys.path.insert(0, str(SRC))
from common import ROOT, text_prefix  # noqa: E402

PREP = Path('/encore/archive/miracl/prepared')
OUT = Path(sys.argv[1])
ARMS = [(a.split('=')[0], Path(a.split('=', 1)[1])) for a in sys.argv[2:]]
R = 32
MODEL = 'cross-encoder/ettin-reranker-17m-v1'


def metrics(rels, ranked):
    relevant = {d: g for d, g in rels.items() if g > 0}
    w = [1 / math.log2(i + 2) for i in range(10)]
    ideal = sum(a * b for a, b in zip(sorted(relevant.values(), reverse=True), w))
    grades = [relevant.get(d, 0) for d in ranked[:10]]
    return dict(ndcg_at10=(sum(a * b for a, b in zip(grades, w)) / ideal) if ideal else 0.0,
                mrr_at10=next((1 / (i + 1) for i, v in enumerate(grades) if v > 0), 0.),
                judged_at10=sum(1 for d in ranked[:10] if d in rels) / 10)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    qids = json.loads((PREP / 'query_ids.json').read_text())
    qtext = json.loads((PREP / 'query_texts.json').read_text())
    qrels = json.loads((PREP / 'qrels.json').read_text())
    doc_ids = json.loads((PREP / 'doc_ids.json').read_text())
    if isinstance(doc_ids, dict):
        doc_ids = [doc_ids[str(i)] for i in range(len(doc_ids))]

    lists = {}
    for tag, path in ARMS:
        L = {}
        for i, line in enumerate(path.read_text().splitlines()):
            if line.strip():
                L[qids[i]] = [doc_ids[int(x)] for x in line.split()][:100]
        assert len(L) == len(qids), (tag, len(L))
        lists[tag] = L

    def crec(q, lst):
        pos = [d for d, g in qrels[q].items() if g > 0]
        return sum(1 for d in pos if d in set(lst[q][:R])) / len(pos) if pos else 0.0

    report = {}
    for tag, _ in ARMS:
        L = lists[tag]
        own = {q: metrics(qrels[q], L[q]) for q in qids}
        rec = {q: crec(q, L) for q in qids}
        report[tag] = {
            'own_means': {m: 100 * sum(own[q][m] for q in qids) / len(qids) for m in ('ndcg_at10', 'mrr_at10', 'judged_at10')},
            'cand_recall_at32': 100 * sum(rec[q] for q in qids) / len(qids),
            'own_per_query': own,
            'cand_recall_per_query': rec,
            'rankings': str(dict(ARMS)[tag]),
        }
        print(tag, 'own', json.dumps(report[tag]['own_means']),
              'crec', report[tag]['cand_recall_at32'], flush=True)

    wanted = {d for L in lists.values() for v in L.values() for d in v[:R]}
    sys.path.insert(0, str(ROOT / 'encbench'))
    from bench import data
    t0 = time.time()
    texts = {did: text_prefix(t) for _, did, t in data.iter_docs("miracl") if did in wanted}
    assert wanted == texts.keys(), len(wanted - texts.keys())
    print('texts %d in %.0fs' % (len(texts), time.time() - t0), flush=True)

    import torch
    from sentence_transformers import CrossEncoder
    torch.backends.cuda.matmul.allow_tf32 = False
    max_length = json.loads((SRC / 'PLAN.json').read_text())['scorer']['max_length']
    dev = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    print('device', dev, torch.cuda.get_device_name(0) if torch.cuda.is_available() else '', flush=True)
    ce = CrossEncoder(MODEL, device=dev, max_length=max_length)
    # 16,797,440 = trained head loaded; 16,863,489 = randomly initialized head (encbench trap)
    nparam = sum(p.numel() for p in ce.model.parameters())
    import sentence_transformers
    print('ce params', nparam, 'sentence_transformers', sentence_transformers.__version__, flush=True)
    assert nparam == 16797440, nparam

    for tag, _ in ARMS:
        L = lists[tag]
        pairs = [(qtext[q], texts[d]) for q in qids for d in L[q][:R]]
        scores = ce.predict(pairs, batch_size=64, show_progress_bar=False)
        per, k = {}, 0
        for q in qids:
            c = L[q][:R]
            s = scores[k:k + len(c)]; k += len(c)
            ranked = [d for _, d in sorted(zip(s, c), key=lambda x: -float(x[0]))]
            per[q] = metrics(qrels[q], ranked)
        report[tag]['ce17m_means'] = {m: 100 * sum(per[q][m] for q in qids) / len(qids)
                                     for m in ('ndcg_at10', 'mrr_at10', 'judged_at10')}
        report[tag]['ce17m_per_query'] = per
        print(tag, 'ce17m', json.dumps(report[tag]['ce17m_means']), flush=True)

    report['_meta'] = {'model': MODEL, 'R': R, 'queries': len(qids), 'max_length': max_length, 'ce_params': nparam}
    (OUT / 'ARMS.json').write_text(json.dumps(report, indent=1))
    print('WROTE', OUT / 'ARMS.json', flush=True)
    for tag, _ in ARMS:
        r = report[tag]
        print('%-12s own %.2f/%.2f  crec %.2f  +CE %.2f/%.2f' % (
            tag, r['own_means']['mrr_at10'], r['own_means']['ndcg_at10'], r['cand_recall_at32'],
            r['ce17m_means']['mrr_at10'], r['ce17m_means']['ndcg_at10']), flush=True)


if __name__ == '__main__':
    main()
