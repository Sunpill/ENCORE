import argparse
import hashlib
import json
import math
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--dataset', required=True)
    p.add_argument('--system', choices=['tiptoe', 'pacmann'], required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    prepared = Path('/encore/runs/campaign_0915/quality/protocol_aligned/datasets')/args.dataset/'prepared'
    docids = json.loads((prepared/'doc_ids.json').read_text())
    qids = json.loads((prepared/'query_ids.json').read_text())
    qrels = json.loads((prepared/'qrels.json').read_text())
    if args.system == 'tiptoe':
        items = [json.loads(line) for line in (args.output/'queries.jsonl').read_text().splitlines()]
        assert [x['query_index'] for x in items] == list(range(400))
        rows = [[x['Row'] for x in item['scores']] for item in items]
        oracle = json.loads((args.root/'inputs'/args.dataset/'tiptoe_plaintext_oracle.json').read_text())
        assert rows == oracle, 'Private decrypted ranks differ from exact native integer-score oracle'
    else:
        rows = [[int(x) for x in line.split()] for line in (args.output/'rankings.txt').read_text().splitlines() if line.strip()]
        assert len(rows) == 400
    metrics = []
    for qid, ranking in zip(qids, rows, strict=True):
        assert len(set(ranking)) == len(ranking) and all(0 <= r < len(docids) for r in ranking)
        truth = qrels[qid]
        rels = [float(truth.get(str(docids[r]), 0)) for r in ranking]
        gain = lambda x: 2**x-1
        dcg = sum(gain(r)/math.log2(i+2) for i, r in enumerate(rels[:10]))
        ideal = sum(gain(r)/math.log2(i+2) for i, r in enumerate(sorted(map(float, truth.values()), reverse=True)[:10]))
        rr = lambda k: next((1/(i+1) for i,r in enumerate(rels[:k]) if r>0), 0)
        metrics.append(dict(qid=qid, mrr10=rr(10),mrr100=rr(100),ndcg10=dcg/ideal if ideal else 0))
    result = dict(system=args.system, dataset=args.dataset, queries=400, metrics={k:sum(x[k] for x in metrics)/400 for k in ['mrr10','mrr100','ndcg10']},
        per_query=metrics, scope='Quality of IDs returned by actual native private ANN; no CE reranking',
        query_ids_sha256=hashlib.sha256((prepared/'query_ids.json').read_bytes()).hexdigest())
    (args.output/'QUALITY.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result['metrics']))


if __name__ == '__main__':
    main()
