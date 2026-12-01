"""Per-query deliverables of one corpus: results/per_query/<corpus>__colbert_<config>__run<r>.json
and, once all three runs exist, <corpus>__colbert_<config>__mean3.json (per-query mean over runs).
Query order is the campaign's query_ids.json order."""
import argparse
import json
from pathlib import Path

import numpy as np

from cx_common import CONFIGS, QUERY_DIR, RESULTS, SEEDS, read, save, sha


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--dataset', required=True)
    args = p.parse_args()
    out = RESULTS / 'per_query'
    out.mkdir(parents=True, exist_ok=True)
    qids = read(QUERY_DIR / args.dataset / 'prepared' / 'query_ids.json')
    assert len(qids) == 400
    runs = {}
    for run in (1, 2, 3):
        path = RESULTS / args.dataset / f'run{run}' / 'RESULTS.json'
        if not path.exists():
            continue
        results = read(path)
        assert results['query_ids'] == qids and results['query_count'] == 400
        runs[run] = {}
        for config in CONFIGS:
            rows = results['configs'][config]['per_query']
            assert list(rows) == qids
            item = dict(query_ids=qids, ndcg10=[rows[q]['ndcg_at10'] for q in qids],
                        mrr10=[rows[q]['mrr_at10'] for q in qids], dataset=args.dataset, config=config,
                        run=run, seed=SEEDS[run], codec_sha256=results['codec_sha256'],
                        source=str(path), source_sha256=sha(path))
            save(out / f'{args.dataset}__colbert_{config}__run{run}.json', item)
            runs[run][config] = item
    if len(runs) == 3:
        for config in CONFIGS:
            ndcg = np.array([runs[r][config]['ndcg10'] for r in (1, 2, 3)], dtype=np.float64)
            mrr = np.array([runs[r][config]['mrr10'] for r in (1, 2, 3)], dtype=np.float64)
            save(out / f'{args.dataset}__colbert_{config}__mean3.json',
                 dict(query_ids=qids, ndcg10=ndcg.mean(0).tolist(), mrr10=mrr.mean(0).tolist(),
                      dataset=args.dataset, config=config, runs=[1, 2, 3], seeds=[SEEDS[r] for r in (1, 2, 3)],
                      aggregation='per-query arithmetic mean over the three runs'))
    print(json.dumps(dict(dataset=args.dataset, runs=sorted(runs),
                          means={f'run{r}': {c: [round(100 * float(np.mean(v[c]['ndcg10'])), 4),
                                                 round(100 * float(np.mean(v[c]['mrr10'])), 4)]
                                             for c in CONFIGS} for r, v in runs.items()})), flush=True)


if __name__ == '__main__':
    main()
