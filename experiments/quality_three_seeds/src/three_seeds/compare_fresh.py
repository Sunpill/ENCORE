"""Environment gate: cross-encoder scores computed now (no cache) against the published cached scores.
usage: compare_fresh.py CACHED.json FRESH.json OUT.json"""
import gzip
import json
import sys
from pathlib import Path

import numpy as np

cached_path, fresh_path, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
cached, fresh = json.loads(cached_path.read_text()), json.loads(fresh_path.read_text())
with gzip.open(str(cached_path).replace('.json', '.scores.json.gz'), 'rt') as f:
    sc = json.load(f)
with gzip.open(str(fresh_path).replace('.json', '.scores.json.gz'), 'rt') as f:
    sf = json.load(f)
diffs = np.array([sc[q][d] - sf[q][d] for q in sc for d in sc[q]])
cells = []
for a, b in zip(cached['results'], fresh['results']):
    assert (a['config'], a['R'], a['scorer']) == (b['config'], b['R'], b['scorer'])
    worst = max(abs(a['per_query'][q][k] - b['per_query'][q][k]) for q in cached['qids'] for k in ('ndcg_at10', 'mrr_at10'))
    changed = sum(a['per_query'][q]['ndcg_at10'] != b['per_query'][q]['ndcg_at10'] for q in cached['qids'])
    cells.append(dict(config=a['config'], R=a['R'], scorer=a['scorer'], ndcg_cached=100 * a['means']['ndcg_at10'],
                      ndcg_fresh=100 * b['means']['ndcg_at10'], mrr_cached=100 * a['means']['mrr_at10'],
                      mrr_fresh=100 * b['means']['mrr_at10'], queries_with_changed_ndcg=changed,
                      worst_per_query_difference=worst))
result = dict(pairs=int(len(diffs)), max_abs_score_difference=float(np.abs(diffs).max()),
              mean_abs_score_difference=float(np.abs(diffs).mean()), identical_scores=int((diffs == 0).sum()),
              parameters=fresh['scorer']['parameters'], sentence_transformers=fresh['scorer']['sentence_transformers'],
              torch=fresh['scorer']['torch'], fresh_pair_counts=fresh['pair_counts'],
              cached_pair_counts=cached['pair_counts'], cells=cells)
out.write_text(json.dumps(result, indent=1))
print(json.dumps(result, indent=1))
