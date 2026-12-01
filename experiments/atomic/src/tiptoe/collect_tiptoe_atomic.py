"""Verify one private Tiptoe run against its plaintext oracle, write its ranking file (top-100 corpus rows per query, the
format score_atomic.py reads) and its per-query costs. usage: collect_tiptoe_atomic.py ROOT  (ROOT holds inputs/, tiptoe_results/)"""
import json
import statistics
import sys
from pathlib import Path


def main():
    root = Path(sys.argv[1])
    inputs = json.loads((root / 'inputs' / 'COMPLETE.json').read_text())
    items = [json.loads(line) for line in (root / 'tiptoe_results' / 'queries.jsonl').read_text().splitlines()]
    assert [v['query_index'] for v in items] == list(range(inputs['queries']))
    ranks = [[v['Row'] for v in item['scores']] for item in items]
    assert ranks == json.loads((root / 'inputs' / 'tiptoe_plaintext_oracle.json').read_text()), 'decrypted ranks differ from the oracle'
    (root / 'rankings.txt').write_text(''.join(' '.join(map(str, r[:100])) + '\n' for r in ranks))
    keys = ['online_seconds', 'token_seconds', 'online_up_mib', 'online_down_mib', 'token_up_mib', 'token_down_mib']
    costs = {k: statistics.mean(v[k] for v in items) for k in keys}
    complete = json.loads((root / 'tiptoe_results' / 'COMPLETE.json').read_text())
    summary = dict(status='PASS', kmeans_seed=inputs['kmeans_seed'], clusters=inputs['clusters'], documents=inputs['documents'],
                   queries=inputs['queries'], costs_per_query=costs,
                   online_total_mib=costs['online_up_mib'] + costs['online_down_mib'],
                   token_total_mib=costs['token_up_mib'] + costs['token_down_mib'],
                   server_hint_serialized_mib=complete['server_hint_serialized_mib'],
                   database_setup_seconds=complete['database_setup_seconds'])
    (root / 'SUMMARY.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
