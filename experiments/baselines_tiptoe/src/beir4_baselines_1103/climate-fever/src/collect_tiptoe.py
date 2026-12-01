"""Verify the private Tiptoe run against the plaintext oracle and summarise quality and costs."""
import json
import math
import statistics
import sys
from pathlib import Path

import numpy as np

BASE = Path('/encore/runs/eval_0916/quality_campaign_1789487160/fresh_climate-fever/sweep_prepared')
REF = Path('/encore/runs/efficient_followup_0917/baselines_v3/tiptoe_results/QUALITY_VERIFIED.json')


def main():
    root = Path(sys.argv[1])
    items = [json.loads(line) for line in (root / 'tiptoe_results' / 'queries.jsonl').read_text().splitlines()]
    assert [v['query_index'] for v in items] == list(range(400))
    ranks = [[v['Row'] for v in item['scores']] for item in items]
    assert ranks == json.loads((root / 'inputs' / 'tiptoe_plaintext_oracle.json').read_text()), 'decrypted ranks differ from the oracle'
    ids = json.loads((BASE / 'doc_ids.json').read_text())
    qids = json.loads((BASE / 'query_ids.json').read_text())
    rels = json.loads((BASE / 'qrels.json').read_text())
    per = []
    for q, rank in zip(qids, ranks):
        assert len(rank) == len(set(rank)) and all(0 <= r < len(ids) for r in rank)
        truth = rels[q]
        grades = [float(truth.get(str(ids[i]), 0)) for i in rank[:10]]
        ideal = sum(v / math.log2(i + 2) for i, v in enumerate(sorted(map(float, truth.values()), reverse=True)[:10]))
        per.append(dict(qid=q, mrr_at10=next((1 / (i + 1) for i, v in enumerate(grades) if v > 0), 0),
                        ndcg_at10=sum(v / math.log2(i + 2) for i, v in enumerate(grades)) / ideal if ideal else 0))
    cost_keys = ['online_seconds', 'token_seconds', 'online_up_mib', 'online_down_mib', 'token_up_mib', 'token_down_mib']
    costs = {k: statistics.mean(v[k] for v in items) for k in cost_keys}
    complete = json.loads((root / 'tiptoe_results' / 'COMPLETE.json').read_text())
    inputs = json.loads((root / 'inputs' / 'COMPLETE.json').read_text())
    ref = json.loads(REF.read_text())
    summary = dict(
        status='PASS',
        configuration='DenseOn768 encoder, Tiptoe native transform: PCA-192, five signed bits, 2624 clusters, one probe, 20% duplication',
        metrics={k: statistics.mean(v[k] for v in per) for k in ['mrr_at10', 'ndcg_at10']},
        costs_per_query=costs,
        online_total_mib=costs['online_up_mib'] + costs['online_down_mib'],
        token_total_mib=costs['token_up_mib'] + costs['token_down_mib'],
        server_hint_serialized_mib=complete['server_hint_serialized_mib'],
        database_setup_seconds=complete['database_setup_seconds'],
        transform=dict(s0=inputs['s0'], t=inputs['t_native'], records_rms=inputs['records_rms'],
                       clip_fraction=inputs['records_clip_fraction'], variance_kept_by_192=inputs['variance_kept_by_192']),
        quality_plaintext_variants=inputs['quality_plaintext'],
        reference_768_4bit=dict(metrics=ref['metrics'], costs=ref['costs']),
        per_query=per,
        scope='Adapted public implementation on common DenseOn768 inputs with the native PCA-192/5-bit transform; in-process resident server; no CE or text fetch; CPU allocation 24-31.')
    (root / 'SUMMARY.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k != 'per_query'}, indent=2))


if __name__ == '__main__':
    main()
