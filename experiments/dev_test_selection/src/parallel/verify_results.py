import argparse
import gzip
import json
import math
from pathlib import Path
import time
from common import save, sha


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('prepared',type=Path)
    ap.add_argument('candidates',type=Path)
    ap.add_argument('scores',type=Path)
    args=ap.parse_args()
    import numpy as np
    rels=json.loads((args.prepared/'qrels.json').read_text())
    dense=json.loads((args.prepared/'exact_top10.json').read_text())
    pools=json.loads((args.prepared/'pool_metrics.json').read_text())
    candidates=json.loads(args.candidates.read_text())
    configs={c['name']:c for c in candidates['configs']}
    result=json.loads((args.scores/'results.json').read_text())
    with gzip.open(args.scores/'scores.json.gz','rt') as f:
        scores=json.load(f)
    comparisons=0
    for cell in result['results']:
        config=configs[cell['config']]
        expected={}
        for q in result['qids']:
            docs=config['routed'][q][:cell['R']]
            assert len(set(docs))==len(docs)<=cell['R']
            assert all(math.isfinite(scores[q][d]) for d in docs)
            ranked=sorted(docs,key=lambda d:(-scores[q][d],d))[:10]
            pos={d:g for d,g in rels[q].items() if g>0}
            ideal=sum(g/math.log2(i+2) for i,g in enumerate(sorted(pos.values(),reverse=True)[:10]))
            oracle=sum(g/math.log2(i+2) for i,g in enumerate(sorted([pos.get(d,0) for d in docs],reverse=True)[:10]))
            pool=pools[cell['policy']][q][str(cell['p'])]
            values=dict(mrr_at10=next((1/(i+1) for i,d in enumerate(ranked) if d in pos),0),
                ndcg_at10=sum(pos.get(d,0)/math.log2(i+2) for i,d in enumerate(ranked))/ideal,
                recall_at10=sum(d in pos for d in ranked)/len(pos),oracle_ndcg_at10=oracle/ideal,
                ann_recall_at10=sum(d in dense[q] for d in docs)/len(dense[q]),
                ann_top10_agreement=sum(d in dense[q] for d in docs[:10])/len(dense[q]),
                qrels_candidate_recall=sum(d in pos for d in docs)/len(pos),
                probed_pool_qrels_recall=pool['qrels_recall'],actual_candidates=len(docs),probed_pool_size=pool['size'])
            for key,value in values.items():
                assert math.isfinite(cell['per_query'][q][key]) and abs(value-cell['per_query'][q][key])<1e-12,(q,key)
            expected[q]=values
            comparisons+=len(values)
        for key,mean in cell['means'].items():
            assert math.isfinite(mean) and abs(mean-np.mean([v[key] for v in expected.values()]))<1e-12,key
    # Paired changes retain the full query distribution, including adverse results.
    contrasts=[]
    rng=np.random.default_rng(20260916)
    index=rng.integers(0,len(result['qids']),size=(2000,len(result['qids'])))
    cells=[c for c in result['results'] if c['R']==256 and c['policy']=='strict_cap1.5']
    for selector in sorted({c['selector'] for c in cells}):
        group=sorted([c for c in cells if c['selector']==selector],key=lambda c:c['p'])
        for left,right in zip(group,group[1:]):
            for metric in ['ann_top10_agreement','ann_recall_at10','qrels_candidate_recall','mrr_at10','ndcg_at10']:
                d=np.array([right['per_query'][q][metric]-left['per_query'][q][metric] for q in result['qids']])
                lo,hi=np.quantile(d[index].mean(1),[.025,.975])
                contrasts.append(dict(left=left['config'],right=right['config'],metric=metric,delta=float(d.mean()),nominal95=[float(lo),float(hi)]))
    save(args.scores/'paired_changes.json',dict(contrasts=contrasts,bootstrap_draws=2000,seed=20260916,scope='exploratory nominal paired intervals; no multiplicity adjustment or equivalence assertion'))
    save(args.scores/'VERIFIED.json',dict(status='PASS',cells=len(result['results']),comparisons=comparisons,
        results_sha256=sha(args.scores/'results.json'),raw_scores_sha256=sha(args.scores/'scores.json.gz'),
        candidates_sha256=sha(args.candidates),finished=time.time()))


if __name__=='__main__':
    main()
