import csv
import hashlib
import json
from pathlib import Path
import sys
import time
import numpy as np

METRICS=['ann_top10_agreement','ann_recall_at10','qrels_candidate_recall','mrr_at10','ndcg_at10']


def read(path):return json.loads(path.read_text())
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def save(path,value):
    temp=path.with_suffix('.tmp');temp.write_text(json.dumps(value,indent=2));temp.replace(path)


def analyze(study,out):
    out.mkdir(exist_ok=False)
    complete=read(study/'COMPLETE.json');assert complete['status']=='PASS' and not complete['gate']
    phases={};rows=[]
    for phase in ['A1','A2']:
        verified=read(study/phase/'VERIFIED.json')
        assert sha(study/phase/'VERIFIED.json')==complete[phase+'_verified_sha256']
        assert sha(study/phase/'results.json')==verified['results_sha256']
        results=read(study/phase/'results.json');phases[phase]=results
        for cell in results['results']:
            if cell['R']!=256 or not cell['selector'].startswith('saq_b'):continue
            bits=float(cell['selector'][5:]);info=read(study/'codecs'/f'b{bits:g}_INVENTORY.json')
            width=info['packed_record_bytes_with_ID'];cap=info['fixed_capacity'];p=cell['p']
            row=dict(phase=phase,dataset=complete['dataset'],precision=complete['precision'],p=p,R=256,
                nominal_average_bits=bits,actual_average_code_bits=info['actual_average_code_bits'],
                record_bytes=width,embedding_db_bytes=4096*(4+cap*width),text_db_bytes=complete['N']*2048,
                fp32_padded_embedding_db_bytes=4096*(4+cap*(768*4+4)),
                nominal_fp32_value_compression=32/bits,
                actual_embedding_db_compression=(4+cap*(768*4+4))/(4+cap*width),
                fetched_plaintext_bytes=p*(4+cap*width)+256*2048,public_saq_parameter_bytes=info['public_parameter_bytes'],
                **{m:cell['means'][m] for m in METRICS})
            rows.append(row)
    qids=phases['A2']['qids'];assert len(qids)==400
    cells=sorted([c for c in phases['A2']['results'] if c['R']==256],key=lambda c:float(c['selector'][5:]))
    reference=next(c for c in cells if c['selector']=='saq_b1')
    pairs={(left['config'],right['config']):(left,right) for left,right in zip(cells,cells[1:])}
    pairs.update({(reference['config'],c['config']):(reference,c) for c in cells if c!=reference})
    index=np.random.default_rng(20260916).integers(0,len(qids),(2000,len(qids)))
    contrasts=[]
    for left,right in pairs.values():
        for metric in METRICS:
            delta=np.asarray([right['per_query'][q][metric]-left['per_query'][q][metric] for q in qids])
            assert np.isfinite(delta).all()
            interval=np.quantile(delta[index].mean(1),[.025,.975])
            contrasts.append(dict(left=left['config'],right=right['config'],metric=metric,
                delta=float(delta.mean()),nominal95=interval.tolist(),nonzero_queries=int(np.count_nonzero(delta))))
    best={m:max(c['means'][m] for c in cells) for m in ['mrr_at10','ndcg_at10']}
    decisions=[]
    for tolerance in [0,.005,.01]:
        eligible=[c for c in cells if all(best[m]-c['means'][m]<=tolerance+1e-12 for m in best)]
        choices=eligible or cells
        selected=min(choices,key=lambda c:(0 if eligible else max(best[m]-c['means'][m] for m in best),
            next(r['record_bytes'] for r in rows if r['phase']=='A2' and r['nominal_average_bits']==float(c['selector'][5:]))))
        decisions.append(dict(tolerance=tolerance,selected=selected['config'],jointly_feasible=bool(eligible),reference=best))
    with (out/'quality_and_bytes.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    save(out/'BIT_CONTRASTS.json',dict(contrasts=contrasts,draws=2000,seed=20260916,
        scope='Exploratory paired query bootstrap; nominal intervals without multiple-comparison correction. A2 analysis specified after legacy results observed; no equivalence claim.'))
    save(out/'BIT_SELECTION.json',dict(decisions=decisions,scope='Exploratory reused-query choice for inspection, not held-out validation; existing cost queue measures 1/2-bit reference points.'))
    save(out/'COMPLETE.json',dict(status='PASS',dataset=complete['dataset'],precision=complete['precision'],rows=len(rows),
        source_complete_sha256=sha(study/'COMPLETE.json'),contrasts=len(contrasts),
        byte_scope='Actual serialized embedding DB includes cell length, IDs, SAQ factors, and fixed cell padding. Separate text DB uses 2048-byte records. Fetched plaintext bytes exclude PIR expansion and are not measured communication or latency.',
        metric_note='ann_top10_agreement is ANN Recall@10 against exhaustive top10. ann_recall_at10 is legacy field name for coverage of exhaustive top10 within R=256, not ANN top10 agreement.',finished=time.time()))


def main():
    quality,out=map(Path,sys.argv[1:3]);out.mkdir(exist_ok=False)
    deadline=time.time()+7*86400
    names=[entry[0] for entry in read(quality/'PLAN.json')['sequence'] if entry[0]!='fresh_fp32_gate']
    for name in names:
        study=quality/name
        while not (study/'COMPLETE.json').exists():
            if time.time()>deadline or (quality/'FAILURE.json').exists() or (study/'FAILURE.json').exists():
                raise RuntimeError('Required quality result failed or finite deadline exceeded: '+name)
            save(out/'STATUS.json',dict(phase='waiting_for_quality',study=name,at=time.time()));time.sleep(30)
        analyze(study,out/name)
    save(out/'COMPLETE.json',dict(status='PASS',studies=names,at=time.time()))


if __name__=='__main__':
    try:main()
    except Exception as exc:
        out=Path(sys.argv[2])
        if out.exists():save(out/'FAILURE.json',dict(reason=str(exc),at=time.time()))
        raise
