import argparse
import csv
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import time
from common import ENVIRONMENTS, HERE, QUALITY, save, sha, source_identity


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('dataset')
    ap.add_argument('output',type=Path)
    ap.add_argument('--prepared',type=Path)
    ap.add_argument('--encoded',type=Path)
    args=ap.parse_args()
    assert bool(args.prepared) != bool(args.encoded)
    args.output.mkdir(exist_ok=False,parents=True)
    plan=json.loads((HERE/'PLAN.json').read_text())
    save(args.output/'IDENTITY.json',dict(**source_identity(),dataset=args.dataset,prepared=str(args.prepared),encoded=str(args.encoded)))
    py=str(ENVIRONMENTS/'plir_encbench/bin/python')
    ce_py=str(ENVIRONMENTS/'ce_eval/bin/python')

    def run(label,command):
        assert shutil.disk_usage(args.output).free>(100<<30), 'Disk headroom below 100 GiB'
        with (args.output/(label+'.log')).open('w') as log:
            p=subprocess.Popen([str(x) for x in command],stdout=log,stderr=subprocess.STDOUT)
            state=dict(phase=label,pid=os.getpid(),child_pid=p.pid,started=time.time(),command=list(map(str,command)))
            save(args.output/'STATUS.json',state)
            code=p.wait()
        state.update(exit_code=code,finished=time.time())
        with (args.output/'commands.jsonl').open('a') as f:f.write(json.dumps(state)+'\n')
        if code:
            save(args.output/'FAILURE.json',state)
            raise RuntimeError(f'{label} exit {code}')

    original=args.prepared
    if args.encoded:
        original=args.output/'fp32_prepared'
        run('prepare_fp32',[py,'-u',HERE/'prepare_fp32.py',args.dataset,original,'--encoded',args.encoded])
    prepared=args.output/'sweep_prepared'
    run('prepare_sweep',[py,'-u',HERE/'prepare_sweep.py',original,prepared])
    meta=json.loads((prepared/'prepared.done.json').read_text())
    import numpy as np
    qids=json.loads((prepared/'query_ids.json').read_text())
    ids=json.loads((prepared/'doc_ids.json').read_text())
    assignment=np.fromfile(prepared/'assignment_strict_cap1.5.u32',dtype=np.uint32)
    probes=np.load(prepared/'qcells.npy')
    codec_dir=args.output/'codecs';codec_dir.mkdir()
    cand_dir=args.output/'candidate_files';cand_dir.mkdir()
    binary=QUALITY/'protocol_aligned/saq_aligned'
    prior_codecs=original.parent/'codecs'
    codec_inventory={}

    def codec(bits):
        tag=f'{bits:g}'
        if tag in codec_inventory:return codec_inventory[tag]
        prefix=codec_dir/f'strict_cap1.5__saq_b{tag}'
        old=prior_codecs/prefix.name
        if args.prepared and Path(str(old)+'.encoded.done.json').exists():
            recorded=json.loads(Path(str(old)+'.encoded.done.json').read_text())
            assert recorded['binary_sha256']==sha(binary)
            for suffix in ['.packed.bin','.parameters.bin','.codec.json']:
                old_file=Path(str(old)+suffix)
                assert sha(old_file)==recorded['artifacts'][suffix]
                Path(str(prefix)+suffix).symlink_to(old_file)
        else:
            run('encode_b'+tag,[binary,'encode',prepared,meta['N'],768,4096,'strict_cap1.5',tag,prefix])
        value=json.loads(Path(str(prefix)+'.codec.json').read_text())
        assert value['serialized_all_bytes_equal'] and value['packed_roundtrip_mismatches']==0
        assert value['reloaded_estimator_max_error']<=1e-5 and value['N']==meta['N']
        capacity=math.ceil(1.5*meta['N']/4096)
        value.update(actual_average_code_bits=sum(d*b for d,b in value['plan'])/768,
            packed_file_bytes=Path(str(prefix)+'.packed.bin').stat().st_size,
            public_parameter_bytes=Path(str(prefix)+'.parameters.bin').stat().st_size,
            fp32_value_bytes=meta['N']*768*4,fp16_value_bytes=meta['N']*768*2,
            fixed_capacity=capacity,padded_saq_database_bytes=4096*capacity*value['packed_record_bytes_with_ID'],
            padded_fp32_database_bytes=4096*capacity*(768*4+4),
            padded_document_database_bytes=meta['N']*2048,
            byte_scope='serialized payload including ID and SAQ factors; cryptographic expansion measured separately')
        save(codec_dir/f'b{tag}_INVENTORY.json',value)
        codec_inventory[tag]=(prefix,value)
        return prefix,value

    def search(bits,p):
        tag=f'{bits:g}';prefix,info=codec(bits)
        name=f'strict_cap1.5__saq_b{tag}__p{p}'
        target=cand_dir/name
        run(name,[HERE/'search',prepared,meta['N'],meta['NQ'],'strict_cap1.5',prefix,prepared/'probes.u32',p,target])
        search_meta=json.loads(Path(str(target)+'.search.json').read_text())
        assert search_meta['failure_count']==0 and search_meta['all_wire_IDs_checked']==meta['N']
        routed={q:[] for q in qids};prior={q:math.inf for q in qids}
        with Path(str(target)+'.candidates.tsv').open() as f:
            for row in csv.DictReader(f,delimiter='\t'):
                qi,di=int(row['query_row']),int(row['document_row'])
                value=float(row['cosine_estimate']);q=qids[qi]
                assert math.isfinite(value) and value<=prior[q]+1e-7
                assert assignment[di] in probes[qi,:p]
                prior[q]=value;routed[q].append(ids[di])
        assert all(len(v)==len(set(v))<=256 for v in routed.values())
        return dict(name=name,policy='strict_cap1.5',selector='saq_b'+tag,p=p,routed=routed,codec=info,
                    candidate_file_sha256=sha(Path(str(target)+'.candidates.tsv')))

    caches=[]
    for path in [QUALITY/'protocol_aligned/datasets'/args.dataset/'core/scores/scores.sqlite',
                 QUALITY/'protocol_aligned/datasets'/args.dataset/'followup/scores/scores.sqlite',
                 QUALITY/'probe_extension_run_20260915_180302'/args.dataset/'scores/scores.sqlite']:
        if path.exists():caches.extend(['--extra-cache',path])

    def score(label,configs,extra=()):
        path=args.output/(label+'_candidates.json')
        save(path,dict(qids=qids,configs=configs))
        scores=args.output/label
        run(label,[ce_py,'-u',HERE/'score.py',prepared,path,scores,*caches,*extra])
        run(label+'_audit',[py,HERE/'verify_results.py',prepared,path,scores])
        return json.loads((scores/'results.json').read_text())

    a1=json.loads((prepared/'exact_candidates.json').read_text())['configs']
    saq={p:search(1,p) for p in plan['probes']}
    a1.extend(saq.values())
    measured=score('A1',a1)
    rows=[v for v in measured['results'] if v['R']==256 and v['selector']=='saq_b1']
    best={k:max(c['means'][k] for c in rows) for k in ['mrr_at10','ndcg_at10']}
    decisions=[]
    for tol in plan['selection']['sensitivity_tolerances']:
        feasible=[c for c in rows if all(best[k]-c['means'][k]<=tol+1e-12 for k in best)]
        chosen=min(feasible,key=lambda c:c['p']) if feasible else min(rows,key=lambda c:(max(best[k]-c['means'][k] for k in best),c['p']))
        decisions.append(dict(tolerance=tol,p=chosen['p'],jointly_feasible=bool(feasible),reference=best,selected=chosen['means']))
    selected=next(v['p'] for v in decisions if v['tolerance']==plan['selection']['quality_tolerance_absolute'])
    save(args.output/'SELECTION.json',dict(p=selected,sensitivity=decisions,scope=plan['selection'],A1_results_sha256=sha(args.output/'A1/results.json')))
    a2=[saq[selected] if b==1 else search(b,selected) for b in plan['average_bits']]
    score('A2',a2,['--extra-cache',args.output/'A1/scores.sqlite'])
    save(args.output/'COMPLETE.json',dict(status='PASS',dataset=args.dataset,precision='fresh_fp32' if args.encoded else 'inherited_fp16_cache',
         gate=meta['gate'],N=meta['N'],NQ=meta['NQ'],A1_configurations=len(a1),A2_configurations=len(a2),selected_p=selected,
         A1_verified_sha256=sha(args.output/'A1/VERIFIED.json'),A2_verified_sha256=sha(args.output/'A2/VERIFIED.json'),finished=time.time()))
    save(args.output/'STATUS.json',dict(phase='complete',updated=time.time()))


if __name__=='__main__':
    main()
