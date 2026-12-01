import os
from pathlib import Path
import signal
import sys
import time
from common import read, save, sha
from quality_input_plan import quality_input
from check_selected_probe import check
import process_runner

SOURCE=Path(__file__).resolve().parent


def alive(owner):
    path=Path('/proc')/str(owner['pid'])/'stat'
    if not path.exists():return False
    return (int(path.read_text().rsplit(')',1)[1].split()[19])==owner['start_ticks']
            and Path('/proc/sys/kernel/random/boot_id').read_text().strip()==owner['boot_id'])


def main():
    out,quality=map(Path,sys.argv[1:3]);out.mkdir(exist_ok=False)
    old=read(SOURCE/'BASELINE_LAUNCH.json');oldroot=Path(old['run_root'])
    settings=read(SOURCE/'DEPENDENCIES.json')
    for name,digest in read(SOURCE/'SOURCE_MANIFEST.json')['files'].items():assert sha(SOURCE/name)==digest,name
    def interrupted(signum,frame):
        if process_runner.ACTIVE:
            child,owner,label=process_runner.ACTIVE;process_runner.stop_owned(child,owner)
        save(out/'INTERRUPTED.json',dict(signal=signum,at=time.time()))
        raise SystemExit(128+signum)
    signal.signal(signal.SIGTERM,interrupted);signal.signal(signal.SIGINT,interrupted)
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',MKL_NUM_THREADS='4',
             NUMEXPR_NUM_THREADS='4',TOKENIZERS_PARALLELISM='false',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
    gate_prefix=['taskset','-c','44-47',sys.executable,'-u']
    prefix=['taskset','-c','24-27',sys.executable,'-u']
    scorer=out/'score_returned_saq'
    process_runner.run(gate_prefix+[str(SOURCE/'build_scorer.py'),'--out',str(scorer)],'build',out,env,600)
    scorer_sha=sha(scorer)
    save(out/'PLAN.json',dict(datasets=['nq','hotpotqa'],bits=[1,2],R=256,query_indices=[0,200,399],
        p='selected from each completed fresh-FP32 A1 MRR/nDCG sweep; carried unchanged to costs',
        scope='Four finite two-PIR cost cells. Black-box backend unchanged. Cold staged implementation, shared host, cached query encoding; no resident/WAN/whole-client RSS claim.',
        old_cost_run=str(oldroot),quality_root=str(quality),source_manifest_sha256=sha(SOURCE/'SOURCE_MANIFEST.json')))
    for ds in ['nq','hotpotqa']:
        process_runner.run(gate_prefix+[str(SOURCE/'check_selected_probe.py'),str(quality/('legacy_'+ds)),str(scorer),str(out/('legacy_'+ds+'_gate'))],
                           ds+'_probe_gate',out,env,1800)
    save(out/'GATES_COMPLETE.json',dict(status='PASS',at=time.time(),cases=12))
    deadline=time.time()+7*86400
    completed=[]
    for ds in ['nq','hotpotqa']:
        study=quality/('fresh_'+ds)
        while not (study/'COMPLETE.json').exists() or alive(old):
            if time.time()>deadline:raise RuntimeError('Finite dependency deadline exceeded')
            if not (study/'COMPLETE.json').exists() and not alive(settings['quality_owner']):
                raise RuntimeError('Quality producer stopped before required fresh-FP32 result completed')
            save(out/'STATUS.json',dict(phase='waiting_for_selected_fp32_quality_and_previous_cost_worker',dataset=ds,
                 quality_complete=(study/'COMPLETE.json').exists(),previous_cost_live=alive(old),at=time.time()))
            time.sleep(30)
        inputs=quality_input(study);value=inputs['protocol_aligned'][ds]
        assert value['precision']=='fresh_fp32'
        bindings=read(oldroot/'PLAN.json')['corpus_bindings'][ds]
        assert value['N']==bindings['documents'] and value['query_id_source']['sha256']==bindings['query_ids_sha256']
        input_path=out/(ds+'_INPUT_PLAN.json');save(input_path,inputs)
        process_runner.run(prefix+[str(SOURCE/'check_selected_probe.py'),str(study),str(scorer),str(out/(ds+'_fresh_gate'))],
                           ds+'_fresh_probe_gate',out,env,3600)
        text_manifest=oldroot/(ds+'_b1_export')/'EXPORT_COMPLETE.json'
        if not text_manifest.exists():text_manifest=None
        for bits in [1,2]:
            tag=f'{ds}_b{bits}_p{value["p"]}'
            export=out/(tag+'_export')
            cmd=prefix+[str(SOURCE/'export_courier_stores.py'),'--input-plan',str(input_path),'--dataset',ds,'--nbits',str(bits),
                '--corpus',str(process_runner.CORPORA/ds/'docs_ordered.jsonl'),'--corpus-sha256',bindings['corpus_sha256'],
                '--out',str(export),'--min-free-gib','100']
            if text_manifest:cmd+=['--reuse-text-manifest',str(text_manifest)]
            save(out/'STATUS.json',dict(phase='export_selected_configuration',case=tag,at=time.time()))
            process_runner.run(cmd,tag+'_export',out,env,7200)
            text_manifest=export/'EXPORT_COMPLETE.json';replay=out/(tag+'_replay')
            cmd=prefix+[str(SOURCE/'replay_courier_fresh.py'),'--manifest',str(text_manifest),'--out',str(replay),
                '--binary',settings['binary'],'--binary-sha256',settings['binary_sha256'],'--pir-source',settings['pir_source'],
                '--scorer',str(scorer),'--scorer-sha256',scorer_sha,'--cores','24,25,26,27']
            save(out/'STATUS.json',dict(phase='selected_configuration_two_pir_cpu_ce',case=tag,at=time.time()))
            process_runner.run(cmd,tag+'_replay',out,env,86400)
            assert read(replay/'COMPLETE.json')['queries']==3
            audit=out/(tag+'_VERIFIED.json')
            process_runner.run(prefix+[str(SOURCE/'verify_courier_replay.py'),'--manifest',str(text_manifest),'--replay',str(replay),
                '--pir-source',settings['pir_source'],'--out',str(audit)],tag+'_audit',out,env,3600)
            assert read(audit)['status']=='PASS'
            completed.append(dict(dataset=ds,bits=bits,p=value['p'],audit_sha256=sha(audit)))
            save(out/'RESULT_INDEX.json',completed)
    save(out/'COMPLETE.json',dict(status='PASS',completed=completed,at=time.time()))


if __name__=='__main__':
    try:main()
    except Exception as exc:
        out=Path(sys.argv[1])
        if out.exists():save(out/'FAILURE.json',dict(reason=str(exc),at=time.time()))
        raise
