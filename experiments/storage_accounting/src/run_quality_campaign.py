import json
import os
from pathlib import Path
import subprocess
import sys
import time


def save(path, value):
    temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(value,indent=2));temp.replace(path)


def main():
    source,root,encoder,gate = map(Path,sys.argv[1:5])
    root.mkdir(exist_ok=False)
    completed=[]
    sequence=[('fresh_fp32_gate','nq',gate/'nq','--encoded')]
    base=Path('/encore/runs/campaign_0915/quality/protocol_aligned/datasets')
    sequence += [('legacy_'+ds,ds,base/ds/'prepared','--prepared') for ds in ['nq','hotpotqa']]
    sequence += [('fresh_'+ds,ds,encoder/ds,'--encoded') for ds in ['nq','hotpotqa','msmarco','fever','climate-fever','dbpedia']]
    save(root/'PLAN.json',dict(sequence=[list(map(str,x)) for x in sequence],source=str(source),scope='Finite A1/A2 experiment chain, not a recurring monitor. Fresh full six datasets plus two inherited-input controls.'))
    for label,ds,inputs,kind in sequence:
        start=time.time()
        if kind=='--encoded':
            save(root/'STATUS.json',dict(phase='waiting_for_encoding',dataset=ds,dependency=str(inputs/'COMPLETE.json'),completed=completed,at=time.time()))
            while not (inputs/'COMPLETE.json').exists():
                assert time.time()-start<7*86400,'Finite 7-day dependency deadline exceeded'
                assert not (encoder/(ds+'_FAILURE.json')).exists(),'Encoding failed; see preserved log'
                time.sleep(15)
        cmd=['taskset','-c','40-43',sys.executable,'-u',str(source/'run_study.py'),ds,str(root/label),kind,str(inputs)]
        with (root/(label+'.log')).open('w') as log:
            p=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT)
            save(root/'STATUS.json',dict(phase=label,pid=os.getpid(),child_pid=p.pid,completed=completed,at=time.time()))
            code=p.wait()
        if code:
            save(root/'FAILURE.json',dict(phase=label,exit_code=code,at=time.time()))
            raise RuntimeError(label)
        proof=json.loads((root/label/'COMPLETE.json').read_text())
        assert proof['status']=='PASS'
        completed.append(dict(label=label,proof=proof))
    save(root/'COMPLETE.json',dict(status='PASS',completed=completed,at=time.time()))
    save(root/'STATUS.json',dict(phase='complete',at=time.time()))


if __name__=='__main__':
    main()
