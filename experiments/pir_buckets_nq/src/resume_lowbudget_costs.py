import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
from warm_minimal import run_case, sha

ROOT = Path(__file__).resolve().parent
COMMON = Path('/encore/runs/pir_completion_0916')
OLD = Path('/encore/runs/followup_0917')
PY = '/encore/base/micromamba/envs/ce_eval/bin/python'


def main():
    out=ROOT/'lowbudget_costs';assert out.is_dir()
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='',PYTHONPATH=str(COMMON/'runtime'))
    cases=['nq_b2_p64_r32','nq_b2_p128_r32']
    def run(case,stage,cores):
        cmd=[PY,ROOT/'client_lowbudget.py','--stage',stage,'--out',out/case,'--case',case,
            '--cores',cores,'--repetitions','1','--query-indices','0,200,399']
        (out/'STATUS.json').write_text(json.dumps(dict(phase=f'{case}_{stage}',pid=os.getpid(),time=time.time())))
        with (out/f'{case}_{stage}.log').open('x') as f:
            subprocess.run(list(map(str,cmd)),env=env,stdout=f,stderr=subprocess.STDOUT,check=True,timeout=1800)
    for case in cases:
        inputs=json.loads((out/case/'INPUTS.json').read_text())
        assert inputs['script_sha256']==sha(ROOT/'client_lowbudget.py')
    deadline=time.monotonic()+5*3600
    (out/'STATUS.json').write_text(json.dumps(dict(phase='WAIT_BASELINES_AND_GATE_FOR_QUIET_TIMING',pid=os.getpid(),time=time.time())))
    while not ((ROOT/'baselines_v3/COMPLETE.json').exists() and (ROOT/'inspire_graph_gate_v3/COMPLETE.json').exists()):
        assert time.monotonic()<deadline, 'Timed queue prerequisite did not complete within five hours'
        time.sleep(10)
    for case in cases:run(case,'measure','28,29,30,31')
    sys.path.insert(0,str(COMMON/'source'))
    from run_inspire_nq_batch import build_directory
    manifest=COMMON/'inputs/saq_b2/EXPORT_COMPLETE.json'
    exported=json.loads(manifest.read_text())
    pre=OLD/'client_cost_v2/compile_preflight_v1/COMPLETE.json'
    proof=json.loads(pre.read_text());binary=Path(proof['binary'])
    assert proof['status']=='PASS' and sha(binary)==proof['binary_sha256']
    # Only three distinct public shapes: two cluster budgets and their shared R32 text stage.
    results=[]
    for stage,batch in [('cluster',64),('cluster',128),('text',32)]:
        store=exported['stores'][stage]
        buckets=(3*batch+1)//2
        directories=build_directory(store['records'],buckets)
        bucket=max(range(buckets),key=lambda i:len(directories[i]))
        ids=directories[bucket]
        data=np.memmap(store['path'],mode='r',dtype='u1',shape=(store['records'],store['record_bytes']))
        records=[bytes(data[int(i)]) for i in ids]
        limbs=(store['record_bytes']*8+14)//15
        target=max(2048,min(len(ids),math.isqrt(len(ids)*limbs-1)+1))
        dim0=1<<(target-1).bit_length()
        name=f'{stage}_{batch}'
        plan=dict(stage=stage,batch=batch,buckets=buckets,bucket=bucket,records=len(ids),width=store['record_bytes'],
            dim0=dim0,manifest_sha256=sha(manifest),source_store_sha256=store['sha256'],directory_sha256=__import__('hashlib').sha256(ids.tobytes()).hexdigest())
        (out/(name+'_PLAN.json')).write_text(json.dumps(plan,indent=2))
        (out/'STATUS.json').write_text(json.dumps(dict(phase=name,pid=os.getpid(),time=time.time())))
        result=run_case(binary,out/name,records,store['record_bytes'],dim0,distinct_count=3)
        results.append(dict(plan=plan,result=result))
        del records,data,directories
    (out/'COMPLETE.json').write_text(json.dumps(dict(status='PASS',finished=time.time(),pir=results,
        scope='Two NQ client configurations and three representative PIR shapes; three measured targets once, one excluded warmup. Not whole-search E2E. Baselines use same eight physical-core allocation; PIR client/server split four each.'),indent=2))


if __name__=='__main__':main()
