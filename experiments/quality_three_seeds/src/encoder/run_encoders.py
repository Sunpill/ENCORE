from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from encode_fp32 import save, sha


def main():
    root = Path(sys.argv[1])
    source = Path(__file__).resolve().parent
    plan = {'3': ['nq','msmarco','climate-fever'], '5': ['hotpotqa','fever','dbpedia']}
    save(root/'PLAN.json', dict(lanes=plan, source_sha256=sha(source/'encode_fp32.py'), scope='Full fresh FP32 inference; no FP16 upcast'))

    def lane(gpu, datasets):
        cpu = '32-35' if gpu=='3' else '36-39'
        for dataset in datasets:
            command = ['taskset','-c',cpu,sys.executable,'-u',str(source/'encode_fp32.py'),dataset,str(root/dataset)]
            env = dict(os.environ,CUDA_VISIBLE_DEVICES=gpu,OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',MKL_NUM_THREADS='4',
                       TOKENIZERS_PARALLELISM='false',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1')
            with (root/f'{dataset}.log').open('w') as log:
                p = subprocess.Popen(command, env=env, stdout=log,stderr=subprocess.STDOUT)
                save(root/f'lane{gpu}_STATUS.json',dict(phase='encoding',dataset=dataset,pid=p.pid,started=time.time()))
                code = p.wait()
            if code:
                save(root/f'{dataset}_FAILURE.json', dict(exit_code=code,command=command,at=time.time()))
                raise RuntimeError(f'{dataset}: encoder exit {code}')
            proof = json.loads((root/dataset/'COMPLETE.json').read_text())
            assert proof['status']=='PASS' and proof['N']==proof['full_N'] and not proof['gate']
        return datasets

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(lane,gpu,datasets) for gpu,datasets in plan.items()]
        completed = [f.result() for f in futures]
    save(root/'COMPLETE.json',dict(status='PASS',datasets=completed,finished=time.time()))


if __name__ == '__main__':
    main()
