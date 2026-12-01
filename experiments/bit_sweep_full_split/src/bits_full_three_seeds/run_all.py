"""Runs the bit-width sweep and full-split jobs for the three COURIER seeds on seven GPUs.

GPU workers are pinned by UUID (index 4 is broken, so CUDA ordinals after it may shift); CPU-only bit searches run
in their own pool. Every task leaves a .done marker, so a restart skips finished work.
usage: run_all.py
"""
import json
import os
import subprocess
import threading
import time
from pathlib import Path

J = Path('/encore/runs/bits_full_1029')
PY = '/encore/base/micromamba/envs/encbench/bin/python'
CE = '/encore/base/micromamba/envs/ce_eval/bin/python'
GPUS = ['GPU-c31444b5-df45-f5d6-341c-a3a2ba21c625', 'GPU-044b7ef2-7bca-5f9f-f195-1fe391e7c57b',
        'GPU-83e09a0c-9f4d-4c2c-e224-c56893d4796e', 'GPU-2e66e161-cfbb-9bba-06d6-f272f37dbc68',
        'GPU-5f7b28a5-501a-06c6-f0c2-8deef48d2abe', 'GPU-224a38c7-fbb9-b46a-e2a0-1ecc8926c528',
        'GPU-4ed2b07d-8b87-040c-7d41-069f56a7e760']
TAGS = [('pub_s1', 1), ('leg_s2', 2), ('leg_s3', 3)]
ORDER = ['msmarco', 'hotpotqa', 'fever', 'nq', 'climate-fever', 'dbpedia']
LOGS = J / 'logs'
LOGS.mkdir(exist_ok=True)
lock = threading.Lock()


def note(**kw):
    with lock, (LOGS / 'run_all.jsonl').open('a') as f:
        f.write(json.dumps(dict(time=time.strftime('%FT%T'), **kw)) + '\n')


def execute(name, command, env, cores):
    marker = J / 'work/markers' / (name + '.done')
    if marker.exists():
        return True
    marker.parent.mkdir(parents=True, exist_ok=True)
    note(event='start', task=name, cores=cores, gpu=env.get('CUDA_VISIBLE_DEVICES'))
    with (LOGS / (name + '.log')).open('w') as log:
        code = subprocess.call(['taskset', '-c', cores] + command, stdout=log, stderr=subprocess.STDOUT, env=env)
    note(event='end', task=name, code=code)
    if code == 0:
        marker.touch()
    return code == 0


cpu_tasks = [(f'bits_search__{ds}__{tag}', [PY, '-u', str(J / 'src/bits_search.py'), ds, tag, str(s)])
             for ds in ORDER for tag, s in TAGS]
gpu_tasks = [(f'full__{ds}__{tag}', ['bash', str(J / 'src/chain_full.sh'), ds, tag, str(s)])
             for ds in ORDER if ds != 'dbpedia' for tag, s in TAGS]
gpu_tasks += [(f'bits_score__{ds}', [CE, '-u', str(J / 'src/score_bits.py'), ds, 'bits', str(J / 'results/bits'),
                                     *[t for t, _ in TAGS]]) for ds in ORDER]
queue_lock = threading.Lock()


def take(queue):
    with queue_lock:
        for i, task in enumerate(queue):
            name = task[0]
            if name.startswith('bits_score__'):
                ds = name.split('__')[1]
                if not all((J / 'work/markers' / f'bits_search__{ds}__{t}.done').exists() for t, _ in TAGS):
                    continue
            return queue.pop(i)
        return None if not queue else 'wait'


def worker(queue, env, cores):
    while True:
        task = take(queue)
        if task is None:
            return
        if task == 'wait':
            time.sleep(30)
            continue
        execute(task[0], task[1], env, cores)


base = dict(os.environ, CUDA_DEVICE_ORDER='PCI_BUS_ID', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
            PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4', MKL_NUM_THREADS='4')
threads = []
for i, uuid in enumerate(GPUS):
    threads.append(threading.Thread(target=worker, args=(gpu_tasks, dict(base, CUDA_VISIBLE_DEVICES=uuid),
                                                         f'{8 * i}-{8 * i + 7}')))
for k in range(9):
    threads.append(threading.Thread(target=worker, args=(cpu_tasks, dict(base, CUDA_VISIBLE_DEVICES=''),
                                                         f'{64 + 4 * k}-{64 + 4 * k + 3}')))
note(event='launch', gpus=GPUS, pid=os.getpid())
for t in threads:
    t.start()
for t in threads:
    t.join()
(J / 'ALL_DONE.json').write_text(json.dumps(dict(finished=time.strftime('%FT%T'))))
note(event='all_done')
