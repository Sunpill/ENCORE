import json
import os
from pathlib import Path
import signal
import subprocess
import time

import psutil
from common import save, sha

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
OUT = BASE / 'quality_parallel_queries'
PY = '/encore/base/micromamba/envs/ce_eval/bin/python'


def active(record):
    p = Path('/proc') / str(record['pid']) / 'stat'
    if not p.exists():
        return False
    stat = p.read_text().rsplit(')', 1)[1].split()
    return int(stat[19]) == record['start_ticks'] and stat[0] != 'Z'


def own(pid, output, **extra):
    return dict(pid=pid, start_ticks=int(Path('/proc', str(pid), 'stat').read_text().rsplit(')', 1)[1].split()[19]), boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip(), output=str(output), **extra)


def main():
    OUT.mkdir(exist_ok=False)
    plan = json.loads((HERE / 'PARALLEL_PLAN.json').read_text())
    for name, expected in json.loads((HERE / 'source_manifest.json').read_text())['sha256'].items():
        assert sha(HERE / name) == expected, name
    old = BASE / 'quality_new_queries_v2'
    old_launch = json.loads((BASE / 'quality_heldout_source_v2/LAUNCH.json').read_text())
    old_status = json.loads((old / 'STATUS.json').read_text())
    assert old_status['phase'] == 'nq', 'Original queue advanced; inspect before adoption'
    assert active(old_launch)
    nq = own(old_status['child_pid'], old / 'nq', dataset='nq', adopted=True, cpu=67, gpu_uuid=plan['nq']['gpu_uuid'])
    assert active(nq)
    for name in ['ENCODER_GATE.json', 'CANDIDATE_GATE.json', 'prepared.done.json']:
        assert json.loads((old / 'nq/prepared' / name).read_text())['status'] == 'PASS'
    assert json.loads((old / 'nq/prepared/prepared.done.json').read_text())['query_manifest_sha256'] == sha(HERE / 'FROZEN_QUERY_SETS.json')
    save(OUT / 'nq_OWNER.json', nq)
    save(OUT / 'ADOPTION.json', dict(original_queue=old_launch, adopted=nq, action='Only the serial queue supervisor is terminated; its NQ dataset parent and active phase continue unchanged', time=time.time()))
    os.kill(old_launch['pid'], signal.SIGTERM)
    owners = {'nq': nq}
    processes = {}
    logs = []
    for dataset in ['hotpotqa', 'climate-fever']:
        spec = plan[dataset]
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=spec['gpu_uuid'], OMP_NUM_THREADS='1', OMP_THREAD_LIMIT='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', TOKENIZERS_PARALLELISM='false', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
        command = ['taskset', '-c', str(spec['cpu']), PY, '-u', str(HERE / 'run_new_queries.py'), dataset, str(OUT / dataset), '--cpu', str(spec['cpu']), '--gpu-uuid', spec['gpu_uuid']]
        log = (OUT / (dataset + '.log')).open('w');logs.append(log)
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=env, start_new_session=True)
        processes[dataset] = process
        owners[dataset] = own(process.pid, OUT / dataset, dataset=dataset, cpu=spec['cpu'], gpu_uuid=spec['gpu_uuid'], command=command)
        save(OUT / (dataset + '_OWNER.json'), owners[dataset])
    save(OUT / 'OWNERS.json', owners)
    save(OUT / 'STARTED.json', dict(pid=os.getpid(), at=time.time(), plan_sha256=sha(HERE / 'PARALLEL_PLAN.json'), source_manifest_sha256=sha(HERE / 'source_manifest.json'), max_combined_RSS_bytes=24 << 30))

    def stop_owned():
        for record in owners.values():
            if not active(record):
                continue
            process = psutil.Process(record['pid'])
            for child in reversed(process.children(recursive=True)):
                if child.is_running():
                    child.kill()
            process.kill()

    def interrupted(signum, frame):
        stop_owned()
        raise InterruptedError(signum)

    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    peak = 0
    deadline = time.time() + 72*3600
    states = {}
    while True:
        pids = set()
        any_active = False
        for dataset, owner in owners.items():
            running = active(owner)
            complete = Path(owner['output']) / 'COMPLETE.json'
            if complete.exists():
                assert json.loads(complete.read_text())['status'] == 'PASS'
            states[dataset] = dict(running=running, complete=complete.exists(), output=owner['output'])
            any_active |= running
            if running:
                try:
                    process = psutil.Process(owner['pid'])
                    pids.add(process.pid)
                    pids.update(child.pid for child in process.children(recursive=True))
                except psutil.NoSuchProcess:
                    pass
        rss = 0
        for pid in pids:
            try:
                rss += psutil.Process(pid).memory_info().rss
            except psutil.NoSuchProcess:
                pass
        peak = max(peak, rss)
        save(OUT / 'STATUS.json', dict(datasets=states, combined_RSS_bytes=rss, peak_combined_RSS_bytes=peak, updated=time.time()))
        if rss > (24 << 30) or time.time() > deadline:
            stop_owned()
            raise RuntimeError('Combined resource or finite deadline exceeded')
        if not any_active:
            break
        time.sleep(5)
    for process in processes.values():
        process.wait()
    for log in logs:
        log.close()
    save(OUT / 'COMPLETE.json', dict(status='PASS' if all(v['complete'] for v in states.values()) else 'NEEDS_REVIEW', datasets=states, peak_combined_RSS_bytes=peak, finished=time.time()))


if __name__ == '__main__':
    main()
