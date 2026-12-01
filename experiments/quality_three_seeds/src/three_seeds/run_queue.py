"""Run a list of jobs on pinned CPU slots, at most one job per slot. Resumable through done markers.

QUEUE.json: {"slots": ["48-51", ...], "jobs": [{"name": ..., "done": path, "cmd": [...], "env": {...}}]}
A job whose done marker exists is skipped. Every launch and exit is appended to <queue>.events.jsonl.
usage: run_queue.py QUEUE.json LOGDIR
"""
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

FLOOR = 80 << 30


def main():
    queue_path, logs = Path(sys.argv[1]), Path(sys.argv[2])
    logs.mkdir(parents=True, exist_ok=True)
    queue = json.loads(queue_path.read_text())
    events = queue_path.with_suffix('.events.jsonl')
    pending = [j for j in queue['jobs'] if not Path(j['done']).exists()]
    free, running, failed = list(queue['slots']), {}, []

    def note(**record):
        with events.open('a') as f:
            f.write(json.dumps(dict(time=time.time(), **record)) + '\n')

    note(event='start', pid=os.getpid(), pending=[j['name'] for j in pending])
    while pending or running:
        while pending and free:
            if shutil.disk_usage(logs).free < FLOOR:
                note(event='disk_floor', free=shutil.disk_usage(logs).free)
                pending.clear()
                break
            job, slot = pending.pop(0), free.pop(0)
            log = (logs / (job['name'] + '.log')).open('a')
            env = dict(os.environ, **job.get('env', {}))
            proc = subprocess.Popen(['taskset', '-c', slot] + job['cmd'], stdout=log, stderr=subprocess.STDOUT,
                                    stdin=subprocess.DEVNULL, env=env)
            running[proc.pid] = (proc, job, slot, log, time.time())
            note(event='launch', name=job['name'], pid=proc.pid, slot=slot, cmd=job['cmd'])
        time.sleep(2)
        for pid in list(running):
            proc, job, slot, log, started = running[pid]
            code = proc.poll()
            if code is None:
                continue
            log.close()
            del running[pid]
            free.append(slot)
            ok = code == 0 and Path(job['done']).exists()
            note(event='exit', name=job['name'], pid=pid, slot=slot, code=code, done=ok, seconds=time.time() - started)
            if not ok:
                failed.append(job['name'])
    note(event='finished', failed=failed)
    queue_path.with_suffix('.finished.json').write_text(json.dumps(dict(failed=failed, finished=time.time())))


if __name__ == '__main__':
    main()
