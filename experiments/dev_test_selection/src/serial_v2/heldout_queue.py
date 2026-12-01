import json
import os
from pathlib import Path
import subprocess
import time

from common import save, sha

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
CLIMATE = BASE / 'quality_climate_gap_v2'
OUT = BASE / 'quality_new_queries_v2'
PY = '/encore/base/micromamba/envs/ce_eval/bin/python'


def main():
    OUT.mkdir(exist_ok=False)
    started = time.time()
    launch = json.loads((BASE / 'quality_climate_source_v2/LAUNCH.json').read_text())
    save(OUT / 'IDENTITY.json', dict(pid=os.getpid(), started=started, after_climate_launch=launch, datasets=['nq', 'hotpotqa', 'climate-fever'], cpus=[67], gpu=3, source_manifest_sha256=sha(HERE / 'source_manifest.json'), finite_queue=True, no_scheduled_automation=True))
    while not (CLIMATE / 'COMPLETE.json').exists():
        process = Path('/proc') / str(launch['pid']) / 'stat'
        assert process.exists() and int(process.read_text().split()[21]) == launch['start_ticks'], 'Climate prerequisite exited without a complete result'
        assert time.time() - started < 24*3600, 'Climate prerequisite timeout'
        save(OUT / 'STATUS.json', dict(phase='waiting_for_climate_to_release_resource_budget', updated=time.time()))
        time.sleep(15)
    assert json.loads((CLIMATE / 'COMPLETE.json').read_text())['status'] == 'PASS'
    for dataset in ['nq', 'hotpotqa', 'climate-fever']:
        with (OUT / (dataset + '.log')).open('w') as log:
            child = subprocess.Popen([PY, '-u', str(HERE / 'run_new_queries.py'), dataset, str(OUT / dataset)], stdout=log, stderr=subprocess.STDOUT)
            save(OUT / 'STATUS.json', dict(phase=dataset, child_pid=child.pid, updated=time.time()))
            code = child.wait()
        assert code == 0, (dataset, code)
        proof = json.loads((OUT / dataset / 'COMPLETE.json').read_text())
        assert proof['status'] == 'PASS'
    save(OUT / 'COMPLETE.json', dict(status='PASS', datasets=3, scope='Additional 200 development + 200 test queries per dataset; disjoint from fresh400 but not from historical canonical routing', finished=time.time()))


if __name__ == '__main__':
    main()
