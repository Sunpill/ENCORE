"""Progress of the exact-delivery PACMANN runs: driver alive or not, per-workload state and the comparison so far.
usage: status.py"""
import json
import re
import subprocess
import time
from pathlib import Path

J = Path('/encore/runs/pacmann_exact_1119')
NAMES = ['nq', 'hotpotqa', 'fever', 'climate-fever', 'dbpedia', 'msmarco', 'wiki6m', 'atomic', 'miracl']
log = (J / 'logs/driver.log').read_text().splitlines()
launch = max(i for i, l in enumerate(log) if 'launch pid' in l)
sid = re.search(r'launch pid (\d+)', log[launch]).group(1)
live = sum(s.strip() == sid for s in subprocess.run(['ps', '-e', '-o', 'sid='], capture_output=True, text=True).stdout.splitlines())
started = [m.group(1) for l in log[launch:] if (m := re.search(r'\] start (\S+)', l))]
waiting = not any('shape measurement finished' in l for l in log[launch:])
done = sum((J / 'out' / (n + '.ok')).exists() for n in NAMES)
print(f"{time.strftime('%F %T')}  session {sid}: {live} live processes, {done}/{len(NAMES)} workloads done"
      + ('  (waiting for the InsPIRe shape measurement)' if waiting and live else '') + ('  -> ALL DONE' if (J / 'out/ALL_DONE').exists() else ''))
for n in NAMES:
    if (J / 'out' / (n + '.ok')).exists():
        r = json.loads((J / 'out' / (n + '.json')).read_text())
        cells = ', '.join(f"s{x['seed']}: top10 {x['top10_list_differs']}, top32 set {x['top32_set_differs']}, top100 {x['top100_list_differs']} of {x['queries']}" for x in r['seeds'])
        print(f"  ok      {n:14s} inputs {r['regenerated_inputs']:9s} queries that differ from the private run -> {cells}")
    elif (J / 'out' / (n + '.fail')).exists():
        print(f'  FAIL    {n}')
    elif live and started and started[-1] == n:
        print(f'  running {n}')
    else:
        print(f'  -       {n}')
