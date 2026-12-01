"""Progress of the shape measurement: is the driver alive, which shapes are done / running / failed, and the measured
rows so far. usage: status.py"""
import json
import re
import subprocess
import time
from pathlib import Path

J = Path('/encore/runs/inspire_swap_1119')
plan = json.loads((J / 'src/SHAPES_PLAN.json').read_text())
log = (J / 'logs/driver.log').read_text().splitlines()
launch = max(i for i, l in enumerate(log) if 'launch pid' in l)
sid = re.search(r'launch pid (\d+)', log[launch]).group(1)
live = sum(s.strip() == sid for s in subprocess.run(['ps', '-e', '-o', 'sid='], capture_output=True, text=True).stdout.splitlines())
rows = {}
if (J / 'out/RESULTS.jsonl').exists():
    rows = {r['name']: r for r in map(json.loads, (J / 'out/RESULTS.jsonl').read_text().splitlines())}
started = [m.group(1) for l in log[launch:] if (m := re.search(r'\] start (\S+)', l))]
done = sum((J / 'out' / (p['name'] + '.ok')).exists() for p in plan)
print(f"{time.strftime('%F %T')}  session {sid}: {live} live processes, {done}/{len(plan)} shapes done"
      + ('  -> ALL DONE' if (J / 'out/ALL_DONE').exists() else ''))
for p in plan:
    name = p['name']
    if (J / 'out' / (name + '.ok')).exists() and name in rows:
        r = rows[name]
        print(f"  ok      {name:28s} {r['records_in_bucket']:8d} x {r['width']:7d} B  server {r['server_cpu_s']['mean']:8.4f} core-s/query"
              f"  client {r['client_cpu_s']['mean']:7.4f}  setup {r['server_setup_wall_s']:8.1f} s wall {r['server_setup_cpu_s']:9.1f} core-s"
              f"  up {r['request_bytes'] / 1024:7.1f} KiB  down {r['response_bytes'] / 1024:8.1f} KiB  rss {r['server_peak_rss_kb'] / 2**20:6.1f} GiB")
    elif (J / 'out' / (name + '.fail')).exists():
        print(f"  FAIL    {name}")
    elif live and started and started[-1] == name:
        t = [l for l in log if f'start {name}' in l][-1][1:20]
        print(f"  running {name:28s} since {t}")
    else:
        print(f"  -       {name}")
