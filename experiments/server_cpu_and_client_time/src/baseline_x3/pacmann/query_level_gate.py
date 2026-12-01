"""Quiet gate at the granularity of one search (and one epoch refresh) for the Pacmann runs.
Each search's [start, end] is reconstructed from the run log anchor 'Processing query 0' (1 s resolution)
plus the cumulative measured per-search wall and refresh wall (cpu_report.json); the anchors at queries
100/200/300 give the reconstruction error. A search is quiet iff every watcher sample overlapping it
shows foreign load on the run's socket <= 1.0 core and no foreign process above 20% on the pinned CPUs
or their SMT siblings. Reports means over quiet searches next to means over all searches.
usage: query_level_gate.py OUT.json"""
import bisect
import json
import re
import statistics as st
import sys
import time
from pathlib import Path

R = Path('/encore/runs/baseline_x3_0927')


def cpuset(s):
    out = set()
    for part in str(s).split(','):
        if '-' in part:
            a, b = part.split('-')
            out |= set(range(int(a), int(b) + 1))
        elif part.strip():
            out.add(int(part))
    return out | {c + 64 for c in out if c < 64} | {c - 64 for c in out if c >= 64}


def stamp(line):
    m = re.match(r'(\d{4}/\d\d/\d\d \d\d:\d\d:\d\d)', line)
    return time.mktime(time.strptime(m.group(1), '%Y/%m/%d %H:%M:%S'))


def main():
    rows = [json.loads(l) for l in (R / 'watch/foreign_watch.jsonl').read_text().splitlines() if l.strip()]
    ts = [r['t'] for r in rows]
    out = []
    for o in sorted((R / 'pacmann/runs').iterdir()):
        if not (o / 'cpu_report.json').exists():
            continue
        cpu = json.loads((o / 'cpu_report.json').read_text())
        cmd = json.loads((o / 'COMMAND.json').read_text())
        pinned = cpuset(cmd['cpus'])
        sock = 0 if min(cpuset(cmd['cpus'])) < 32 or 64 <= min(cpuset(cmd['cpus'])) < 96 else 1
        anchors = {}
        for line in (o / 'run.log').read_text().splitlines():
            m = re.search(r'Processing query (\d+)$', line)
            if m:
                anchors[int(m.group(1))] = stamp(line)
        ev = {int(e['after_query']): e['wall_s'] for e in cpu['maintenance_events']}
        t = anchors[0]
        spans, err = [], []
        for r in cpu['per_query']:
            i = int(r['query_index'])
            if i in anchors and i > 0:
                err.append(t - anchors[i])
            spans.append((t, t + r['wall_s']))
            t += r['wall_s'] + ev.get(i, 0.0)
        quiet = []
        for (a, b) in spans:
            j0 = bisect.bisect_left(ts, a - 1.0)
            ok, n = True, 0
            for r in rows[j0:]:
                if r['t'] - r['dt'] > b + 1.0:
                    break
                if r['t'] < a:
                    continue
                n += 1
                if r[f'foreign_s{sock}'] > 1.0 or any(pinned & set(p['cpus']) for p in r['foreign_gt20']):
                    ok = False
            quiet.append(ok and n > 0)
        pq = cpu['per_query']
        sel = [r for r, q in zip(pq, quiet) if q]

        def m(v, k):
            return st.mean(x[k] for x in v) if v else None
        rec = dict(run=o.name, socket=sock, cpus=cmd['cpus'], searches=len(pq), quiet_searches=len(sel),
                   anchor_error_s=err,
                   all=dict(wall_s=m(pq, 'wall_s'), server_cpu_s=m(pq, 'cpu_server_s'), client_cpu_s=m(pq, 'cpu_client_s')),
                   quiet=dict(wall_s=m(sel, 'wall_s'), server_cpu_s=m(sel, 'cpu_server_s'), client_cpu_s=m(sel, 'cpu_client_s')))
        out.append(rec)
        print('%-15s quiet %3d/%d  all: wall %.4f srv %.4f cli %.4f | quiet: %s | anchor err %s' % (
            o.name, len(sel), len(pq), rec['all']['wall_s'], rec['all']['server_cpu_s'], rec['all']['client_cpu_s'],
            ('wall %.4f srv %.4f cli %.4f' % (rec['quiet']['wall_s'], rec['quiet']['server_cpu_s'], rec['quiet']['client_cpu_s']))
            if sel else '-', ['%+.2f' % e for e in err]))
    Path(sys.argv[1]).write_text(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
