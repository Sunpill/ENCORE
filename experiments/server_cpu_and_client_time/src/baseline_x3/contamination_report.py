"""Post-hoc contamination log for every timed unit: foreign load on the unit's socket over its timed
window(s) (max, mean, samples above 1.0 core), the foreign processes seen above 20% CPU, and whether any
of them ran on the unit's pinned CPUs or on their SMT siblings. Samples count for a window by overlap. Class: CLEAN (max <= 1.0 core),
MARGINAL (max <= 1.2 and no foreign thread on the pinned CPUs or siblings), else CONTAMINATED.
usage: contamination_report.py OUT.json"""
import json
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
    return out


def main():
    rows = [json.loads(l) for l in (R / 'watch/foreign_watch.jsonl').read_text().splitlines() if l.strip()]
    units = [json.loads(l) for l in (R / 'logs/units.jsonl').read_text().splitlines() if l.strip()]
    report = []
    for u in units:
        if u.get('event') != 'end':
            continue
        sock = u['socket']
        pinned = cpuset(u['cpus'])
        pinned |= {c + 64 for c in pinned if c < 64} | {c - 64 for c in pinned if c >= 64}
        # overlap rule: the sample at t covers [t - dt, t]; it counts for [a, b] iff t >= a and t - dt <= b
        s = [r for (a, b) in u['windows'] for r in rows if r['t'] >= a and r['t'] - r['dt'] <= b]
        v = [r[f'foreign_s{sock}'] for r in s]
        procs, on_pinned = {}, []
        for r in s:
            for p in r['foreign_gt20']:
                e = procs.setdefault(p['pid'], dict(pid=p['pid'], comm=p['comm'], cmd=p['cmd'][:140], max_cores=0, cpus=set()))
                e['max_cores'] = max(e['max_cores'], p['cores'])
                e['cpus'] |= set(p['cpus'])
                hit = pinned & set(p['cpus'])
                if hit:
                    on_pinned.append(dict(t=time.strftime('%H:%M:%S', time.localtime(r['t'])), pid=p['pid'], comm=p['comm'],
                                          cores=p['cores'], cpus=sorted(hit)))
        mx = max(v) if v else None
        cls = ('NO_SAMPLES' if not v else 'CLEAN' if mx <= 1.0 else
               'MARGINAL' if mx <= 1.2 and not on_pinned else 'CONTAMINATED')
        for e in procs.values():
            e['cpus'] = sorted(e['cpus'])
        report.append(dict(unit=u['unit'], kind=u['kind'], attempt=u['attempt'], cpus=u['cpus'], socket=sock,
                           t_start=time.strftime('%m-%d %H:%M:%S', time.localtime(u['windows'][0][0])),
                           t_end=time.strftime('%m-%d %H:%M:%S', time.localtime(u['windows'][-1][1])),
                           samples=len(v), foreign_max=mx, foreign_mean=(sum(v) / len(v)) if v else None,
                           samples_above_1=sum(1 for x in v if x > 1.0), cls=cls,
                           foreign_on_pinned_or_sibling=on_pinned[:30], n_on_pinned=len(on_pinned),
                           foreign_procs=sorted(procs.values(), key=lambda e: -e['max_cores'])[:12],
                           loadavg_max=max(float(r['loadavg'][0]) for r in s) if s else None))
    Path(sys.argv[1]).write_text(json.dumps(report, indent=1))
    for r in report:
        print('%-26s a%d %-12s s%d %s..%s n=%4d max=%s mean=%s >1:%3d pinned-hits=%3d %s' % (
            r['unit'], r['attempt'], r['cpus'][:12], r['socket'], r['t_start'], r['t_end'][6:], r['samples'],
            '%.2f' % r['foreign_max'] if r['foreign_max'] is not None else '-',
            '%.3f' % r['foreign_mean'] if r['foreign_mean'] is not None else '-',
            r['samples_above_1'], r['n_on_pinned'], r['cls']))


if __name__ == '__main__':
    main()
