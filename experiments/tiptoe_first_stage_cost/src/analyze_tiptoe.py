"""Tiptoe core-count scaling: per phase, per step, wall and whole-process CPU over the measured
queries; score parity with the 20260924 8-core run; contamination from logs/units.jsonl.
usage: analyze_tiptoe.py OUT.json"""
import bisect
import json
import statistics as st
import sys
from pathlib import Path

R = Path('/encore/runs/baseline_x3_0927')
RUN = R / 'tiptoe/run1'
REF = Path('/encore/runs/baseline_cpu_0924/results/tiptoe192/queries.jsonl')
STEPS = [('client_token_prepare', 'client', 'query-independent'),
         ('server_hint_token', 'server', 'query-independent'),
         ('client_token_apply', 'client', 'query-independent'),
         ('client_query', 'client', 'online'),
         ('server_ranking', 'server', 'online'),
         ('client_recover_rank', 'client', 'online')]


def summ(v):
    return dict(mean=st.mean(v), median=st.median(v), min=min(v), max=max(v), n=len(v))


def quiet_flags(meas, cpus, rows, ts):
    # per-query quiet gate: every watcher sample overlapping the query shows foreign load on the phase's
    # socket <= 1.0 core and no foreign process above 20% on the phase's CPUs or their SMT siblings
    pinned = set(cpus) | {c + 64 for c in cpus if c < 64} | {c - 64 for c in cpus if c >= 64}
    sock = 0 if min(cpus) < 32 or 64 <= min(cpus) < 96 else 1
    out = []
    for r in meas:
        a = r['t_start']
        b = a + sum(r[f'wall_{s}_s'] for s, _, _ in STEPS)
        j0 = bisect.bisect_left(ts, a - 1.0)
        ok, n = True, 0
        for w in rows[j0:]:
            if w['t'] - w['dt'] > b + 1.0:
                break
            if w['t'] < a:
                continue
            n += 1
            if w[f'foreign_s{sock}'] > 1.0 or any(pinned & set(p['cpus']) for p in w['foreign_gt20']):
                ok = False
        out.append(ok and n > 0)
    return out


def main():
    wrows = [json.loads(l) for l in (R / 'watch/foreign_watch.jsonl').read_text().splitlines() if l.strip()]
    ts = [w['t'] for w in wrows]
    ref = {}
    for line in REF.read_text().splitlines():
        r = json.loads(line)
        ref[r['query_index']] = r['scores']
    units = [json.loads(l) for l in (R / 'logs/units.jsonl').read_text().splitlines() if l.strip()]
    ends = {u['result']['index']: u for u in units if u.get('event') == 'end' and u['kind'] == 'tiptoe'}
    phases = []
    for p in sorted(RUN.glob('phase_*.jsonl')):
        n = int(p.stem.split('_')[1])
        rows = [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
        meas = [r for r in rows if not r['warmup']]
        if not meas or not (RUN / f'done_{n:03d}.json').exists():
            continue
        done = json.loads((RUN / f'done_{n:03d}.json').read_text())
        u = ends.get(n, {})
        ph = dict(index=n, name=done['cmd']['name'], cpus=done['cmd']['cpus'], ncpus=len(done['cmd']['cpus']),
                  gomaxprocs=done['cmd']['gomaxprocs'], measured=len(meas),
                  masks_ok=done['all_threads_on_cpus_throughout'] and all(r['all_threads_on_cpus'] for r in rows),
                  threads_end=done['threads_end'],
                  scores_equal_20260924=all(r['scores'] == ref[r['query_index']] for r in rows),
                  verified=all(r['decrypted_scores_verified'] for r in rows),
                  contamination=u.get('contamination'), steps={})
        q = quiet_flags(meas, done['cmd']['cpus'], wrows, ts)
        qm = [r for r, f in zip(meas, q) if f]
        ph['quiet_queries'] = len(qm)
        ph['quiet_steps'] = {}
        for s, party, kind in STEPS:
            ph['steps'][s] = dict(party=party, kind=kind, wall_s=summ([r[f'wall_{s}_s'] for r in meas]),
                                  cpu_s=summ([r[f'cpu_{s}_s'] for r in meas]))
            if qm:
                ph['quiet_steps'][s] = dict(wall_s=summ([r[f'wall_{s}_s'] for r in qm]),
                                            cpu_s=summ([r[f'cpu_{s}_s'] for r in qm]))
        for part, sel in (('server_query_independent', ['server_hint_token']),
                          ('client_query_independent', ['client_token_prepare', 'client_token_apply']),
                          ('server_online', ['server_ranking']),
                          ('client_online', ['client_query', 'client_recover_rank'])):
            ph[part] = dict(wall_s=summ([sum(r[f'wall_{s}_s'] for s in sel) for r in meas]),
                            cpu_s=summ([sum(r[f'cpu_{s}_s'] for s in sel) for r in meas]))
        phases.append(ph)
    Path(sys.argv[1]).write_text(json.dumps(phases, indent=1))
    print('%-14s %4s | %-22s | %-22s | %-22s | %-22s | %s' % ('phase', 'cpus', 'srv token wall/cpu', 'srv rank wall/cpu',
          'cli pre-query wall/cpu', 'cli online wall/cpu', 'checks'))
    for ph in phases:
        g = lambda k: ph[k]
        c = ph['contamination'] or {}
        print('%-14s %4d | %8.3f / %8.3f   | %8.4f / %8.4f   | %8.3f / %8.3f   | %8.4f / %8.4f   | masks %s parity %s foreign max %.2f %s' % (
            ph['name'], ph['ncpus'],
            ph['steps']['server_hint_token']['wall_s']['mean'], ph['steps']['server_hint_token']['cpu_s']['mean'],
            ph['steps']['server_ranking']['wall_s']['mean'], ph['steps']['server_ranking']['cpu_s']['mean'],
            g('client_query_independent')['wall_s']['mean'], g('client_query_independent')['cpu_s']['mean'],
            g('client_online')['wall_s']['mean'], g('client_online')['cpu_s']['mean'],
            ph['masks_ok'], ph['scores_equal_20260924'], c.get('max', float('nan')),
            'CLEAN' if c.get('clean') else 'CONTAMINATED'))
        if ph['quiet_steps']:
            qs = ph['quiet_steps']
            print('    quiet %2d/%d: srv token %.3f / %.3f  srv rank %.4f / %.4f' % (
                ph['quiet_queries'], ph['measured'], qs['server_hint_token']['wall_s']['mean'],
                qs['server_hint_token']['cpu_s']['mean'], qs['server_ranking']['wall_s']['mean'],
                qs['server_ranking']['cpu_s']['mean']))
        else:
            print('    quiet  0/%d' % ph['measured'])


if __name__ == '__main__':
    main()
