"""Serial runner for the timed units of baseline_x3_0927, behind the quiet gate.

Units are JSON files queue/NNN_name.json, processed once each, one at a time. A unit lists one or
more placements (cpus, socket); placements after the first become eligible only after the unit has
waited FALLBACK_S. A placement may start only if every watcher sample of the last GATE_WINDOW s shows
foreign load on its socket below START_MAX cores. After the unit, every watcher sample inside its
timed window(s) is checked: the unit is clean iff foreign load on its socket stayed <= CLEAN_MAX
cores in every sample. A contaminated unit is kept, logged, and re-queued as a new attempt (up to
'retries' times). The runner exits when queue/STOP exists and nothing is pending.
v3: a unit that has waited max_wait_s (per unit, default DEFAULT_MAX_WAIT) without its gate opening is
started anyway on its first placement and logged forced=true; its timing is then judged post hoc like any
other (so that the quality runs finish and contaminated timing is reported if the machine never gets quiet).
usage: runner.py"""
import json
import shutil
import subprocess
import time
from pathlib import Path

R = Path('/encore/runs/baseline_x3_0927')
WATCH = R / 'watch/foreign_watch.jsonl'
Q = R / 'queue'
LOG = R / 'logs/units.jsonl'
START_MAX, CLEAN_MAX, GATE_WINDOW, FALLBACK_S = 0.5, 1.0, 30, 900
DEFAULT_MAX_WAIT = 3600
DISK_FLOOR = 15 << 30   # v2: my own writes are < 3 GiB; the shared disk is being filled by other sessions
OLD = '/encore/runs/followup_0917/baselines'
PAC_BIN = str(R / 'bin/pacmann_fixed')
PAC_IN = {192: '/encore/runs/pacmann_pca192_0923/inputs',
          768: '/encore/runs/efficient_followup_0917/baselines_v3/inputs'}
PY = '/encore/base/micromamba/envs/encbench/bin/python'


def log(rec):
    rec['t_log'] = time.time()
    with LOG.open('a') as f:
        f.write(json.dumps(rec) + '\n')


def samples(t0, t1):
    out = []
    with WATCH.open() as f:
        for line in f:
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if t0 <= r['t'] <= t1:
                out.append(r)
    return out


def gate_ok(sock):
    now = time.time()
    s = samples(now - GATE_WINDOW, now + 1)
    return len(s) >= GATE_WINDOW // 3 and max(r[f'foreign_s{sock}'] for r in s) < START_MAX


def contamination(sock, windows):
    s = [r for (a, b) in windows for r in samples(a, b)]
    if not s:
        return dict(n=0, clean=False, why='no watcher samples')
    v = [r[f'foreign_s{sock}'] for r in s]
    over = [dict(t=r['t'], foreign=r[f'foreign_s{sock}'], procs=r['foreign_gt20']) for r in s
            if r[f'foreign_s{sock}'] > CLEAN_MAX]
    return dict(n=len(s), max=max(v), mean=sum(v) / len(v), clean=not over, over=over[:20],
                loadavg_max=max(float(r['loadavg'][0]) for r in s))


def run_pacmann(u, cpus, attempt):
    o = R / 'pacmann/runs' / f"{u['name']}_a{attempt}"
    o.mkdir(parents=True, exist_ok=False)
    inp = PAC_IN[u['dim']]
    cmd = ['/usr/bin/time', '-v', '-o', str(o / 'time_v.txt'), 'env', 'GOMAXPROCS=8', 'OMP_NUM_THREADS=8',
           'OPENBLAS_NUM_THREADS=8', 'MKL_NUM_THREADS=8', f'PACMANN_DIAG_REPORT={o}/diag.json',
           f'PACMANN_CPU_REPORT={o}/cpu_report.json', f'LD_LIBRARY_PATH={OLD}/prefix/lib:{OLD}/prefix/lib64',
           'CUDA_VISIBLE_DEVICES=', 'taskset', '-c', cpus, PAC_BIN, '-n', '2681468', '-d', str(u['dim']),
           '-m', '32', '-k', '100', '-q', '400', '-input', f'{inp}/pacmann_documents.fvecs',
           '-query', f'{inp}/pacmann_queries.fvecs', '-output', str(o / 'rankings.txt'),
           '-report', str(o / 'cost_report.txt'), '-step', '20', '-parallel', '3', '-rtt', '0',
           '-seed', str(u['seed'])]
    (o / 'COMMAND.json').write_text(json.dumps(dict(cmd=cmd, cpus=cpus), indent=1))
    t0 = time.time()
    with (o / 'run.log').open('x') as f:
        code = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT).returncode
    t1 = time.time()
    return dict(out=str(o), exit=code, windows=[(t0, t1)])


def run_tiptoe(u, cpus, attempt):
    ctrl, out = Path(u['ctrl']), Path(u['out'])
    n = len(list(ctrl.glob('cmd_*.json')))
    cmd = dict(name=f"{u['name']}_a{attempt}", cpus=u['cpus'], gomaxprocs=u['gomaxprocs'],
               warmup=u['warmup'], queries=u['queries'], exit=False)
    tmp = ctrl / f'cmd_{n:03d}.json.tmp'
    tmp.write_text(json.dumps(cmd))
    tmp.rename(ctrl / f'cmd_{n:03d}.json')
    done = out / f'done_{n:03d}.json'
    t0 = time.time()
    while not done.exists():
        if time.time() - t0 > u.get('timeout_s', 3600):
            return dict(out=str(out), exit='TIMEOUT', index=n, windows=[(t0, time.time())])
        time.sleep(1)
    time.sleep(0.5)
    d = json.loads(done.read_text())
    ack = json.loads((out / f'ack_{n:03d}.json').read_text())
    return dict(out=str(out), exit=0 if d['all_threads_on_cpus_throughout'] and ack['all_threads_on_cpus'] else 'MASK',
                index=n, windows=[(ack['t'], d['t_end'])])


def run_courier(u, cpus, attempt):
    o = R / 'courier/runs' / f"{u['stage']}_a{attempt}"
    o.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with (R / 'courier/runs' / f"{u['stage']}_a{attempt}.log").open('x') as f:
        code = subprocess.run([PY, '-u', str(R / 'courier/src/pre_batch.py'), u['stage'], str(o)],
                              stdout=f, stderr=subprocess.STDOUT,
                              env=dict(__import__('os').environ, PYTHONDONTWRITEBYTECODE='1')).returncode
    t1 = time.time()
    windows, per_round = [(t0, t1)], []
    b = o / 'BATCH.json'
    if b.exists():
        rounds = json.loads(b.read_text())['rounds']
        windows = []
        for r in rounds:
            w = [(r['t_pre_start'], r['t_gen_end']), (r['t_dec_start'], r['t_dec_end'])]
            per_round.append(dict(round=r['round'], mode=r['mode'], threads=r['threads'],
                                  **contamination(0, w)))
            windows += w
    return dict(out=str(o), exit=code, windows=windows, per_round=per_round)


RUNNERS = dict(pacmann=run_pacmann, tiptoe=run_tiptoe, courier=run_courier)


def main():
    Q.mkdir(exist_ok=True)
    first_seen = {}
    while True:
        done = {json.loads(l)['unit'] for l in LOG.read_text().splitlines()
                if l.strip() and json.loads(l).get('event') == 'end'} if LOG.exists() else set()
        pending = [p for p in sorted(Q.glob('*.json')) if p.stem not in done]
        if not pending:
            if (Q / 'STOP').exists():
                log(dict(event='runner_exit'))
                return
            time.sleep(5)
            continue
        if shutil.disk_usage('/encore').free < DISK_FLOOR:
            log(dict(event='disk_floor', free=shutil.disk_usage('/encore').free))
            time.sleep(60)
            continue
        chosen = None
        for p in pending:
            u = json.loads(p.read_text())
            first_seen.setdefault(p.stem, time.time())
            waited = time.time() - first_seen[p.stem]
            for k, (cpus, sock) in enumerate(u['placements']):
                if k > 0 and waited < FALLBACK_S:
                    break
                if gate_ok(sock):
                    chosen = (p, u, cpus, sock)
                    break
            if chosen:
                break
            if u.get('strict_order', False):
                break
        forced = False
        if not chosen:
            for p in pending:
                u = json.loads(p.read_text())
                if time.time() - first_seen[p.stem] >= u.get('max_wait_s', DEFAULT_MAX_WAIT):
                    cpus, sock = u['placements'][0]
                    chosen, forced = (p, u, cpus, sock), True
                    break
        if not chosen:
            time.sleep(10)
            continue
        p, u, cpus, sock = chosen
        attempt = u.get('attempt', 1)
        log(dict(event='start', unit=p.stem, kind=u['kind'], cpus=cpus, socket=sock, attempt=attempt,
                 waited_s=time.time() - first_seen[p.stem], forced=forced))
        res = RUNNERS[u['kind']](u, cpus, attempt)
        cont = contamination(sock, res['windows'])
        if u['kind'] == 'courier' and res.get('per_round'):
            meas = [r for r in res['per_round'] if r['round'] >= 4]
            clean_pre = {t: sum(1 for r in meas if r['mode'] == 'pre' and r['threads'] == t and r['clean'])
                         for t in (1, 4)}
            cont['clean'] = all(v >= 2 for v in clean_pre.values())
            cont['clean_pre_rounds'] = clean_pre
        log(dict(event='end', unit=p.stem, kind=u['kind'], cpus=cpus, socket=sock, attempt=attempt, forced=forced,
                 result={k: v for k, v in res.items() if k != 'windows'}, windows=res['windows'],
                 contamination=cont))
        if not cont['clean'] and attempt <= u.get('retries', 2):
            # re-measure later: the new attempt goes to the end of the queue
            u2 = dict(u, attempt=attempt + 1)
            base = p.stem.split('__', 1)[1] if p.stem.startswith('z') else p.stem
            (Q / f"z{attempt + 1}__{base}.json").write_text(json.dumps(u2))


if __name__ == '__main__':
    main()
