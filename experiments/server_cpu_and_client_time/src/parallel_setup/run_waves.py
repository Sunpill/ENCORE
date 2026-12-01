"""Run a list of wave configurations one at a time (steps 2 and 3).

usage: run_waves.py PLAN.json OUTDIR
PLAN.json: [{"name", "stage", "k", "buckets", "reps", "mode", "distinct", "passes"}, ...]
rep 0 of every configuration is a discarded warmup when reps > 1.
A wave whose foreign (not this job) user-process CPU averaged more than 0.25 cores, or exceeded
1 core in any 5 s scan, during its timed window is kept on disk, marked contaminated, and re-run
(at most twice). A watchdog trip or a
parity failure stops the whole plan.
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import wave as W  # noqa: E402


def foreign_in_window(wave, t0, t1):
    rows = [f for f in wave['foreign'] if t0 <= f['t'] <= t1 + 5]
    if not rows:
        return dict(n=0, mean_user_cores=None, max_user_cores=None, mean_kernel_cores=None)
    return dict(n=len(rows), mean_user_cores=sum(r['foreign_user_cores'] for r in rows) / len(rows),
                max_user_cores=max(r['foreign_user_cores'] for r in rows),
                mean_kernel_cores=sum(r['kernel_thread_cores'] for r in rows) / len(rows),
                top=[t for r in rows for t in r['top'] if t['cores'] > 0.2][:10])


def settle(baseline_kib, status_path, name):
    t0 = time.time()
    while True:
        avail = W.meminfo_kib()['MemAvailable']
        if avail >= baseline_kib - (8 << 20) and time.time() - t0 >= 15:
            return avail
        if time.time() - t0 > 600:
            return avail
        status_path.write_text(json.dumps(dict(phase='settling', before=name, avail_gib=avail / 2**20, t=time.time())))
        time.sleep(5)


def main():
    plan, out = json.loads(Path(sys.argv[1]).read_text()), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    status = out / 'STATUS.json'
    summary_path = out / 'SUMMARY.jsonl'
    baseline = W.meminfo_kib()['MemAvailable']
    for cfg in plan:
        t = time.time()
        prepared = W.prepare(cfg['stage'], cfg['buckets'][:cfg['k']])
        prep_s = time.time() - t
        for rep in range(cfg['reps']):
            for attempt in range(3):
                name = f"{cfg['name']}_rep{rep}" + ('' if attempt == 0 else f'_retry{attempt}')
                settle(baseline, status, name)
                status.write_text(json.dumps(dict(phase='running', wave=name, t=time.time())))
                wave = W.run_wave(prepared, out / name, cfg['distinct'], cfg['passes'], cfg['mode'])
                if cfg['mode'] == 'setup':
                    window = (wave['t_first_launch'], max(j['t_ready_seen'] or 0 for j in wave['jobs']))
                else:
                    window = (wave['t_barrier'], max(j['client_exited'] or 0 for j in wave['jobs']))
                foreign = foreign_in_window(wave, *window)
                contaminated = foreign['mean_user_cores'] is not None and (
                    foreign['mean_user_cores'] > 0.25 or foreign['max_user_cores'] > 1.0)
                jobs = wave['jobs']
                line = dict(name=name, config=cfg['name'], rep=rep, warmup=(rep == 0 and cfg['reps'] > 1),
                            attempt=attempt, status=wave['status'], failure=wave['failure'],
                            watchdog=wave['watchdog'], contaminated=contaminated, foreign=foreign,
                            prepare_s=prep_s, stage=cfg['stage'], k=cfg['k'], mode=cfg['mode'],
                            window=window,
                            total_setup_s=[j['total_setup_s'] for j in jobs],
                            offline_s=[j['offline_s'] for j in jobs],
                            setup_cpu_s=[j['setup_cpu_s'] for j in jobs],
                            maxrss_kib=[(j['server_rusage'] or {}).get('maxrss_kib') for j in jobs],
                            ready_rss_kib=[j['ready_rss_kib'] for j in jobs],
                            wave_setup_wall_s=window[1] - window[0] if cfg['mode'] == 'setup' else None)
                with summary_path.open('a') as f:
                    f.write(json.dumps(line) + '\n')
                print(json.dumps({k: line[k] for k in ('name', 'status', 'failure', 'contaminated')}),
                      'setup', [round(x, 1) if x else x for x in line['total_setup_s']], flush=True)
                if wave['status'] != 'PASS':
                    status.write_text(json.dumps(dict(phase='STOPPED', wave=name, failure=wave['failure'],
                                                      watchdog=wave['watchdog'], t=time.time())))
                    return
                if not contaminated:
                    break
    status.write_text(json.dumps(dict(phase='COMPLETE', t=time.time())))
    print('COMPLETE', flush=True)


if __name__ == '__main__':
    main()
