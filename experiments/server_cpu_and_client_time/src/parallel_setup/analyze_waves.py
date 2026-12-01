"""Aggregate step-2 (setup) and step-3 (online) waves. usage: analyze_waves.py OUTDIR [OUTDIR ...]"""
import json
import statistics as st
import sys
from pathlib import Path


def mmm(v):
    v = [x for x in v if x is not None]
    if not v:
        return None
    return dict(min=min(v), mean=st.mean(v), max=max(v), n=len(v),
                sd=st.pstdev(v) if len(v) > 1 else 0.0)


def interp(trace, t):
    if not trace:
        return None
    if t <= trace[0][0]:
        return trace[0][1]
    if t >= trace[-1][0]:
        return trace[-1][1]
    lo, hi = 0, len(trace) - 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if trace[mid][0] <= t:
            lo = mid
        else:
            hi = mid
    (t0, c0), (t1, c1) = trace[lo], trace[hi]
    return c0 if t1 == t0 else c0 + (c1 - c0) * (t - t0) / (t1 - t0)


def setup_rows(wave):
    rows = []
    mon = wave['monitor']
    for j in wave['jobs']:
        t0, t1 = j['t_launch'], j['t_ready_seen']
        freqs = []
        for s in mon:
            if t0 <= s['t'] <= t1:
                f = [x for x in s['jobs'].get(str(j['j']), s['jobs'].get(j['j'], {})).get('freq_khz', []) if x]
                f = [x for x in f if x > 1.0e6]          # cores that were running (idle cores sit at 0.8 GHz)
                if f:
                    freqs.append(sum(f) / len(f))
        numa = j['numa_at_ready'] or {}
        tot = sum(numa.values()) or None
        cpu = j['setup_cpu_s']
        wall = j['launch_to_ready_s']
        f_mean = st.mean(freqs) / 1e6 if freqs else None
        rows.append(dict(j=j['j'], bucket=j['bucket'], node=j['node'], total_setup_s=j['total_setup_s'],
                         offline_s=j['offline_s'], matrix_s=j['matrix_s'], context_s=j['server_context_s'],
                         launch_to_ready_s=wall, setup_cpu_s=cpu,
                         cores_used=(cpu / wall) if cpu and wall else None,
                         mean_freq_ghz=f_mean, gcycles=(cpu * f_mean) if cpu and f_mean else None,
                         maxrss_gib=(j['server_rusage'] or {}).get('maxrss_kib', 0) / 2**20,
                         ready_rss_gib=(j['ready_rss_kib'] or 0) / 2**20,
                         numa_local_fraction=(numa.get(str(j['node']), 0) / tot) if tot else None,
                         parity=(j['verify'] or {}).get('status')))
    return rows


def wave_level(wave, window):
    mon = [s for s in wave['monitor'] if window[0] <= s['t'] <= window[1]]
    tot_rss = [sum((e.get('server') or {}).get('rss_kib') or 0 for e in s['jobs'].values()) for s in mon]
    fr = [f for f in wave['foreign'] if window[0] <= f['t'] <= window[1] + 5]
    return dict(peak_concurrent_server_rss_gib=max(tot_rss) / 2**20 if tot_rss else None,
                min_mem_available_gib=min(s['mem_available_kib'] for s in mon) / 2**20 if mon else None,
                min_node_free_file_gib=[min(s['node_free_file_kib'][n] for s in mon) / 2**20 for n in (0, 1)] if mon else None,
                mean_machine_busy_cores=st.mean(s['machine_busy_cores'] for s in mon) if mon else None,
                mean_job_cores=st.mean(s['job_cores'] for s in mon) if mon else None,
                foreign_user_cores_mean=st.mean(f['foreign_user_cores'] for f in fr) if fr else None,
                foreign_user_cores_max=max(f['foreign_user_cores'] for f in fr) if fr else None,
                kernel_thread_cores_mean=st.mean(f['kernel_thread_cores'] for f in fr) if fr else None,
                foreign_top=[t for f in fr for t in f['top'] if t['cores'] > 0.3][:8])


def online_rows(wave, wave_dir):
    trace = {}
    tp = wave_dir / 'FAST_TRACE.json'
    if tp.exists():
        trace = {int(k): v for k, v in json.loads(tp.read_text()).items()}
    rows = []
    for j in wave['jobs']:
        folder = next(wave_dir.glob(f"job{j['j']:02d}_b*"))
        trials = j['verify']['trials']
        mt = [(folder / f"trial_{t['trial']}.recovered.bin").stat().st_mtime for t in trials]
        tr = trace.get(j['j'], [])
        for idx, t in enumerate(trials):
            start = j['t_client_launch'] if idx == 0 else mt[idx - 1]
            a, b = interp(tr, start), interp(tr, mt[idx])
            t['server_cpu_s'] = (b - a) / 1e9 if a is not None and b is not None else None
            t['interval_s'] = mt[idx] - start
            t['answer_s'] = (t['server_request_deserialize_s'] + t['server_evaluate_and_response_encode_s']
                             + t['server_response_write_s'])
        meas = [t for t in trials if not t['warmup']]
        rows.append(dict(j=j['j'], bucket=j['bucket'], node=j['node'], trials=meas, window=(mt[0], mt[-1]),
                         ready_rss_gib=(j['ready_rss_kib'] or 0) / 2**20,
                         total_setup_s=j['total_setup_s'], parity=j['verify']['status'],
                         whole_cpu_after_ready_s=((j['server_rusage']['utime_s'] + j['server_rusage']['stime_s'])
                                                  - j['setup_cpu_s']) if j['server_rusage'] and j['setup_cpu_s'] else None,
                         n_trials_incl_warmup=len(trials)))
    return rows


def main():
    report = {}
    for out in map(Path, sys.argv[1:]):
        summary = [json.loads(l) for l in (out / 'SUMMARY.jsonl').read_text().splitlines()]
        configs = {}
        for line in summary:
            configs.setdefault(line['config'], []).append(line)
        for name, lines in configs.items():
            usable = [l for l in lines if not l['warmup'] and l['status'] == 'PASS' and not l['contaminated']]
            excluded = [dict(name=l['name'], warmup=l['warmup'], status=l['status'], contaminated=l['contaminated'])
                        for l in lines if l not in usable]
            entry = dict(stage=lines[0]['stage'], k=lines[0]['k'], mode=lines[0]['mode'],
                         waves_used=[l['name'] for l in usable], waves_excluded=excluded)
            if lines[0]['mode'] == 'setup':
                jobs, waves = [], []
                for l in usable:
                    wave = json.loads((out / l['name'] / 'WAVE.json').read_text())
                    rows = setup_rows(wave)
                    jobs += rows
                    wl = wave_level(wave, l['window'])
                    wl.update(name=l['name'], wave_setup_wall_s=l['window'][1] - l['window'][0],
                              sum_maxrss_gib=sum(r['maxrss_gib'] for r in rows))
                    waves.append(wl)
                entry.update(
                    per_job={key: mmm([r[key] for r in jobs]) for key in
                             ('total_setup_s', 'offline_s', 'matrix_s', 'context_s', 'launch_to_ready_s',
                              'setup_cpu_s', 'cores_used', 'mean_freq_ghz', 'gcycles', 'maxrss_gib',
                              'ready_rss_gib', 'numa_local_fraction')},
                    job0={key: mmm([r[key] for r in jobs if r['j'] == 0]) for key in
                          ('total_setup_s', 'offline_s', 'setup_cpu_s', 'mean_freq_ghz', 'gcycles')},
                    parity_pass=sum(r['parity'] == 'PASS' for r in jobs), jobs_measured=len(jobs),
                    wave_setup_wall_s=mmm([w['wave_setup_wall_s'] for w in waves]),
                    peak_concurrent_server_rss_gib=mmm([w['peak_concurrent_server_rss_gib'] for w in waves]),
                    sum_of_job_peaks_gib=mmm([w['sum_maxrss_gib'] for w in waves]),
                    min_mem_available_gib=min(w['min_mem_available_gib'] for w in waves) if waves else None,
                    foreign_user_cores_max=max((w['foreign_user_cores_max'] or 0) for w in waves) if waves else None,
                    kernel_thread_cores_mean=mmm([w['kernel_thread_cores_mean'] for w in waves]),
                    waves=waves, jobs=jobs)
            else:
                allrows, waves = [], []
                for l in usable:
                    wave = json.loads((out / l['name'] / 'WAVE.json').read_text())
                    rows = online_rows(wave, out / l['name'])
                    allrows += rows
                    starts = [r['window'][0] for r in rows]
                    ends = [r['window'][1] for r in rows]
                    wl = wave_level(wave, (min(starts), max(ends)))
                    wl.update(name=l['name'], all_active_s=min(ends) - max(starts), union_s=max(ends) - min(starts))
                    waves.append(wl)
                trials = [t for r in allrows for t in r['trials']]
                per_bucket_mean = [st.mean(t['answer_s'] for t in r['trials']) for r in allrows]
                passes = {}
                for r in allrows:
                    n = len(r['trials'])
                    for p in range(3):
                        seg = r['trials'][p * n // 3:(p + 1) * n // 3]
                        passes.setdefault(p, []).append(st.mean(t['answer_s'] for t in seg))
                entry.update(
                    per_trial={key: mmm([t.get(key) for t in trials]) for key in
                               ('answer_s', 'server_evaluate_and_response_encode_s', 'server_request_deserialize_s',
                                'server_response_write_s', 'server_cpu_s', 'warm_single_bucket_wall_s', 'interval_s',
                                'client_query_generate_with_fresh_keys_s', 'client_decrypt_s')},
                    per_bucket_mean_answer_s=mmm(per_bucket_mean),
                    slowest_bucket_mean_answer_s=max(per_bucket_mean) if per_bucket_mean else None,
                    slowest_single_answer_s=max(t['answer_s'] for t in trials) if trials else None,
                    per_pass_mean_answer_s={p: mmm(v) for p, v in passes.items()},
                    whole_process_cpu_per_trial_s=mmm([r['whole_cpu_after_ready_s'] / r['n_trials_incl_warmup']
                                                       for r in allrows if r['whole_cpu_after_ready_s']]),
                    parity_pass=sum(r['parity'] == 'PASS' for r in allrows), buckets_measured=len(allrows),
                    trials_measured=len(trials), waves=waves,
                    setup_in_online_waves=mmm([r['total_setup_s'] for r in allrows]),
                    ready_rss_gib=mmm([r['ready_rss_gib'] for r in allrows]))
            report[f'{out.name}/{name}'] = entry
    for key, e in report.items():
        base = next((v for k2, v in report.items() if v['stage'] == e['stage'] and v['mode'] == e['mode']
                     and v['k'] == 1 and 'post' not in k2), None)
        if base is None:
            continue
        if e['mode'] == 'setup' and e.get('per_job') and base.get('per_job'):
            e['degradation_vs_k1'] = {m: e['per_job'][m]['mean'] / base['per_job'][m]['mean']
                                      for m in ('total_setup_s', 'offline_s', 'setup_cpu_s', 'gcycles', 'mean_freq_ghz')
                                      if e['per_job'].get(m) and base['per_job'].get(m)}
            e['degradation_job0_vs_k1'] = {m: e['job0'][m]['mean'] / base['job0'][m]['mean']
                                           for m in ('total_setup_s', 'offline_s', 'setup_cpu_s')
                                           if e['job0'].get(m) and base['job0'].get(m)}
        if e['mode'] == 'online' and e.get('per_trial') and base.get('per_trial'):
            e['degradation_vs_k1'] = {m: e['per_trial'][m]['mean'] / base['per_trial'][m]['mean']
                                      for m in ('answer_s', 'server_evaluate_and_response_encode_s', 'server_cpu_s')
                                      if e['per_trial'].get(m) and base['per_trial'].get(m)}
    out = Path(sys.argv[1]) / 'ANALYSIS.json'
    out.write_text(json.dumps(report, indent=1))
    for key, e in report.items():
        if e['mode'] == 'setup' and e.get('per_job'):
            pj = e['per_job']
            print(key, 'k', e['k'], 'setup', {m: round(pj['total_setup_s'][m], 2) for m in ('min', 'mean', 'max')},
                  'offline_mean', round(pj['offline_s']['mean'], 2), 'cpu', round(pj['setup_cpu_s']['mean'], 1),
                  'GHz', round(pj['mean_freq_ghz']['mean'], 3) if pj['mean_freq_ghz'] else None,
                  'wave', round(e['wave_setup_wall_s']['mean'], 1), 'peakGiB',
                  round(e['peak_concurrent_server_rss_gib']['max'], 1), 'deg', e.get('degradation_vs_k1'),
                  'parity', e['parity_pass'], '/', e['jobs_measured'])
        elif e.get('per_trial'):
            pt = e['per_trial']
            print(key, 'k', e['k'], 'answer', {m: round(pt['answer_s'][m], 4) for m in ('min', 'mean', 'max')},
                  'cpu', round(pt['server_cpu_s']['mean'], 4) if pt['server_cpu_s'] else None,
                  'slowest bucket', round(e['slowest_bucket_mean_answer_s'], 4), 'deg', e.get('degradation_vs_k1'),
                  'parity', e['parity_pass'], '/', e['buckets_measured'])


if __name__ == '__main__':
    main()
