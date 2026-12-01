"""Arithmetic over the measured parts (every derived number carries its formula).
usage: derive.py  (reads the ANALYSIS files of this job directory, writes DERIVED.json)"""
import json
import math
from pathlib import Path

R = Path('/encore/runs/parallel_setup_0925')
NC, NT = 192, 48


def load(p):
    p = R / p
    return json.loads(p.read_text()) if p.exists() else {}


def main():
    waves = load('step2/ANALYSIS.json')
    out = dict(setup={}, online={}, state={}, client={})
    setup = {}
    for key, e in waves.items():
        if e['mode'] != 'setup' or 'post' in key or not e.get('per_job'):
            continue
        setup[(e['stage'], e['k'])] = e
    base = {st: setup.get((st, 1)) for st in ('cluster', 'text')}
    for (st, k), e in sorted(setup.items()):
        pj = e['per_job']
        t1 = base[st]['per_job']['total_setup_s']['mean']
        out['setup'][f'{st}_k{k}'] = dict(
            label='measured per job; throughput and degradation are arithmetic over measured means',
            per_job_total_setup_s=pj['total_setup_s'], per_job_offline_s=pj['offline_s'],
            per_job_cpu_core_s=pj['setup_cpu_s'], active_ghz=pj['mean_freq_ghz'],
            wave_wall_s=e['wave_setup_wall_s'], peak_concurrent_rss_gib=e['peak_concurrent_server_rss_gib'],
            per_job_peak_rss_gib=pj['maxrss_gib'], ready_rss_gib=pj['ready_rss_gib'],
            degradation=pj['total_setup_s']['mean'] / t1,
            cpu_growth=pj['setup_cpu_s']['mean'] / base[st]['per_job']['setup_cpu_s']['mean'],
            throughput_vs_one_job=k * t1 / pj['total_setup_s']['mean'],
            parity=f"{e['parity_pass']}/{e['jobs_measured']}")
    rebuild = {}
    for k in sorted({k for (_, k) in setup}):
        c, t = setup.get(('cluster', k)), setup.get(('text', k))
        row = dict(k=k)
        if c:
            row['cluster_waves'] = math.ceil(NC / k)
            row['cluster_s'] = row['cluster_waves'] * c['wave_setup_wall_s']['mean']
            row['cluster_packed_lower_s'] = NC * c['per_job']['total_setup_s']['mean'] / k
        if t:
            row['text_waves'] = math.ceil(NT / k)
            row['text_s'] = row['text_waves'] * t['wave_setup_wall_s']['mean']
            row['text_packed_lower_s'] = NT * t['per_job']['total_setup_s']['mean'] / k
        if c and t:
            row['rebuild_s'] = row['cluster_s'] + row['text_s']
            row['rebuild_h'] = row['rebuild_s'] / 3600
            row['formula'] = (f"ceil(192/{k}) x mean cluster wave wall + ceil(48/{k}) x mean text wave wall "
                              f"(waves of {k} concurrent jobs, measured wave walls)")
        rebuild[k] = row
    out['setup']['rebuild_on_this_machine'] = rebuild
    if base['cluster'] and base['text']:
        c1, t1 = base['cluster']['per_job']['total_setup_s'], base['text']['per_job']['total_setup_s']
        out['setup']['sequential_k1_s'] = dict(value=NC * c1['mean'] + NT * t1['mean'],
                                               formula='192 x mean cluster(k=1) + 48 x mean text(k=1)')
        out['setup']['one_worker_per_bucket_lower_bound_s'] = dict(
            uncontended=max(c1['max'], t1['max']),
            formula='slowest single measured bucket at k=1 (each worker alone on its own 4 cores)')
        top = max(k for (st, k) in setup if st == 'cluster')
        out['setup']['one_worker_per_bucket_at_k16_contention_s'] = dict(
            value=setup[('cluster', top)]['per_job']['total_setup_s']['max'],
            formula=f'slowest single measured cluster bucket at k={top} (16 workers share one such machine)')

    online = load('step3/ANALYSIS.json')
    on = {}
    for key, e in online.items():
        if e['mode'] == 'online' and e.get('per_trial'):
            on[(e['stage'], e['k'])] = e
    for (st, k), e in sorted(on.items()):
        pt = e['per_trial']
        out['online'][f'{st}_k{k}'] = dict(
            label='measured per answer (server deserialize + evaluate/encode + write)',
            answer_s=pt['answer_s'], eval_s=pt['server_evaluate_and_response_encode_s'],
            server_cpu_s=pt['server_cpu_s'], slowest_bucket_mean_s=e['slowest_bucket_mean_answer_s'],
            slowest_single_answer_s=e['slowest_single_answer_s'], degradation=e.get('degradation_vs_k1'),
            parity=f"{e['parity_pass']}/{e['buckets_measured']}", trials=e['trials_measured'])
    search = {}
    for k in sorted({k for (_, k) in on}):
        c, t = on.get(('cluster', k)), on.get(('text', k))
        if not (c and t):
            continue
        search[k] = dict(
            this_machine_k_slots_s=math.ceil(NC / k) * c['per_trial']['answer_s']['mean']
            + math.ceil(NT / k) * t['per_trial']['answer_s']['mean'],
            this_machine_formula=f'ceil(192/{k}) x mean cluster answer(k={k}) + ceil(48/{k}) x mean text answer(k={k}); '
                                 'requires all 240 preprocessed buckets resident at once',
            fully_parallel_lower_bound_s=c['slowest_single_answer_s'] + t['slowest_single_answer_s'],
            fully_parallel_formula=f'slowest cluster answer + slowest text answer measured at k={k} '
                                   '(stage 1 and stage 2 are sequential; 240 workers)',
            fully_parallel_mean_based_s=c['slowest_bucket_mean_answer_s'] + t['slowest_bucket_mean_answer_s'])
    if 1 in search:
        c1, t1 = on[('cluster', 1)], on[('text', 1)]
        search['sequential_k1'] = dict(value=NC * c1['per_trial']['answer_s']['mean'] + NT * t1['per_trial']['answer_s']['mean'],
                                       formula='192 x mean cluster answer(k=1) + 48 x mean text answer(k=1)')
    out['online']['per_search'] = search

    probe = load('step4/memprobe/MEMPROBE_ALL.json')
    if probe:
        per = {r['stage']: r for r in probe}
        c, t = per['cluster']['memprobe'], per['text']['memprobe']
        sc, stt = c['structural_bytes']['total'], t['structural_bytes']['total']
        out['state'] = dict(
            per_bucket_structural_bytes=dict(cluster=sc, text=stt),
            per_bucket_structural_gib=dict(cluster=sc / 2**30, text=stt / 2**30),
            total_240_structural_gib=(NC * sc + NT * stt) / 2**30,
            formula='192 x cluster + 48 x text structural bytes (code-derived sizes of every retained array)',
            rss_after_trim_gib=dict(cluster=c['after_trim']['smaps_rollup_kib']['Rss'] / 2**20,
                                    text=t['after_trim']['smaps_rollup_kib']['Rss'] / 2**20),
            rss_before_trim_gib=dict(cluster=c['before_trim']['smaps_rollup_kib']['Rss'] / 2**20,
                                     text=t['before_trim']['smaps_rollup_kib']['Rss'] / 2**20),
            malloc_in_use_gib=dict(cluster=c['before_trim']['mallinfo2']['in_use_bytes'] / 2**30,
                                   text=t['before_trim']['mallinfo2']['in_use_bytes'] / 2**30),
            breakdown=dict(cluster=c['structural_bytes'], text=t['structural_bytes']))
    out['client'] = load('step5/ANALYSIS.json').get('per_search', {})
    (R / 'DERIVED.json').write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps(out, indent=1, default=str)[:6000])


if __name__ == '__main__':
    main()
