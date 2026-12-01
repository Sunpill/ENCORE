"""Derive the summary table, with a label on every number."""
import json, pathlib, statistics as st

R = pathlib.Path('/encore/runs/baseline_cpu_0924')
d = json.loads((R / 'results/SUMMARY.json').read_text())
rows = {}

t = d['tiptoe192']
rows['Tiptoe PCA-192/5bit'] = dict(
    server_cpu=t['per_search_server_cpu'], client_cpu=t['per_search_client_cpu'], wall=t['per_search_wall'],
    split=dict(hint_token_server_cpu=t['token_server_cpu']['mean'], hint_token_client_cpu=t['token_client_cpu']['mean'],
               hint_token_wall=t['token_wall']['mean'], online_server_cpu=t['online_server_cpu']['mean'],
               online_client_cpu=t['online_client_cpu']['mean'], online_wall=t['online_wall']['mean']),
    preprocessing=dict(kind='one-time per corpus, server side',
                       cpu_core_s=t['summary']['cpu_server_preprocess_s'] + t['summary']['cpu_server_gethint_s'],
                       wall_s=t['summary']['database_setup_seconds'],
                       recurring_cpu_per_search_s=0.0),
    client_one_time=dict(cpu_core_s=t['summary']['cpu_client_setup_s'], wall_s=t['summary']['wall_client_setup_s']),
    cross_check=dict(accounted_cpu_s=t['summary']['cpu_server_preprocess_s'] + t['summary']['cpu_client_setup_s']
                     + t['summary']['cpu_corpus_read_s'] + t['queries'] * (t['per_search_server_cpu']['mean'] + t['per_search_client_cpu']['mean']),
                     whole_process_cpu_s=t['summary']['cpu_whole_process_at_end_s']),
    label='MEASURED, 400 queries')

for tag, name in [('pacmann192', 'Pacmann PCA-192'), ('pacmann768', 'Pacmann full-768')]:
    p = d[tag]
    runs = p['runs']
    def acc(key, sub):
        return dict(mean=st.mean(r[key][sub] for r in runs),
                    minimum=min(r[key]['minimum'] for r in runs),
                    maximum=max(r[key]['maximum'] for r in runs), runs=len(runs))
    maint = [e['cpu_total_s'] for r in runs for e in r['maintenance_events']]
    maint_srv = [e['cpu_server_s'] for r in runs for e in r['maintenance_events']]
    epoch = runs[0]['searches_per_epoch']
    rows[name] = dict(
        server_cpu=acc('online_server_cpu', 'mean'), client_cpu=acc('online_client_cpu', 'mean'),
        wall=acc('online_wall', 'mean'),
        split=dict(server_pir_calls_per_search=st.mean(r['server_pir_calls']['mean'] for r in runs)),
        preprocessing=dict(kind='recurring, once per epoch of %.2f searches, entirely client side in Piano' % epoch,
                           recurring_event_cpu_core_s=dict(mean=st.mean(maint), minimum=min(maint), maximum=max(maint), n=len(maint)),
                           recurring_event_server_cpu_core_s=dict(mean=st.mean(maint_srv), maximum=max(maint_srv)),
                           searches_per_epoch=epoch,
                           amortized_client_cpu_per_search_s=st.mean(maint) / epoch,
                           amortized_client_cpu_per_search_s_from_first_epoch=st.mean(r['amortized_epoch_client_cpu_per_search_s'] for r in runs),
                           one_time_server_db_layout_cpu_core_s=st.mean(r['onetime_server_rawdb_build_cpu_s'] for r in runs),
                           server_offline_cpu='UNMEASURED by design: the Piano offline phase is the server streaming the raw database; the reference implementation has the client read it in process, so no server offline computation exists to measure. The bytes are already Table S9 Epoch.'),
        record_recovery=st.mean(r['record_recovery'] for r in runs),
        cross_check=dict(whole_process_cpu_s=[r['whole_process_cpu_s'] for r in runs]),
        label='MEASURED, 400 queries x %d independent runs' % len(runs))

o = d['ours_saq2_p128_R32']
sh = o['shapes']
rows['ours SAQ2 p=128 R=32'] = dict(
    server_cpu=dict(mean=o['per_search']['server_cpu_s'], label='ARITHMETIC: 192*cluster + 48*candidate measured means'),
    client_cpu=dict(mean=o['per_search']['client_cpu_s'], label='ARITHMETIC: same weights'),
    wall=dict(mean=o['per_search']['sequential_wall_s'], label='ARITHMETIC, strictly sequential buckets'),
    per_bucket={k: dict(server_cpu=v['server_cpu_per_request'], client_cpu=v['client_cpu_per_request'],
                        wall=v['request_interval_wall'], records=v['plan']['records'], width=v['plan']['width'],
                        dim0=v['plan']['dim0'], setup_cpu_core_s=v['server_setup_cpu_s'],
                        setup_wall_s=v['server_setup_wall_s']) for k, v in sh.items()},
    preprocessing=dict(kind='one-time per corpus, server side, per bucket',
                       cpu_core_s=o['per_search']['onetime_server_preprocessing_cpu_s'],
                       wall_s=o['per_search']['onetime_server_preprocessing_wall_s'],
                       wall_h=o['per_search']['onetime_server_preprocessing_wall_h'],
                       recurring_cpu_per_search_s=0.0,
                       label='ARITHMETIC: 192*cluster_setup + 48*candidate_setup, sequential, over the whole corpus not per search'),
    label='per-bucket parts MEASURED (30 targets after one discarded warmup), per-search figure ARITHMETIC')

tot = {}
for name, r in rows.items():
    rec = r['preprocessing'].get('amortized_client_cpu_per_search_s', 0.0) or 0.0
    tot[name] = dict(server_cpu=r['server_cpu']['mean'], client_cpu=r['client_cpu']['mean'] + rec,
                     both=r['server_cpu']['mean'] + r['client_cpu']['mean'] + rec, wall=r['wall']['mean'])

ours = tot['ours SAQ2 p=128 R=32']
ratios = {name: dict(server_cpu_x=ours['server_cpu'] / v['server_cpu'],
                     both_cpu_x=ours['both'] / v['both'], wall_x=ours['wall'] / v['wall'])
          for name, v in tot.items() if name != 'ours SAQ2 p=128 R=32'}

final = dict(
    allocation='eight physical cores 24-31 (Xeon Gold 6448H, core_id 24..31, SMT siblings 88-95 left unpinned) for every system; baselines single process with GOMAXPROCS=8; ours server 24-27 and client 28-31 with four RAYON/OMP threads each',
    cpu_definition='measured on-CPU time in core-seconds: CLOCK_PROCESS_CPUTIME_ID for the Go baselines, /proc/<pid>/task/*/schedstat for the two Rust actor processes. Never wall-clock multiplied by cores allocated.',
    gpu='none used; CUDA_VISIBLE_DEVICES empty on every launch',
    rows=rows, per_search_totals=tot, ours_over_baseline=ratios,
    excluded='The composed K=10 text-return round that Table IV charges to the baselines in bytes is NOT included in any baseline computation figure here (UNMEASURED). Query embedding by the shared DenseOn encoder is excluded for every system. The +CE rows are not measured here.')
(R / 'results/FINAL.json').write_text(json.dumps(final, indent=2))

print('=' * 108)
print('Per search on NQ. Cores 24-31 for every system. CPU = measured core-seconds.')
print('=' * 108)
print('%-24s %22s %22s %16s' % ('System', 'server CPU core-s', 'client CPU core-s', 'wall s'))
for name in ['Tiptoe PCA-192/5bit', 'Pacmann PCA-192', 'Pacmann full-768', 'ours SAQ2 p=128 R=32']:
    r = rows[name]
    def f(x):
        if 'minimum' in x:
            return '%.4g [%.4g, %.4g]' % (x['mean'], x['minimum'], x['maximum'])
        return '%.4g' % x['mean']
    print('%-24s %22s %22s %16s' % (name, f(r['server_cpu']), f(r['client_cpu']), f(r['wall'])))
print()
print('preprocessing')
for name in ['Tiptoe PCA-192/5bit', 'Pacmann PCA-192', 'Pacmann full-768', 'ours SAQ2 p=128 R=32']:
    p = rows[name]['preprocessing']
    extra = ''
    if 'amortized_client_cpu_per_search_s' in p:
        extra = ' | recurring client %.4f core-s/search (epoch %.2f searches, event %.3f core-s); one-time server DB layout %.3f core-s; server offline compute: none in this design' % (
            p['amortized_client_cpu_per_search_s'], p['searches_per_epoch'],
            p['recurring_event_cpu_core_s']['mean'], p['one_time_server_db_layout_cpu_core_s'])
    else:
        extra = ' | one-time server %.1f core-s / %.1f s wall; no recurring preprocessing' % (p['cpu_core_s'], p['wall_s'])
    print('  %-24s%s' % (name, extra))
print()
print('per-search totals (client CPU includes any recurring preprocessing amortized over its epoch)')
for name, v in tot.items():
    print('  %-24s server %12.4f  client %12.4f  both %12.4f  wall %12.4f' % (name, v['server_cpu'], v['client_cpu'], v['both'], v['wall']))
print()
print('ours divided by each baseline')
for name, v in ratios.items():
    print('  %-24s server CPU %10.1fx   both-party CPU %10.1fx   wall %10.1fx' % (name, v['server_cpu_x'], v['both_cpu_x'], v['wall_x']))
print()
print('cross-checks')
print('  tiptoe   bracket-accounted CPU %.1f vs whole-process %.1f core-s (difference is the out-of-band answer verification)' % (
    rows['Tiptoe PCA-192/5bit']['cross_check']['accounted_cpu_s'], rows['Tiptoe PCA-192/5bit']['cross_check']['whole_process_cpu_s']))
print('  pacmann  record recovery %.4f (192) / %.4f (768) against the published 0.7192 / 0.6702' % (
    rows['Pacmann PCA-192']['record_recovery'], rows['Pacmann full-768']['record_recovery']))
print('written', R / 'results/FINAL.json')
