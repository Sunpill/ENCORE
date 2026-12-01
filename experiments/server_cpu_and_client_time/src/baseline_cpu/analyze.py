"""Collect the four rows: server CPU, client CPU, wall, preprocessing, per search on NQ.

Every field carries a label: MEASURED, ARITHMETIC (over measured parts), or UNMEASURED.
No number here is an estimate presented as a measurement.
"""
import json, glob, pathlib, statistics, sys

R = pathlib.Path('/encore/runs/baseline_cpu_0924')
RES = R / 'results'
out = {}


def mmm(vals):
    vals = list(vals)
    return dict(mean=statistics.mean(vals), median=statistics.median(vals),
                minimum=min(vals), maximum=max(vals), n=len(vals))


# ---------------------------------------------------------------- Pacmann -------
for tag in ['pacmann192', 'pacmann768']:
    reps = sorted(glob.glob(str(RES / (tag + '_rep*'))))
    runs = []
    for d in reps:
        p = pathlib.Path(d) / 'cpu_report.json'
        if not p.exists():
            continue
        r = json.loads(p.read_text())
        pq = r['per_query']
        epoch = r['searches_per_epoch']
        runs.append(dict(
            dir=d,
            online_server_cpu=mmm(x['cpu_server_s'] for x in pq),
            online_client_cpu=mmm(x['cpu_client_s'] for x in pq),
            online_total_cpu=mmm(x['cpu_total_s'] for x in pq),
            online_wall=mmm(x['wall_s'] for x in pq),
            server_pir_calls=mmm(x['server_pir_calls'] for x in pq),
            epoch_client_hint_cpu_s=r['cpu_prep_client_hint_s'],
            epoch_client_hint_wall_s=r['wall_prep_client_hint_s'],
            maintenance_events=[dict(wall_s=e['wall_s'], cpu_total_s=e['cpu_total_s'],
                                     cpu_server_s=e['cpu_server_s']) for e in r['maintenance_events']],
            searches_per_epoch=epoch,
            support_batch_num=r['support_batch_num'],
            onetime_server_rawdb_build_cpu_s=r['cpu_prep_rawdb_build_s'],
            amortized_epoch_client_cpu_per_search_s=r['cpu_prep_client_hint_s'] / epoch,
            whole_process_cpu_s=r['cpu_whole_process_at_end_s'],
            avg_online_wall_reported_s=r['avg_online_wall_s_as_reported'],
            record_recovery=r['succ_query_num'] / r['total_query_num'],
        ))
    if runs:
        out[tag] = dict(runs=runs, across_runs=dict(
            online_server_cpu_mean=mmm(x['online_server_cpu']['mean'] for x in runs),
            online_client_cpu_mean=mmm(x['online_client_cpu']['mean'] for x in runs),
            online_wall_mean=mmm(x['online_wall']['mean'] for x in runs),
            amortized_epoch_client_cpu_per_search=mmm(x['amortized_epoch_client_cpu_per_search_s'] for x in runs),
        ))

# ---------------------------------------------------------------- Tiptoe --------
d = RES / 'tiptoe192'
if (d / 'COMPLETE.json').exists():
    s = json.loads((d / 'COMPLETE.json').read_text())
    rows = [json.loads(l) for l in (d / 'queries.jsonl').open()]
    out['tiptoe192'] = dict(
        summary={k: v for k, v in s.items() if k != 'scope'},
        token_client_cpu=mmm(r['cpu_token_client_s'] for r in rows),
        token_server_cpu=mmm(r['cpu_token_server_s'] for r in rows),
        token_wall=mmm(r['token_seconds'] for r in rows),
        online_client_cpu=mmm(r['cpu_online_client_query_s'] + r['cpu_online_client_recover_rank_s'] for r in rows),
        online_server_cpu=mmm(r['cpu_online_server_s'] for r in rows),
        online_wall=mmm(r['online_seconds'] for r in rows),
        per_search_server_cpu=mmm(r['cpu_token_server_s'] + r['cpu_online_server_s'] for r in rows),
        per_search_client_cpu=mmm(r['cpu_token_client_s'] + r['cpu_online_client_query_s'] + r['cpu_online_client_recover_rank_s'] for r in rows),
        per_search_wall=mmm(r['token_seconds'] + r['online_seconds'] for r in rows),
        all_verified=all(r['decrypted_scores_verified'] for r in rows),
        queries=len(rows),
        traffic_mib=dict(
            online_up=mmm(r['online_up_mib'] for r in rows), online_down=mmm(r['online_down_mib'] for r in rows),
            token_up=mmm(r['token_up_mib'] for r in rows), token_down=mmm(r['token_down_mib'] for r in rows)),
    )

# ---------------------------------------------------------------- ours ----------
d = RES / 'ours'
if (d / 'COMPLETE.json').exists():
    c = json.loads((d / 'COMPLETE.json').read_text())
    per_shape = {}
    for case in c['cases']:
        name = '%s_%d' % (case['plan']['stage'], case['plan']['batch'])
        cpu = case['cpu']
        m = case['mean_and_median_seconds']
        per_shape[name] = dict(
            plan=case['plan'],
            server_cpu_per_request=cpu['measured_server_cpu_s'],
            client_cpu_per_request=cpu['measured_client_cpu_s'],
            request_interval_wall=cpu['measured_interval_s'],
            actor_wall_bucket_round=m.get('warm_single_bucket_wall_s'),
            actor_server_evaluate_wall=m.get('server_evaluate_and_response_encode_s'),
            server_setup_cpu_s=cpu['server_setup_cpu_s'],
            server_setup_wall_s=cpu['server_setup_wall_s'],
            server_whole_process_cpu_s=cpu['server_whole_process_cpu_s'],
            client_whole_process_cpu_s=cpu['client_whole_process_cpu_s'],
            payload_bytes=case['payload_bytes'],
        )
    # Table IX request counts for SAQ2 p=128 R=32
    counts = {'cluster_128': 192, 'text_32': 48}
    if set(counts) <= set(per_shape):
        srv = sum(counts[k] * per_shape[k]['server_cpu_per_request']['mean'] for k in counts)
        cli = sum(counts[k] * per_shape[k]['client_cpu_per_request']['mean'] for k in counts)
        wall = sum(counts[k] * per_shape[k]['request_interval_wall']['mean'] for k in counts)
        setup_srv = sum(counts[k] * per_shape[k]['server_setup_cpu_s'] for k in counts)
        setup_wall = sum(counts[k] * per_shape[k]['server_setup_wall_s'] for k in counts)
        per_search = dict(label='ARITHMETIC over measured per-bucket parts',
                          buckets=counts, server_cpu_s=srv, client_cpu_s=cli,
                          sequential_wall_s=wall,
                          onetime_server_preprocessing_cpu_s=setup_srv,
                          onetime_server_preprocessing_wall_s=setup_wall,
                          onetime_server_preprocessing_wall_h=setup_wall / 3600.0)
    else:
        per_search = None
    out['ours_saq2_p128_R32'] = dict(shapes=per_shape, per_search=per_search)

(R / 'results/SUMMARY.json').write_text(json.dumps(out, indent=2))


# ---------------------------------------------------------------- print ---------
def g(d, *ks):
    for k in ks:
        if d is None:
            return None
        d = d.get(k) if isinstance(d, dict) else None
    return d


print('=' * 100)
print('Per search on NQ, cores 24-31 (eight physical cores) for every system.')
print('CPU time is measured on-CPU time (core-seconds), never wall-clock times cores.')
print('=' * 100)
hdr = '%-26s %14s %14s %14s %16s' % ('System', 'server CPU s', 'client CPU s', 'wall s', 'preproc')
print(hdr)
print('-' * 100)
for tag, label in [('tiptoe192', 'Tiptoe PCA-192/5bit'), ('pacmann192', 'Pacmann PCA-192'),
                   ('pacmann768', 'Pacmann full-768'), ('ours_saq2_p128_R32', 'ours SAQ2 p=128 R=32')]:
    o = out.get(tag)
    if not o:
        print('%-26s  (not finished)' % label)
        continue
    if tag == 'tiptoe192':
        print('%-26s %14.4f %14.4f %14.4f %16s' % (label,
              o['per_search_server_cpu']['mean'], o['per_search_client_cpu']['mean'],
              o['per_search_wall']['mean'],
              '%.1f s one-time' % (o['summary']['cpu_server_preprocess_s'] + o['summary']['cpu_server_gethint_s'])))
    elif tag.startswith('pacmann'):
        a = o['across_runs']
        print('%-26s %14.4f %14.4f %14.4f %16s' % (label,
              a['online_server_cpu_mean']['mean'], a['online_client_cpu_mean']['mean'],
              a['online_wall_mean']['mean'],
              '%.4f s/search cli' % a['amortized_epoch_client_cpu_per_search']['mean']))
    else:
        p = o['per_search']
        if p:
            print('%-26s %14.2f %14.2f %14.2f %16s' % (label, p['server_cpu_s'], p['client_cpu_s'],
                  p['sequential_wall_s'], '%.2f h one-time' % p['onetime_server_preprocessing_wall_h']))
print('-' * 100)
print('Full detail in', R / 'results/SUMMARY.json')
