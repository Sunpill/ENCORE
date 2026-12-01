"""Pacmann timing from the clean attempt of each seed (attempt 1 if its whole run passed the gate,
otherwise the clean re-measure), next to the earlier attempt-1 quiet-search means.
usage: aggregate_timing_clean.py RUNS_all.json QUERY_GATE_all.json OUT.json"""
import json
import sys
from pathlib import Path

CLEAN = {192: ['pac192_s1_a1', 'pac192_s2_a2', 'pac192_s3_a2'],
         768: ['pac768_s1_a2', 'pac768_s2_a2', 'pac768_s3_a2']}
FIRST = {192: ['pac192_s1_a1', 'pac192_s2_a1', 'pac192_s3_a1'],
         768: ['pac768_s1_a1', 'pac768_s2_a1', 'pac768_s3_a1']}


def agg(v):
    return dict(per_run=v, mean=sum(v) / len(v), min=min(v), max=max(v), spread=max(v) - min(v))


def main():
    runs = {r['run']: r for r in json.loads(Path(sys.argv[1]).read_text())}
    gate = {g['run']: g for g in json.loads(Path(sys.argv[2]).read_text())}
    out = {}
    for dim in (192, 768):
        rs = [runs[n] for n in CLEAN[dim]]
        for r in rs:
            assert (r['contamination'] or {}).get('clean'), r['run']
            assert gate[r['run']]['quiet_searches'] == 400, r['run']
        first_q = [gate[n]['quiet'] for n in FIRST[dim]]
        e = dict(runs=CLEAN[dim],
                 foreign_max=[r['contamination']['max'] for r in rs],
                 online_wall_s=agg([r['online_wall_s']['mean'] for r in rs]),
                 online_server_cpu_s=agg([r['online_server_cpu_s']['mean'] for r in rs]),
                 online_client_cpu_s=agg([r['online_client_cpu_s']['mean'] for r in rs]),
                 hint_initial_cpu_s=agg([r['hint_initial']['cpu_s'] for r in rs]),
                 hint_initial_wall_s=agg([r['hint_initial']['wall_s'] for r in rs]),
                 hint_refresh_cpu_s_per_epoch=agg([r['hint_refresh']['cpu_s']['mean'] for r in rs]),
                 hint_refresh_wall_s_per_epoch=agg([r['hint_refresh']['wall_s']['mean'] for r in rs]),
                 hint_cpu_amortized_per_search_s=agg([r['hint_amortized_cpu_per_search_s'] for r in rs]),
                 success_rate=agg([r['success_rate'] for r in rs]),
                 delivery_rate=agg([r['delivery_rate'] for r in rs]),
                 epochs=agg([r['epoch_preprocessing_events'] for r in rs]),
                 online_comm_KiB=agg([r['online_comm_per_search_KiB'] for r in rs]),
                 server_calls_per_search=agg([r['server_pir_calls_total'] / r['queries'] for r in rs]),
                 earlier_attempt1_quiet=dict(wall_s=sum(q['wall_s'] for q in first_q) / 3,
                                             server_cpu_s=sum(q['server_cpu_s'] for q in first_q) / 3,
                                             client_cpu_s=sum(q['client_cpu_s'] for q in first_q) / 3))
        for k, kk in (('online_wall_s', 'wall_s'), ('online_server_cpu_s', 'server_cpu_s'), ('online_client_cpu_s', 'client_cpu_s')):
            e[k]['change_vs_attempt1_quiet_pct'] = 100 * (e[k]['mean'] / e['earlier_attempt1_quiet'][kk] - 1)
        out[dim] = e
    Path(sys.argv[3]).write_text(json.dumps(out, indent=1))
    for dim, e in out.items():
        print('== Pacmann %d clean timing runs %s (foreign max %s)' % (dim, e['runs'], e['foreign_max']))
        for k, v in e.items():
            if isinstance(v, dict) and 'mean' in v:
                extra = (' | vs attempt-1 quiet %+.2f%%' % v['change_vs_attempt1_quiet_pct']) if 'change_vs_attempt1_quiet_pct' in v else ''
                print('  %-34s mean %-10.6g [%-10.6g %-10.6g] spread %.4g%s' % (k, v['mean'], v['min'], v['max'], v['spread'], extra))


if __name__ == '__main__':
    main()
