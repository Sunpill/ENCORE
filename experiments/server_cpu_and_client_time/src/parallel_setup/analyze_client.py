"""Step 5 aggregation: per-search client cost from step5/{cluster,text}. usage: analyze_client.py STEP5DIR"""
import json
import statistics as st
import sys
from pathlib import Path

STEPS = ['init', 'keygen', 'rgsw_encrypt', 'query_encrypt', 'pack', 'serialize', 'recover', 'decrypt', 'decode']
GEN = STEPS[:6]
DEC = STEPS[6:]


def mmm(v):
    v = [x for x in v if x is not None]
    return dict(min=min(v), mean=st.mean(v), max=max(v), n=len(v)) if v else None


def main():
    root = Path(sys.argv[1])
    out = {}
    for stage in ('cluster', 'text'):
        d = root / stage
        batch = json.loads((d / 'BATCH.json').read_text())
        result = json.loads((d / 'RESULT.json').read_text())
        trials = []
        for k in range(batch['servers']):
            trials += json.loads((d / f'server{k}' / 'CLIENT.json').read_text())['trials']
        rounds = batch['rounds']
        warm = {}
        for r in rounds:
            warm.setdefault(r['threads'], r['round'])       # first round of each thread count = warmup
        measured = [r for r in rounds if r['round'] != warm[r['threads']]]
        per_threads = {}
        for t in sorted({r['threads'] for r in rounds}):
            rs = [r for r in measured if r['threads'] == t]
            ids = {r['round'] for r in rs}
            tr = [x for x in trials if x['round'] in ids]
            comp = {}
            for s in STEPS:
                per_round = [sum(x[f'{s}_cpu_s'] for x in tr if x['round'] == i) for i in ids]
                per_round_wall = [sum(x[f'{s}_wall_s'] for x in tr if x['round'] == i) for i in ids]
                comp[s] = dict(core_s_per_stage=mmm(per_round), summed_wall_s_per_stage=mmm(per_round_wall),
                               per_bucket_cpu_s=mmm([x[f'{s}_cpu_s'] for x in tr]))
            per_threads[t] = dict(
                rounds=sorted(ids),
                gen_wall_s=mmm([r['gen_wall_s'] for r in rs]), decode_wall_s=mmm([r['decode_wall_s'] for r in rs]),
                gen_process_cpu_s=mmm([r['gen_process_cpu_s'] for r in rs]),
                decode_process_cpu_s=mmm([r['decode_process_cpu_s'] for r in rs]),
                client_wall_s=mmm([r['gen_wall_s'] + r['decode_wall_s'] for r in rs]),
                client_process_cpu_s=mmm([r['gen_process_cpu_s'] + r['decode_process_cpu_s'] for r in rs]),
                io_wall_s=mmm([r['io_wall_s'] for r in rs]), components=comp,
                thread_cpu_sum_s=mmm([sum(x[f'{s}_cpu_s'] for s in STEPS for x in tr if x['round'] == i) for i in ids]))
        seq, par = per_threads.get(1), per_threads.get(4)
        out[stage] = dict(jobs_per_round=batch['jobs_per_round'], servers=batch['servers'],
                          public_context_s=batch['public_context_s'],
                          public_context_process_cpu_s=batch['public_context_process_cpu_s'],
                          parity=result['status'], verify=result['verify'], by_threads=per_threads,
                          speedup_4_over_1=(seq['client_wall_s']['mean'] / par['client_wall_s']['mean'])
                          if seq and par else None,
                          key_bytes=mmm([x['key_bytes'] for x in trials]),
                          request_bytes=mmm([x['request_bytes'] for x in trials]),
                          response_bytes=mmm([x['response_bytes'] for x in trials]))
    if 'cluster' in out and 'text' in out:
        tot = {}
        for t in (1, 4):
            c, x = out['cluster']['by_threads'][t], out['text']['by_threads'][t]
            tot[t] = dict(client_wall_s=c['client_wall_s']['mean'] + x['client_wall_s']['mean'],
                          client_process_cpu_s=c['client_process_cpu_s']['mean'] + x['client_process_cpu_s']['mean'],
                          components_core_s={s: c['components'][s]['core_s_per_stage']['mean']
                                             + x['components'][s]['core_s_per_stage']['mean'] for s in STEPS})
        out['per_search'] = dict(label='arithmetic over measured stage walls: Stage 1 (192 cluster buckets) + Stage 2 '
                                       '(48 text buckets), excluding server time, transport, SAQ ranking and the '
                                       'one-time public context', by_threads=tot,
                                 speedup_4_over_1=tot[1]['client_wall_s'] / tot[4]['client_wall_s'])
    (root / 'ANALYSIS.json').write_text(json.dumps(out, indent=1))
    for stage in ('cluster', 'text'):
        if stage in out:
            e = out[stage]
            print(stage, 'parity', e['parity'], 'public_context_s', round(e['public_context_s'], 3))
            for t, v in e['by_threads'].items():
                print('  threads', t, 'gen', round(v['gen_wall_s']['mean'], 3), 'dec', round(v['decode_wall_s']['mean'], 3),
                      'client wall', round(v['client_wall_s']['mean'], 3), 'cpu', round(v['client_process_cpu_s']['mean'], 3),
                      {s: round(v['components'][s]['core_s_per_stage']['mean'], 3) for s in STEPS})
    if 'per_search' in out:
        print('per search', json.dumps(out['per_search'], indent=1))


if __name__ == '__main__':
    main()
