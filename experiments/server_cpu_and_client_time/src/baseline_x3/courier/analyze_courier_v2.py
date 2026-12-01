"""COURIER client with keys generated before the query, per stage and per search (cluster + text).
v2: the quiet gate is re-evaluated here per round from the watcher log with the overlap rule (a sample
covering [t - dt, t] counts for a window [a, b] iff t >= a and t - dt <= b), because the text-stage
GEN/DEC windows (10-70 ms) are shorter than the 2 s sampling interval and the runner's inclusive rule
found no samples inside them. A round is clean iff every overlapping sample of its PRE+GEN and DEC
windows shows foreign load on socket 0 <= 1.0 core and no foreign process above 20% on the client
CPUs 28-31 or their SMT siblings 92-95. Measured rounds = all but the first of each (mode, threads).
Per (stage, mode, threads) the clean measured rounds of the listed attempts are pooled.
usage: analyze_courier_v2.py OUT.json CLUSTER_DIR[,CLUSTER_DIR..] TEXT_DIR[,TEXT_DIR..]"""
import bisect
import json
import statistics as st
import sys
from pathlib import Path

R = Path('/encore/runs/baseline_x3_0927')
PINNED = {28, 29, 30, 31, 92, 93, 94, 95}
PRE_STEPS = ['init', 'pre_secret', 'pre_keygen_crypto', 'pre_keygen_packparams_copy', 'pre_serialize_keys_clone',
             'pre_serialize_key_part', 'pre_serialize_keys_clone_drop', 'pre_keys_drop', 'pre_yclient_new']
GEN_PRE = ['rgsw_encrypt', 'query_encrypt', 'pack', 'serialize_query_part']
GEN_REL = ['init', 'keygen', 'rgsw_encrypt', 'query_encrypt', 'pack', 'serialize', 'keys_drop']
DEC = ['recover', 'decrypt', 'decode']

W = [json.loads(l) for l in (R / 'watch/foreign_watch.jsonl').read_text().splitlines() if l.strip()]
TS = [w['t'] for w in W]


def overlap(a, b):
    j = bisect.bisect_left(TS, a)
    out = []
    while j < len(W) and W[j]['t'] - W[j]['dt'] <= b:
        out.append(W[j])
        j += 1
    return out


def gate(windows):
    s = [w for (a, b) in windows for w in overlap(a, b)]
    if not s:
        return dict(n=0, clean=False, max=None)
    mx = max(w['foreign_s0'] for w in s)
    hit = any(PINNED & set(p['cpus']) for w in s for p in w['foreign_gt20'])
    return dict(n=len(s), max=mx, pinned_hit=hit, clean=(mx <= 1.0 and not hit))


def val(t, step, kind):
    k = f'{step}_{kind}_s'
    return t[k] if k in t else t['mode_steps'][k]


def rounds_of(d):
    d = Path(d)
    batch = json.loads((d / 'BATCH.json').read_text())
    result = json.loads((d / 'RESULT.json').read_text())
    assert result['status'] == 'PASS', (d, result['status'])
    trials = []
    for k in range(batch['servers']):
        trials += json.loads((d / f'server{k}' / 'CLIENT.json').read_text())['trials']
    seen, out = set(), []
    for r in batch['rounds']:
        key = (r['mode'], r['threads'])
        warm = key not in seen
        seen.add(key)
        jobs = [t for t in trials if t['round'] == r['round']]
        assert len(jobs) == batch['jobs_per_round']
        steps = PRE_STEPS + GEN_PRE if r['mode'] == 'pre' else GEN_REL
        g = gate([(r['t_pre_start'], r['t_gen_end']), (r['t_dec_start'], r['t_dec_end'])])
        out.append(dict(attempt=d.name, round=r['round'], mode=r['mode'], threads=r['threads'], warmup=warm,
                        gate=g, pre_wall_s=r['pre_wall_s'], pre_cpu_s=r['pre_process_cpu_s'],
                        gen_wall_s=r['gen_wall_s'], gen_cpu_s=r['gen_process_cpu_s'],
                        dec_wall_s=r['decode_wall_s'], dec_cpu_s=r['decode_process_cpu_s'], io_wall_s=r['io_wall_s'],
                        sub=({s: sum(val(t, s, 'cpu') for t in jobs) for s in steps + DEC}),
                        sub_wall=({s: sum(val(t, s, 'wall') for t in jobs) for s in steps + DEC}),
                        request_bytes=jobs[0]['request_bytes'], key_bytes=jobs[0]['key_bytes'],
                        response_bytes=jobs[0]['response_bytes'], jobs=len(jobs)))
    return out, dict(dir=str(d), verify=result['verify'], jobs=batch['jobs_per_round'],
                     selftest_bytes=batch.get('selftest_split_request_equal_bytes'))


def summarize(rounds):
    summ = {}
    for mode in ('pre', 'rel'):
        for th in (1, 4):
            rs = [x for x in rounds if x['mode'] == mode and x['threads'] == th and not x['warmup']]
            use = [x for x in rs if x['gate']['clean']]
            if not use:
                continue
            e = dict(n_measured=len(rs), n_clean=len(use), rounds=[f"{x['attempt']}:r{x['round']}" for x in use])
            for f in ('pre_wall_s', 'pre_cpu_s', 'gen_wall_s', 'gen_cpu_s', 'dec_wall_s', 'dec_cpu_s', 'io_wall_s'):
                v = [x[f] for x in use]
                e[f] = dict(mean=st.mean(v), min=min(v), max=max(v))
            e['sub_cpu'] = {s: st.mean(x['sub'][s] for x in use) for s in use[0]['sub']}
            summ[f'{mode}_{th}t'] = e
    return summ


def main():
    out_path = Path(sys.argv[1])
    stages = {}
    for name, arg in (('cluster', sys.argv[2]), ('text', sys.argv[3])):
        allr, meta = [], []
        for d in arg.split(','):
            r, m = rounds_of(d)
            allr += r
            meta.append(m)
        stages[name] = dict(meta=meta, rounds=allr, summary=summarize(allr))
    per = {}
    for key in ('pre_1t', 'pre_4t', 'rel_1t', 'rel_4t'):
        a, b = stages['cluster']['summary'].get(key), stages['text']['summary'].get(key)
        if not (a and b):
            continue
        e = {f: a[f]['mean'] + b[f]['mean'] for f in ('pre_wall_s', 'pre_cpu_s', 'gen_wall_s', 'gen_cpu_s', 'dec_wall_s', 'dec_cpu_s')}
        e['online_wall_s'] = e['gen_wall_s'] + e['dec_wall_s']
        e['online_cpu_s'] = e['gen_cpu_s'] + e['dec_cpu_s']
        e['sub_cpu'] = {s: a['sub_cpu'][s] + b['sub_cpu'][s] for s in a['sub_cpu']}
        per[key] = e
    out = dict(stages=stages, per_search_arithmetic=per,
               note='per search = cluster stage + text stage (arithmetic over measured stage means); '
                    'client computation only (no server time, no transfer, no SAQ rank between the stages)')
    out_path.write_text(json.dumps(out, indent=1))
    for name, s in stages.items():
        print('==', name, [m['dir'].split('/')[-1] for m in s['meta']], 'selftest', [m['selftest_bytes'] for m in s['meta']])
        for x in s['rounds']:
            g = x['gate']
            print('  %-10s r%-2d %s %dt %s | pre %6.3f/%6.3f gen %6.3f/%6.3f dec %6.3f/%6.3f | gate n=%d max=%s pinned=%s %s' % (
                x['attempt'], x['round'], x['mode'], x['threads'], 'warm' if x['warmup'] else 'meas',
                x['pre_wall_s'], x['pre_cpu_s'], x['gen_wall_s'], x['gen_cpu_s'], x['dec_wall_s'], x['dec_cpu_s'],
                g['n'], '%.2f' % g['max'] if g['max'] is not None else '-', g.get('pinned_hit'),
                'CLEAN' if g['clean'] else 'CONTAMINATED'))
        for k, e in s['summary'].items():
            print('  %s: n_clean %d/%d  pre %.3f/%.3f  gen %.3f/%.3f  dec %.3f/%.3f (wall/cpu)' % (
                k, e['n_clean'], e['n_measured'], e['pre_wall_s']['mean'], e['pre_cpu_s']['mean'],
                e['gen_wall_s']['mean'], e['gen_cpu_s']['mean'], e['dec_wall_s']['mean'], e['dec_cpu_s']['mean']))
    for k, e in per.items():
        print('PER SEARCH %s: PRE wall %.3f cpu %.3f | GEN wall %.3f cpu %.3f | DEC wall %.3f cpu %.3f | ONLINE wall %.3f cpu %.3f' % (
            k, e['pre_wall_s'], e['pre_cpu_s'], e['gen_wall_s'], e['gen_cpu_s'], e['dec_wall_s'], e['dec_cpu_s'],
            e['online_wall_s'], e['online_cpu_s']))
        print('   sub-step thread CPU:', {s: round(v, 3) for s, v in e['sub_cpu'].items()})


if __name__ == '__main__':
    main()
