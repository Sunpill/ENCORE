"""Per-search communication (MiB) of every Table IV row on every workload -> COMM.json / COMM.md.
PIR rounds: SHAPES.jsonl (buckets x request/key/response of the fullest bucket). Online = request - key + response,
Pre. = key (the fresh key, precomputable), summed over the round's buckets.
Tiptoe: online + token (Pre.) per run, seeds RESULTS.json (ours) or released_beir5 RESULTS.json (released).
PACMANN released: cost_report online and amortized offline (Epoch). PACMANN corrected (ours): cost_report hard-codes
QueryPerPartition = 2, so online = issued sub-PIR queries per search (diag.json err_* sum / 400) x bytes per sub-query
(report KB x 1024 / 1920, as in pacmann_recovery2_0924 RECORD_ko.md section 8); Epoch from cost_report.
Baselines pay the K=10 document round; a + CE row pays the R=32 text round instead. COURIER = cluster round + R=32 round.
NQ PACMANN corrected and NQ released rows: table_baseline_traffic.tex / Table IV inputs (constants below)."""
import json, re, statistics, sys
from pathlib import Path

R = Path('/encore/runs')
OUT = R / 'comm_allcorpora_1103'
MIB = 1 << 20
DS = ['nq', 'hotpotqa', 'msmarco', 'fever', 'climate-fever', 'dbpedia', 'wiki6m']
P = {'nq': 128, 'hotpotqa': 128, 'msmarco': 64, 'fever': 128, 'climate-fever': 64, 'dbpedia': 128, 'wiki6m': 64}
SEEDS_KEY = {'wiki6m': 'imgquery'}

shapes = {}
for line in (OUT / 'out/SHAPES.jsonl').read_text().splitlines():
    s = json.loads(line)
    assert s['constant'], s['name']
    shapes[s['name']] = s


def rnd(name):
    s = shapes[name]
    return dict(online=s['buckets'] * (s['request'] - s['key'] + s['response']) / MIB, pre=s['buckets'] * s['key'] / MIB)


def pac_dir(ds):
    if ds == 'msmarco':
        return R / 'msmarco_baselines_1103/pacmann_runs'
    if ds == 'wiki6m':
        return R / 'seeds_pacimg_1103/imgquery/pacmann_runs'
    return R / f'beir4_baselines_1103/{ds}/pacmann_runs'


def report(path):
    t = path.read_text()
    online = float(re.search(r'Online Communication Per Q \(KB\): ([\d.]+)', t).group(1))
    offline = float(re.search(r'Offline Communication Cost Per Q \(KB, amt.\): ([\d.]+)', t).group(1))
    return online, offline


def pac_corrected(ds, dim):
    runs = []
    for s in (1, 2, 3):
        d = pac_dir(ds) / f'pac{dim}_s{s}'
        online_kb, offline_kb = report(d / 'cost_report.txt')
        qbytes = online_kb * 1024 / 1920
        assert qbytes == int(qbytes), (ds, dim, s, qbytes)
        diag = json.loads((d / 'diag.json').read_text())
        sub = sum(v for k, v in diag.items() if k.startswith('err_')) / 400
        assert diag['out_served'] == diag['requested_slots'] and diag['out_missing'] == 0, (ds, dim, s)
        runs.append(dict(online=sub * qbytes / MIB, epoch=offline_kb / 1024, sub_queries=sub, qbytes=qbytes))
    return {k: statistics.mean(r[k] for r in runs) for k in runs[0]}


seeds = json.loads((R / 'seeds_pacimg_1103/RESULTS.json').read_text())
released = json.loads((R / 'released_beir5_1103/RESULTS.json').read_text())
NQ_PAC = {192: dict(online=45.4688, epoch=55.8398), 768: dict(online=112.9688, epoch=199.4278)}
NQ_REL = dict(tiptoe=dict(online=0.6221, token=40.1623), pacmann=dict(online=2.8418, offline=55.8398))

table = {}
for ds in DS:
    doc, ce = rnd(f'{ds}_text_10'), rnd(f'{ds}_text_32')
    rows = {}
    if ds == 'wiki6m':
        rel = None
    elif ds == 'nq':
        rel = NQ_REL
    else:
        rel = {k: {f: statistics.mean(c[f] for c in released[ds][k]['comm']) for f in released[ds][k]['comm'][0]}
               for k in ('tiptoe', 'pacmann')}
    if rel:
        rows['Released Tiptoe'] = dict(online=rel['tiptoe']['online'] + doc['online'], pre=rel['tiptoe']['token'] + doc['pre'], epoch=0)
        rows['Released PACMANN'] = dict(online=rel['pacmann']['online'] + doc['online'], pre=doc['pre'], epoch=rel['pacmann']['offline'])
    t = seeds[SEEDS_KEY.get(ds, ds)]['comm']
    t_on, t_tok = statistics.mean(c['online_mib'] for c in t), statistics.mean(c['token_mib'] for c in t)
    rows['[17]'] = dict(online=t_on + doc['online'], pre=t_tok + doc['pre'], epoch=0)
    rows['[17] + CE'] = dict(online=t_on + ce['online'], pre=t_tok + ce['pre'], epoch=0)
    for dim, label in ((192, 'PCA-192'), (768, '768')):
        pc = NQ_PAC[dim] if ds == 'nq' else pac_corrected(ds, dim)
        rows[f'[20] {label}'] = dict(online=pc['online'] + doc['online'], pre=doc['pre'], epoch=pc['epoch'])
        rows[f'[20] {label} + CE'] = dict(online=pc['online'] + ce['online'], pre=ce['pre'], epoch=pc['epoch'])
    for bits in (1, 2):
        cl = rnd(f'{ds}_cluster_saq{bits}_p{P[ds]}')
        rows[f'Ours SAQ{bits}'] = dict(online=cl['online'] + ce['online'], pre=cl['pre'] + ce['pre'], epoch=0)
    for r in rows.values():
        r['total'] = r['online'] + r['pre'] + r['epoch']
    table[ds] = rows

(OUT / 'COMM.json').write_text(json.dumps(dict(table=table, shapes=shapes), indent=1))
names = list(table['nq'])
lines = ['| system | ' + ' | '.join(DS) + ' |', '|---' * (len(DS) + 1) + '|']
for n in names:
    lines.append(f'| {n} | ' + ' | '.join(f"{table[d][n]['total']:.2f}" if n in table[d] else 'n/a' for d in DS) + ' |')
lines += ['', 'online/pre/epoch per row:']
for d in DS:
    for n, r in table[d].items():
        lines.append(f"{d:14s} {n:22s} {r['online']:9.2f} {r['pre']:8.2f} {r['epoch']:8.2f} {r['total']:9.2f}")
(OUT / 'COMM.md').write_text('\n'.join(lines) + '\n')
print('\n'.join(lines))
