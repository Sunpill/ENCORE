"""Assemble the per-corpus table from whatever has actually completed.

Everything here is read back from measured artefacts: quality and token counts from the merged
RESULT files, index bytes from the per-shard measurements, encode wall-clock from each encoder's
own shard_N.done. Nothing is filled in from a projection; a corpus that has not finished simply
does not appear.
"""
import json
from pathlib import Path

BASE = Path('/encore/runs/lateon_allcorpora_0923')
GIB = 1024 ** 3
ORDER = ['nq', 'dbpedia', 'climate-fever', 'fever', 'hotpotqa', 'msmarco']

rows = []
for ds in ORDER:
    got = {}
    for nb in (1, 2):
        p = BASE / 'results' / ('%s_b%d.json' % (ds, nb))
        if p.exists():
            got[nb] = json.loads(p.read_text())
    if len(got) != 2:
        continue
    # The per-encoder shard_N.done files lived in the chunk directory and went with it when the
    # driver cleaned up, so read the same figures back from each encoder's log instead.
    enc = []
    for i in range(4):
        log = BASE / 'logs' / ds / ('enc_%d.log' % i)
        if not log.exists():
            continue
        last = [l for l in log.read_text(errors='ignore').splitlines() if '"complete": true' in l]
        if last:
            enc.append(json.loads(last[-1]))
    gpus = []
    ga = BASE / 'work' / ds / 'gpu_assignment.txt'
    if ga.exists():
        for line in ga.read_text().splitlines():
            if line.startswith('encoder'):
                gpus.append(line.split()[5])
    boot = BASE / 'results' / ('%s_bootstrap.json' % ds)
    rows.append(dict(dataset=ds, b1=got[1], b2=got[2], encoders=enc, encode_gpus=gpus,
                     bootstrap=json.loads(boot.read_text()) if boot.exists() else None))

print('%-14s %9s %8s %7s | %6s %6s | %6s %6s | %7s %7s | %7s %7s' % (
    'corpus', 'docs', 'tokens/d', 'Mtok', 'mrr1', 'ndcg1', 'mrr2', 'ndcg2',
    'pay1GiB', 'pay2GiB', 'idx1GiB', 'idx2GiB'))
for r in rows:
    b1, b2 = r['b1'], r['b2']
    print('%-14s %9d %8.2f %7.1f | %6.2f %6.2f | %6.2f %6.2f | %7.2f %7.2f | %7.2f %7.2f' % (
        r['dataset'], b1['documents'], b1['mean_tokens_per_document'], b1['tokens'] / 1e6,
        100 * b1['mrr_at10'], 100 * b1['ndcg_at10'], 100 * b2['mrr_at10'], 100 * b2['ndcg_at10'],
        b1['payload_gib'], b2['payload_gib'], b1['index_gib'], b2['index_gib']))

print()
print('%-14s %5s %-10s %7s %7s %8s %-22s' % ('corpus', 'bits', 'metric', 'LateOn', 'COURIER', 'delta', '95% CI'))
for r in rows:
    if not r['bootstrap']:
        continue
    for c in r['bootstrap']['comparisons']:
        print('%-14s %5d %-10s %7.2f %7.2f %+8.2f [%+6.2f, %+6.2f] %s' % (
            r['dataset'], c['nbits'], c['metric'], c['lateon'], c['courier'], c['delta'],
            c['ci95'][0], c['ci95'][1], 'excl 0' if c['excludes_zero'] else ''))

print()
print('%-14s %12s %10s %10s %10s %s' % ('corpus', 'encode_s', 'blocked_s', 'build1_s', 'build2_s', 'encode GPUs'))
for r in rows:
    enc = r['encoders']
    if enc:
        wall = max(e['seconds'] for e in enc)
        blocked = max(e.get('blocked_s', 0) for e in enc)
        gpus = ','.join(r['encode_gpus']) if r['encode_gpus'] else 'n/a'
    else:
        wall = blocked = 0
        gpus = 'n/a'
    print('%-14s %12.0f %10.0f %10.0f %10.0f %s' % (
        r['dataset'], wall, blocked, r['b1']['build_seconds_sum'], r['b2']['build_seconds_sum'], gpus))

(BASE / 'results' / 'TABLE.json').write_text(json.dumps(
    [{k: v for k, v in r.items()} for r in rows], indent=2))
print('\ncompleted corpora:', ', '.join(r['dataset'] for r in rows))
