"""Extra gate: the published-centroid build (pub_s1) and the legacy-input build (leg_s1) must agree
query by query on every arm, since their centroids are bit-identical.
usage: pub_vs_leg.py DATASET [DATASET ...]
"""
import hashlib
import json
import sys
from pathlib import Path

R = Path('/encore/runs/quality_seeds_0930')
out = R / 'results/gate'
summary = {}
for ds in sys.argv[1:]:
    a = json.loads((R / 'results/cells' / ds / f'{ds}__pub_s1__core.json').read_text())
    b = json.loads((R / 'results/cells' / ds / f'{ds}__leg_s1__core.json').read_text())
    assert a['qids'] == b['qids']
    rows_a = {(r['config'], r['R'], r['scorer']): r for r in a['results']}
    rows_b = {(r['config'], r['R'], r['scorer']): r for r in b['results']}
    worst, cells = 0.0, 0
    for key, ra in rows_a.items():
        rb = rows_b[key]
        cells += 1
        for q in a['qids']:
            for field, value in ra['per_query'][q].items():
                worst = max(worst, abs(value - rb['per_query'][q][field]))
    result = dict(dataset=ds, cells=cells, worst_abs_per_query_difference=worst,
                  centroids_sha256_equal=a['centroids_sha256'] == b['centroids_sha256'],
                  pub_centroids_sha256=a['centroids_sha256'], leg_centroids_sha256=b['centroids_sha256'],
                  assignment_spill_equal=a['assignment']['strict_cap1.5']['spill_fraction'] ==
                                         b['assignment']['strict_cap1.5']['spill_fraction'],
                  saq_srand_seed=[a['saq_srand_seed'], b['saq_srand_seed']],
                  status='PASS' if worst == 0.0 and a['centroids_sha256'] == b['centroids_sha256'] else 'FAIL')
    (out / f'{ds}__leg_s1_vs_pub_s1.json').write_text(json.dumps(result, indent=1))
    summary[ds] = result['status']
    print(json.dumps(result))
print(json.dumps(summary))
