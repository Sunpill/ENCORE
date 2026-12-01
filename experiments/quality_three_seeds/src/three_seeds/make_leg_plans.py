"""Prepare plans for the legacy-input builds leg_s1..3 of the given corpora (same shape as
make_prepare_plans.py's; NQ's already exists and is not rewritten).
usage: make_leg_plans.py DATASET [DATASET ...]
"""
import json
import sys
from pathlib import Path

R = Path('/encore/runs/quality_seeds_0930')

for ds in sys.argv[1:]:
    builds = [dict(tag=f'leg_s{s}', centroids=str(R / f'work/kmeans/{ds}__legacy__seed{s}/centroids.npy'),
                   perm_seed=s - 1, check_seed=20260915 + s - 1, system_seed=s) for s in (1, 2, 3)]
    path = R / 'work/plans' / f'{ds}__leg.json'
    path.write_text(json.dumps(dict(dataset=ds, out=str(R / 'work/builds' / ds), builds=builds), indent=1))
    print(path.name, [b['tag'] for b in builds])
