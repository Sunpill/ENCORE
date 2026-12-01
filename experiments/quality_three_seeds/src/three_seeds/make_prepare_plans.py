"""Write prepare plans. Build tags:
  pub_s1            published centroids (quality/<ds>/quantizer_raw.npz), every seed as published
  sub_s1..3         centroids trained on the substitute input float16(fresh FP32), system seed s
  leg_s1..3         centroids trained on the regenerated legacy FP16 input (NQ only), system seed s
System seed s shifts every seed by s-1: sample 0, k-means 1, permutation 0, SAQ srand 20260915,
rotation-check sample 20260915.
usage: make_prepare_plans.py OUTDIR
"""
import json
import sys
from pathlib import Path

R = Path('/encore/runs/quality_seeds_0930')
Q = Path('/encore/runs/campaign_0915/quality')
DATASETS = ['nq', 'hotpotqa', 'msmarco', 'fever', 'climate-fever', 'dbpedia']

out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
for ds in DATASETS:
    root = str(R / 'work/builds' / ds)
    pub = [dict(tag='pub_s1', centroids=str(Q / ds / 'quantizer_raw.npz'), perm_seed=0, check_seed=20260915, system_seed=1)]
    sub = [dict(tag=f'sub_s{s}', centroids=str(R / f'work/kmeans/{ds}__sub__seed{s}/centroids.npy'),
                perm_seed=s - 1, check_seed=20260915 + s - 1, system_seed=s) for s in (1, 2, 3)]
    (out / f'{ds}__pub.json').write_text(json.dumps(dict(dataset=ds, out=root, builds=pub), indent=1))
    (out / f'{ds}__sub.json').write_text(json.dumps(dict(dataset=ds, out=root, builds=sub), indent=1))
    (out / f'{ds}__pubsub.json').write_text(json.dumps(dict(dataset=ds, out=root, builds=pub + sub), indent=1))
leg = [dict(tag=f'leg_s{s}', centroids=str(R / f'work/kmeans/nq__legacy__seed{s}/centroids.npy'),
            perm_seed=s - 1, check_seed=20260915 + s - 1, system_seed=s) for s in (1, 2, 3)]
(out / 'nq__leg.json').write_text(json.dumps(dict(dataset='nq', out=str(R / 'work/builds/nq'), builds=leg), indent=1))
print(sorted(p.name for p in out.iterdir()))
