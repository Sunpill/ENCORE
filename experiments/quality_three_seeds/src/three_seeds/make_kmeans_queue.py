"""Write the k-means queue. usage: make_kmeans_queue.py MODE OUT.json   (MODE = sub | legacy_nq)"""
import json
import sys
from pathlib import Path

R = Path('/encore/runs/quality_seeds_0930')
PY = '/encore/base/micromamba/envs/encbench/bin/python'
DATASETS = ['nq', 'hotpotqa', 'msmarco', 'fever', 'climate-fever', 'dbpedia']
ENV = dict(OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4', MKL_NUM_THREADS='4', CUDA_VISIBLE_DEVICES='')

mode, out = sys.argv[1], Path(sys.argv[2])
jobs = []
if mode == 'sub':
    slots = ['48-51', '52-55', '56-59', '112-115', '116-119', '120-123']
    for s in (2, 3, 1):
        for ds in DATASETS:
            d = R / 'work' / 'kmeans' / f'{ds}__sub__seed{s}'
            jobs.append(dict(name=f'kmeans__{ds}__sub__seed{s}', done=str(d / 'KMEANS.json'), env=ENV,
                             cmd=[PY, '-u', str(R / 'src/kmeans_seed.py'), ds, str(s), 'sub', str(d)]))
else:
    slots = ['48-51', '52-55', '56-59']
    for s in (1, 2, 3):
        d = R / 'work' / 'kmeans' / f'nq__legacy__seed{s}'
        jobs.append(dict(name=f'kmeans__nq__legacy__seed{s}', done=str(d / 'KMEANS.json'), env=ENV,
                         cmd=[PY, '-u', str(R / 'src/kmeans_seed.py'), 'nq', str(s), 'legacy', str(d),
                              str(R / 'work/legacy_fp16/nq')]))
out.write_text(json.dumps(dict(slots=slots, jobs=jobs), indent=1))
print(len(jobs), 'jobs', slots)
