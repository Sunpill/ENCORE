"""PACMANN 768-dimensional inputs for MS MARCO: the same normalized DenseOn FP32 embeddings under COURIER's
full orthogonal rotation (no dimensionality reduction), written as fvecs, as for NQ in
efficient_followup_0917/baselines_v3/inputs."""
import json, sys
from pathlib import Path
import numpy as np

BASE = Path('/encore/runs/eval_0916/quality_campaign_1789487160/fresh_climate-fever/sweep_prepared')
out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
meta = json.loads((BASE / 'prepared.done.json').read_text())
n, d = meta['N'], 768
x = np.memmap(BASE / 'vectors_pca.f32', dtype='<f4', mode='r', shape=(n, d))
q = np.fromfile(BASE / 'queries_pca.f32', dtype='<f4').reshape(400, d)


def fvecs(path, arr):
    with open(path, 'wb') as f:
        for i in range(0, len(arr), 200000):
            block = np.asarray(arr[i:i + 200000], dtype='<f4')
            rows = np.empty((len(block), d + 1), dtype='<i4')
            rows[:, 0] = d
            rows[:, 1:] = block.view('<i4')
            rows.tofile(f)


fvecs(out / 'pacmann_documents.fvecs', x)
fvecs(out / 'pacmann_queries.fvecs', q)
(out / 'COMPLETE.json').write_text(json.dumps(dict(documents=n, queries=400, dimension=d, source=str(BASE))))
print('done', n)
