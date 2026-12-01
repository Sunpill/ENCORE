"""Systematic-sample documents from each corpus and count LateOn tokens via the real encode path.
Gives a measured tokens/doc so the disk plan is arithmetic over measurement, not a guess."""
import argparse, json, time
from pathlib import Path

DATA = Path('/encore/base/encbench/data')
SNAP = next(iter(Path('/encore/base/hf_cache/hub/models--lightonai--LateOn/snapshots').iterdir()))

ap = argparse.ArgumentParser()
ap.add_argument('datasets', nargs='+')
ap.add_argument('--sample', type=int, default=4000)
ap.add_argument('--out', type=Path, required=True)
a = ap.parse_args()

import numpy as np, torch
from pylate import models
model = models.ColBERT(model_name_or_path=str(SNAP), device='cuda'); model.eval()
print('document_length', model.document_length, 'query_length', model.query_length, flush=True)

out = {}
for ds in a.datasets:
    n_docs = json.loads((DATA / ds / '_stats.json').read_text())['n_docs']
    step = max(1, n_docs // a.sample)
    texts, t0 = [], time.time()
    with (DATA / ds / 'docs_ordered.jsonl').open(encoding='utf-8') as f:
        for row, line in enumerate(f):
            if row % step == 0:
                texts.append(json.loads(line)['t'])
                if len(texts) >= a.sample:
                    break
    with torch.inference_mode():
        emb = model.encode(texts, batch_size=64, is_query=False, show_progress_bar=False, convert_to_numpy=True)
    lens = np.array([len(v) for v in emb])
    dim = int(emb[0].shape[1])
    out[ds] = dict(n_docs=n_docs, sampled=len(texts), step=step, dim=dim,
                   mean_tokens=float(lens.mean()), std=float(lens.std()),
                   p50=int(np.percentile(lens,50)), p95=int(np.percentile(lens,95)), max=int(lens.max()),
                   projected_total_tokens=float(lens.mean())*n_docs, seconds=round(time.time()-t0,1))
    print(json.dumps({ds: out[ds]}), flush=True)
a.out.write_text(json.dumps(out, indent=2))
