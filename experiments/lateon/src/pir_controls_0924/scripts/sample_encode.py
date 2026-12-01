"""Encode the codebook sample rows with LateOn.

The sample rule, seed and size are taken verbatim from build_native_index.make_codebook
(campaign_0915 .../campaign_source_1789479563/quality/build_native_index.py), so the LateOn
codebook is trained on exactly the same document rows as the published ColBERTv2 NQ codebook:
default_rng(20260915).choice(n_docs, int(16*sqrt(n_docs)), replace=False), sorted.
"""
import argparse, json, math, time
from pathlib import Path

import numpy as np

DATA = Path('/encore/base/encbench/data')
SNAP = next(iter(Path('/encore/base/hf_cache/hub/models--lightonai--LateOn/snapshots').iterdir()))

ap = argparse.ArgumentParser()
ap.add_argument('dataset')
ap.add_argument('out', type=Path)
ap.add_argument('--seed', type=int, default=20260915)
ap.add_argument('--batch-size', type=int, default=64)
a = ap.parse_args()

import torch
from pylate import models

stats = json.loads((DATA / a.dataset / '_stats.json').read_text())
n_docs = stats['n_docs']
rng = np.random.default_rng(a.seed)
size = min(n_docs, int(16 * math.sqrt(n_docs)))
rows = np.sort(rng.choice(n_docs, size, replace=False))
a.out.mkdir(parents=True, exist_ok=True)
np.save(a.out / 'sample_doc_rows.npy', rows)
wanted = set(rows.tolist())
texts = []
with (DATA / a.dataset / 'docs_ordered.jsonl').open(encoding='utf-8') as f:
    for i, line in enumerate(f):
        if i in wanted:
            texts.append(json.loads(line)['t'])
assert len(texts) == size, (len(texts), size)
model = models.ColBERT(model_name_or_path=str(SNAP), device='cuda')
model.eval()
t0 = time.time()
with torch.inference_mode():
    emb = model.encode(texts, batch_size=a.batch_size, is_query=False,
                       show_progress_bar=False, convert_to_numpy=True)
lens = np.array([len(v) for v in emb], dtype=np.int32)
flat = np.concatenate([v.astype(np.float16) for v in emb], axis=0)
assert flat.shape == (int(lens.sum()), 128), flat.shape
np.savez(a.out / 'sample.npz', lens=lens, flat=flat)
print(json.dumps(dict(sample_docs=size, sample_tokens=int(lens.sum()),
                      mean_tokens=float(lens.mean()), max_tokens=int(lens.max()),
                      snapshot=str(SNAP), seconds=round(time.time() - t0, 1))), flush=True)
