"""Retrieve the top-k of ONE PLAID shard and dump the hits.

Copied from lateon_allcorpora_0923/scripts/shard_search.py. The search call is unchanged
(PyLate defaults: n_ivf_probe 8, n_full_scores 8192; index opened with low_memory=True as
published). Additions: the GPU placement assertion, a pinned model snapshot path, and phase
timings in the final log line.
"""
import argparse, json, time
from pathlib import Path

QUALITY400 = Path('/encore/runs/campaign_0915/quality')
SNAP = Path('/encore/base/hf_cache/hub/models--lightonai--LateOn/snapshots/'
            '62911e105059585d244384c7d17826e35f669c17')

ap = argparse.ArgumentParser()
ap.add_argument('dataset')
ap.add_argument('shard_folder', type=Path)
ap.add_argument('out', type=Path)
ap.add_argument('--nbits', type=int, required=True)
ap.add_argument('--k-shard', type=int, default=100)
a = ap.parse_args()

import torch
from pylate import indexes, models, retrieve

from gpu_check import assert_placement

placement = assert_placement()
t0 = time.time()
qids = json.loads((QUALITY400 / a.dataset / 'query_ids.json').read_text())
qtext = json.loads((QUALITY400 / a.dataset / 'query_texts.json').read_text())
model = models.ColBERT(model_name_or_path=str(SNAP), device='cuda')
model.eval()
t1 = time.time()
with torch.inference_mode():
    q = model.encode([qtext[x] for x in qids], batch_size=32, is_query=True,
                     show_progress_bar=False, convert_to_numpy=True)
del model
torch.cuda.empty_cache()
t2 = time.time()

index = indexes.PLAID(index_folder=str(a.shard_folder), index_name='lateon', override=False,
                      nbits=a.nbits, low_memory=True)
t3 = time.time()
hits = retrieve.ColBERT(index=index).retrieve(queries_embeddings=q, k=a.k_shard)
t4 = time.time()
payload = {qid: [[h['id'], float(h['score'])] for h in per] for qid, per in zip(qids, hits)}
tmp = a.out.with_name(a.out.name + '.tmp')
tmp.write_text(json.dumps(payload))
tmp.replace(a.out)
print(json.dumps(dict(shard_folder=str(a.shard_folder), nbits=a.nbits, queries=len(qids),
                      k_shard=a.k_shard, n_ivf_probe=index._index.n_ivf_probe,
                      n_full_scores=index._index.n_full_scores, gpu=placement,
                      model_load_s=round(t1 - t0, 1), query_encode_s=round(t2 - t1, 1),
                      index_open_s=round(t3 - t2, 1), retrieve_s=round(t4 - t3, 1),
                      seconds=round(time.time() - t0, 1))), flush=True)
