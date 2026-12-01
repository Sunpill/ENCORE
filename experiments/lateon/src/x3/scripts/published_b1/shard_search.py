"""Retrieve the top-k of ONE PLAID shard and dump the hits.

Splitting search per shard is what lets the pipeline delete a shard index as soon as it has been
searched, so peak disk stays at one shard instead of a whole corpus index. Scoring is unchanged:
merge_score.py reproduces the same max-over-shards merge that lateon_index_shards.py does in one
process.
"""
import argparse, json, time
from pathlib import Path

QUALITY400 = Path('/encore/runs/campaign_0915/quality')
SNAP = next(iter(Path('/encore/base/hf_cache/hub/models--lightonai--LateOn/snapshots').iterdir()))

ap = argparse.ArgumentParser()
ap.add_argument('dataset')
ap.add_argument('shard_folder', type=Path)
ap.add_argument('out', type=Path)
ap.add_argument('--nbits', type=int, required=True)
ap.add_argument('--k-shard', type=int, default=100)
a = ap.parse_args()

import torch
from pylate import indexes, models, retrieve

t0 = time.time()
qids = json.loads((QUALITY400 / a.dataset / 'query_ids.json').read_text())
qtext = json.loads((QUALITY400 / a.dataset / 'query_texts.json').read_text())
model = models.ColBERT(model_name_or_path=str(SNAP), device='cuda')
model.eval()
with torch.inference_mode():
    q = model.encode([qtext[x] for x in qids], batch_size=32, is_query=True,
                     show_progress_bar=False, convert_to_numpy=True)
del model
torch.cuda.empty_cache()

index = indexes.PLAID(index_folder=str(a.shard_folder), index_name='lateon', override=False,
                      nbits=a.nbits, low_memory=True)
hits = retrieve.ColBERT(index=index).retrieve(queries_embeddings=q, k=a.k_shard)
payload = {qid: [[h['id'], float(h['score'])] for h in per] for qid, per in zip(qids, hits)}
tmp = a.out.with_name(a.out.name + '.tmp')
tmp.write_text(json.dumps(payload))
tmp.replace(a.out)
print(json.dumps(dict(shard_folder=str(a.shard_folder), nbits=a.nbits, queries=len(qids),
                      k_shard=a.k_shard, seconds=round(time.time() - t0, 1))), flush=True)
