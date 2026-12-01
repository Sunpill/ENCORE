"""Measure LateOn document token counts, encode throughput and the projected NQ index footprint."""
import json, sys, time
from pathlib import Path

SNAP = next(iter(Path('/encore/base/hf_cache/hub/models--lightonai--LateOn/snapshots').iterdir()))
CORPUS = Path('/encore/base/encbench/data/nq/docs_ordered.jsonl')
SAMPLE = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
N_NQ = 2681468

import torch
from pylate import models

model = models.ColBERT(model_name_or_path=str(SNAP), device='cuda')
model.eval()
print(json.dumps(dict(query_length=model.query_length, document_length=model.document_length,
                      dim=model[3].out_features if hasattr(model[3], 'out_features') else None)), flush=True)

docs = []
with CORPUS.open(encoding='utf-8') as f:
    for row, line in enumerate(f):
        if row >= SAMPLE:
            break
        docs.append(json.loads(line)['t'])

torch.cuda.synchronize()
start = time.perf_counter()
with torch.inference_mode():
    out = model.encode(docs, batch_size=64, is_query=False, show_progress_bar=False, convert_to_numpy=True)
torch.cuda.synchronize()
elapsed = time.perf_counter() - start

lengths = [len(v) for v in out]
dim = out[0].shape[1]
mean_tokens = sum(lengths) / len(lengths)
print(json.dumps(dict(
    sample=SAMPLE, seconds=round(elapsed, 2), docs_per_second=round(SAMPLE / elapsed, 1),
    dim=int(dim), mean_tokens=round(mean_tokens, 2), min_tokens=min(lengths), max_tokens=max(lengths),
    projected_hours_for_nq_one_gpu=round(N_NQ / (SAMPLE / elapsed) / 3600, 2),
    projected_fp16_bytes_gib=round(N_NQ * mean_tokens * dim * 2 / (1 << 30), 1),
    projected_onebit_residual_gib=round(N_NQ * mean_tokens * (4 + dim / 8) / (1 << 30), 1),
    projected_twobit_residual_gib=round(N_NQ * mean_tokens * (4 + dim / 4) / (1 << 30), 1),
    gpu_peak_gib=round(torch.cuda.max_memory_allocated() / (1 << 30), 2))), flush=True)
