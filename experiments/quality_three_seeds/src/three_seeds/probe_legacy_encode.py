"""Can a deleted legacy FP16 chunk be regenerated bit for bit?

Legacy call (sketch_ce_any.py, 2026-08-18, plir_encbench env, one L40S per worker):
    model = SentenceTransformer('lightonai/DenseOn', device='cuda:0')
    E = model.encode(texts, prompt='document: ', batch_size=256, show_progress_bar=False,
                     convert_to_numpy=True, normalize_embeddings=True)
    np.save(path, E.astype(np.float16))
The sha256 of every legacy chunk survives in quality/<ds>/input_manifest.json.
usage: probe_legacy_encode.py DATASET BATCH CHUNK [CHUNK ...]
"""
import hashlib
import io
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

Q = Path('/encore/runs/campaign_0915/quality')
SNAP = '/encore/base/hf_cache/hub/models--lightonai--DenseOn/snapshots/cb9947ebccb33862d24e3c7ca2edb25e51acd887'
CHUNK = 25000

ds, batch = sys.argv[1], int(sys.argv[2])
chunks = [int(v) for v in sys.argv[3:]]
man = json.loads((Q / ds / 'input_manifest.json').read_text())
need = {}
for c in chunks:
    for row in range(c * CHUNK, min(man['N'], (c + 1) * CHUNK)):
        need[row] = None
last = max(need)
with open(man['corpus_path'], encoding='utf-8') as f:
    for i, line in enumerate(f):
        if i in need:
            need[i] = json.loads(line)['t']
        if i > last:
            break
print('gpu', torch.cuda.get_device_name(0), 'uuid GPU-' + str(torch.cuda.get_device_properties(0).uuid),
      'tf32 matmul', torch.backends.cuda.matmul.allow_tf32, 'cudnn', torch.backends.cudnn.allow_tf32, flush=True)
model = SentenceTransformer(SNAP, device='cuda:0')
prefix = (model.prompts or {}).get('document')
print('prefix', repr(prefix), 'max_seq_length', model.max_seq_length, flush=True)
for c in chunks:
    rows = list(range(c * CHUNK, min(man['N'], (c + 1) * CHUNK)))
    t0 = time.time()
    E = model.encode([need[i] for i in rows], prompt=prefix or None, batch_size=batch, show_progress_bar=False,
                     convert_to_numpy=True, normalize_embeddings=True)
    buf = io.BytesIO()
    np.save(buf, E.astype(np.float16))
    digest = hashlib.sha256(buf.getvalue()).hexdigest()
    ref = man['chunks'][c]['sha256']
    print(json.dumps(dict(dataset=ds, chunk=c, rows=len(rows), batch=batch, seconds=round(time.time() - t0, 1),
                          regenerated_sha256=digest, legacy_sha256=ref, identical=digest == ref)), flush=True)
