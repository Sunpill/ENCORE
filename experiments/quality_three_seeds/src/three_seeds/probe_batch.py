"""Which encode batch size reproduces a corpus's published legacy FP16 chunk, bit for bit?

The legacy chunks were not all written by the same script: sketch_ce_any.py and
climate_rescue_sweep.py used batch_size=256, while plir_encbench/bench/encwork.py (which made
msmarco's tokivf_tmp chunks) used an ADAPTIVE batch starting at 128. Everything else in the call is
identical (DenseOn snapshot cb9947eb, prompt 'document: ', normalize_embeddings=True, float16).
This probes candidate batch sizes against the sha256 recorded in quality/<ds>/input_manifest.json.
usage: probe_batch.py DATASET CHUNK[,CHUNK...] BATCH[,BATCH...] OUT.json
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


def main():
    ds = sys.argv[1]
    chunks = [int(v) for v in sys.argv[2].split(',')]
    batches = [int(v) for v in sys.argv[3].split(',')]
    out = Path(sys.argv[4])
    man = json.loads((Q / ds / 'input_manifest.json').read_text())
    n = man['N']
    want = {c: man['chunks'][c]['sha256'] for c in chunks}
    need = {}
    for c in chunks:
        for row in range(c * CHUNK, min(n, (c + 1) * CHUNK)):
            need[row] = None
    last = max(need)
    with open(man['corpus_path'], encoding='utf-8') as f:
        for i, line in enumerate(f):
            if i in need:
                need[i] = json.loads(line)['t']
            if i >= last:
                break
    uuid = 'GPU-' + str(torch.cuda.get_device_properties(0).uuid)
    model = SentenceTransformer(SNAP, device='cuda:0')
    prefix = (model.prompts or {}).get('document')
    assert prefix == 'document: ' and model.max_seq_length == 512
    result = dict(dataset=ds, N=n, chunks=chunks, batches=batches, gpu=uuid, attempts=[], match={})
    for c in chunks:
        rows = list(range(c * CHUNK, min(n, (c + 1) * CHUNK)))
        texts = [need[i] for i in rows]
        for b in batches:
            t0 = time.time()
            e = model.encode(texts, prompt=prefix, batch_size=b, show_progress_bar=False,
                             convert_to_numpy=True, normalize_embeddings=True)
            buf = io.BytesIO()
            np.save(buf, e.astype(np.float16))
            got = hashlib.sha256(buf.getvalue()).hexdigest()
            ok = got == want[c]
            result['attempts'].append(dict(chunk=c, rows=len(rows), batch=b, seconds=round(time.time() - t0, 1),
                                          sha256=got, published=want[c], identical=ok))
            print(json.dumps(result['attempts'][-1]), flush=True)
            if ok:
                result['match'][str(c)] = b
                break
    agree = sorted({b for b in result['match'].values()})
    result['status'] = 'PASS' if len(result['match']) == len(chunks) and len(agree) == 1 else 'FAIL'
    result['batch'] = agree[0] if result['status'] == 'PASS' else None
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1))
    print(json.dumps(dict(dataset=ds, status=result['status'], batch=result['batch'], match=result['match'])), flush=True)


if __name__ == '__main__':
    main()
