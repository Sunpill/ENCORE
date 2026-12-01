"""Regenerate the deleted legacy FP16 DenseOn chunks (the k-means training input of the published build).

The legacy chunks (sk_chunks/<ds>, hotpotqa_chunks, ...) were removed by cleanup_20260928.sh.
Their sha256 survive in quality/<ds>/input_manifest.json. This script repeats the legacy call of
sketch_ce_any.py (2026-08-18, plir_encbench env, one L40S):
    model.encode(texts_of_chunk, prompt='document: ', batch_size=256, convert_to_numpy=True,
                 normalize_embeddings=True).astype(np.float16)
and accepts a chunk only if its sha256 equals the manifest's. Resumable: one marker per chunk.
usage: legacy_encode.py DATASET OUTDIR
"""
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

Q = Path('/encore/runs/campaign_0915/quality')
SNAP = '/encore/base/hf_cache/hub/models--lightonai--DenseOn/snapshots/cb9947ebccb33862d24e3c7ca2edb25e51acd887'
CHUNK = 25000
FLOOR = 80 << 30
OWN_UUID = 'GPU-4ed2b07d-8b87-040c-7d41-069f56a7e760'


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def main():
    ds, out = sys.argv[1], Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    man = json.loads((Q / ds / 'input_manifest.json').read_text())
    n, n_ch = man['N'], len(man['chunks'])
    assert n_ch == (n + CHUNK - 1) // CHUNK
    uuid = 'GPU-' + str(torch.cuda.get_device_properties(0).uuid)
    assert uuid == OWN_UUID, uuid
    model = SentenceTransformer(SNAP, device='cuda:0')
    prefix = (model.prompts or {}).get('document')
    assert prefix == 'document: ' and model.max_seq_length == 512
    log = out / 'CHUNKS.jsonl'
    done = {c for c in range(n_ch) if (out / f'done_{c:06d}').exists() and (out / f'emb_{c:06d}.npy').exists()}
    print(json.dumps(dict(dataset=ds, N=n, chunks=n_ch, already_done=len(done), gpu=uuid, pid=os.getpid())), flush=True)
    started = time.time()
    buf, cur = [], 0

    def flush(c, texts):
        if c in done:
            return
        assert shutil.disk_usage(out).free > FLOOR, 'free space below the 80 GiB floor; stopping'
        t0 = time.time()
        e = model.encode(texts, prompt=prefix, batch_size=256, show_progress_bar=False,
                         convert_to_numpy=True, normalize_embeddings=True)
        assert e.shape == (len(texts), 768) and e.dtype == np.float32
        tmp = out / f'emb_{c:06d}.tmp.npy'
        np.save(tmp, e.astype(np.float16))
        digest = sha(tmp)
        same = digest == man['chunks'][c]['sha256']
        record = dict(chunk=c, rows=len(texts), seconds=round(time.time() - t0, 1), sha256=digest,
                      legacy_sha256=man['chunks'][c]['sha256'], identical=same, finished=time.time())
        with log.open('a') as f:
            f.write(json.dumps(record) + '\n')
        if same:
            tmp.replace(out / f'emb_{c:06d}.npy')
            (out / f'done_{c:06d}').write_text(str(len(texts)))
        else:
            tmp.replace(out / f'MISMATCH_emb_{c:06d}.npy')
        print(json.dumps(record), flush=True)

    with open(man['corpus_path'], encoding='utf-8') as f:
        for i, line in enumerate(f):
            if i >= n:
                break
            c = i // CHUNK
            if c != cur:
                flush(cur, buf)
                buf, cur = [], c
            buf.append(json.loads(line)['t'] if c not in done else None)
    flush(cur, buf)
    good = sum((out / f'done_{c:06d}').exists() for c in range(n_ch))
    summary = dict(dataset=ds, N=n, chunks=n_ch, identical_chunks=good, status='PASS' if good == n_ch else 'INCOMPLETE',
                   seconds=time.time() - started, gpu=uuid, torch=torch.__version__, finished=time.time(),
                   script_sha256=sha(__file__))
    (out / 'COMPLETE.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
