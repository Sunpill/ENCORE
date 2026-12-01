"""Regenerate the published legacy FP16 DenseOn chunks of several corpora, sharded over GPUs.

Repeats the legacy call (sketch_ce_any.py, climate_rescue_sweep.py, bench/encwork.py):
    model.encode(chunk_texts, prompt='document: ', batch_size=B, convert_to_numpy=True,
                 normalize_embeddings=True).astype(np.float16)  -> np.save
with the DenseOn snapshot cb9947eb, chunks of 25,000 documents in corpus order.

A chunk is ACCEPTED ONLY IF its sha256 equals the value in quality/<ds>/input_manifest.json.
The batch size is the one unknown of the legacy call and is not uniform: the probe found 256 for
hotpotqa/fever/dbpedia, 128 for msmarco, and BOTH inside climate-fever (chunk 0 at 128, chunk 216 at
256 - that corpus was filled in by two runs). So each chunk tries the candidate batch sizes in order
and keeps the first one that reproduces the published bytes; a chunk that no candidate reproduces is
recorded as MISMATCH and left for the finalizer to report.

Worker r of n handles the chunks with c %% n == r, corpus by corpus in the given order, so corpora
complete progressively and the pipeline can start on one while later ones are still encoding.
Resumable: one done marker per chunk.
usage: legacy_encode_shard.py CONFIG.json RANK NWORKERS OUTROOT
CONFIG: {"order": [ds...], "batches": {ds: [B...]}}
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
ALLOWED = {'GPU-044b7ef2-7bca-5f9f-f195-1fe391e7c57b', 'GPU-83e09a0c-9f4d-4c2c-e224-c56893d4796e',
           'GPU-2e66e161-cfbb-9bba-06d6-f272f37dbc68', 'GPU-5f7b28a5-501a-06c6-f0c2-8deef48d2abe',
           'GPU-4ed2b07d-8b87-040c-7d41-069f56a7e760'}


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def main():
    config = json.loads(Path(sys.argv[1]).read_text())
    rank, workers, root = int(sys.argv[2]), int(sys.argv[3]), Path(sys.argv[4])
    uuid = 'GPU-' + str(torch.cuda.get_device_properties(0).uuid)
    assert uuid in ALLOWED, uuid
    model = SentenceTransformer(SNAP, device='cuda:0')
    prefix = (model.prompts or {}).get('document')
    assert prefix == 'document: ' and model.max_seq_length == 512
    print(json.dumps(dict(rank=rank, workers=workers, gpu=uuid, pid=os.getpid(),
                          order=config['order'], batches=config['batches'])), flush=True)
    for ds in config['order']:
        out = root / ds
        out.mkdir(parents=True, exist_ok=True)
        man = json.loads((Q / ds / 'input_manifest.json').read_text())
        n, n_ch = man['N'], len(man['chunks'])
        assert n_ch == (n + CHUNK - 1) // CHUNK
        mine = [c for c in range(n_ch) if c % workers == rank]
        todo = [c for c in mine if not ((out / f'done_{c:06d}').exists() and (out / f'emb_{c:06d}.npy').exists())]
        log = out / f'CHUNKS_w{rank}.jsonl'
        print(json.dumps(dict(dataset=ds, rank=rank, mine=len(mine), todo=len(todo), N=n, chunks=n_ch)), flush=True)
        if not todo:
            continue
        pending, buf, cur = set(todo), [], 0
        started = time.time()

        def flush(c, texts):
            assert shutil.disk_usage(out).free > FLOOR, 'free space below the 80 GiB floor; stopping'
            record = None
            for b in config['batches'][ds]:
                t0 = time.time()
                e = model.encode(texts, prompt=prefix, batch_size=b, show_progress_bar=False,
                                 convert_to_numpy=True, normalize_embeddings=True)
                assert e.shape == (len(texts), 768) and e.dtype == np.float32
                tmp = out / f'emb_{c:06d}.w{rank}.tmp.npy'
                np.save(tmp, e.astype(np.float16))
                digest = sha(tmp)
                same = digest == man['chunks'][c]['sha256']
                record = dict(chunk=c, rows=len(texts), batch=b, seconds=round(time.time() - t0, 1),
                              sha256=digest, published=man['chunks'][c]['sha256'], identical=same,
                              rank=rank, finished=time.time())
                with log.open('a') as f:
                    f.write(json.dumps(record) + '\n')
                print(json.dumps(record), flush=True)
                if same:
                    tmp.replace(out / f'emb_{c:06d}.npy')
                    (out / f'done_{c:06d}').write_text(json.dumps(dict(rows=len(texts), batch=b)))
                    return
                tmp.unlink()
            (out / f'MISMATCH_{c:06d}.json').write_text(json.dumps(record))

        with open(man['corpus_path'], encoding='utf-8') as f:
            for i, line in enumerate(f):
                if i >= n:
                    break
                c = i // CHUNK
                if c != cur:
                    if cur in pending:
                        flush(cur, buf)
                        pending.discard(cur)
                    buf, cur = [], c
                    if not pending:
                        break
                if c in pending:
                    buf.append(json.loads(line)['t'])
        if cur in pending and buf:
            flush(cur, buf)
            pending.discard(cur)
        good = sum((out / f'done_{c:06d}').exists() for c in mine)
        print(json.dumps(dict(dataset=ds, rank=rank, mine=len(mine), accepted=good,
                              seconds=round(time.time() - started, 1))), flush=True)
        (out / f'WORKER_{rank}_DONE.json').write_text(json.dumps(dict(
            dataset=ds, rank=rank, mine=len(mine), accepted=good, finished=time.time())))
    print(json.dumps(dict(rank=rank, status='ALL_CORPORA_DONE')), flush=True)


if __name__ == '__main__':
    main()
