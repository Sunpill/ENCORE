"""Encode a contiguous range of 25,000-document chunks with LateOn.

lateon_encode_shard.py (lateon_allcorpora_0923/scripts, copied unmodified alongside this
file) hands chunk c to encoder s when c % shards == s, which is right when several encoders feed
one consumer. Here a single GPU feeds a single consumer and the shared filesystem is the binding
constraint, so the driver encodes exactly the 18 chunks of one PLAID shard, consumes them, and
deletes them. Peak embedding footprint is one shard's window instead of the whole corpus, which
matters because another agent is exporting a 44 GiB store on the same filesystem.

Chunk boundaries, chunk size, the model, the encode call and the .npz field names are identical
to lateon_encode_shard.py, so the chunks are interchangeable with the published pipeline's.
"""
import argparse, json, os, shutil, time
from pathlib import Path

DATA = Path('/encore/base/encbench/data')
SNAP = next(iter(Path('/encore/base/hf_cache/hub/models--lightonai--LateOn/snapshots').iterdir()))
CHUNK = 25000
GIB = 1024 ** 3


def wait_for_space(path, floor_gib):
    waited = 0
    while shutil.disk_usage(path).free < floor_gib * GIB:
        if waited % 120 == 0:
            print(json.dumps(dict(phase='backpressure', waited_s=waited,
                                  free_gib=round(shutil.disk_usage(path).free / GIB, 2))), flush=True)
        time.sleep(20)
        waited += 20
    return waited


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('dataset')
    ap.add_argument('out', type=Path)
    ap.add_argument('--chunk-lo', type=int, required=True)
    ap.add_argument('--chunk-hi', type=int, required=True)
    ap.add_argument('--limit', type=int)
    ap.add_argument('--batch-size', type=int, default=64)
    ap.add_argument('--min-free-gib', type=float, default=30.0)
    args = ap.parse_args()
    import numpy as np
    import torch
    from pylate import models

    args.out.mkdir(parents=True, exist_ok=True)
    model = models.ColBERT(model_name_or_path=str(SNAP), device='cuda')
    model.eval()
    started = time.time()
    done = 0
    blocked = 0

    def emit(chunk_index, ids, texts):
        nonlocal done, blocked
        path = args.out / ('chunk_%06d.npz' % chunk_index)
        if path.exists():
            done += len(ids)
            return
        blocked += wait_for_space(args.out, args.min_free_gib)
        with torch.inference_mode():
            emb = model.encode(texts, batch_size=args.batch_size, is_query=False,
                               show_progress_bar=False, convert_to_numpy=True)
        lens = np.array([len(v) for v in emb], dtype=np.int32)
        flat = np.concatenate([v.astype(np.float16) for v in emb], axis=0)
        tmp = args.out / ('chunk_%06d.tmp.npz' % chunk_index)
        np.savez(tmp, ids=np.array(ids), lens=lens, flat=flat)
        os.replace(tmp, path)
        done += len(ids)
        print(json.dumps(dict(chunk=chunk_index, documents=len(ids), tokens=int(lens.sum()),
                              done=done, docs_per_second=round(done / (time.time() - started), 1),
                              blocked_s=blocked)), flush=True)

    lo, hi = args.chunk_lo * CHUNK, args.chunk_hi * CHUNK
    ids, texts, current = [], [], None
    with (DATA / args.dataset / 'docs_ordered.jsonl').open(encoding='utf-8') as f:
        for row, line in enumerate(f):
            if args.limit and row >= args.limit:
                break
            if row >= hi:
                break
            if row < lo:
                continue
            c = row // CHUNK
            if current is None:
                current = c
            elif c != current:
                emit(current, ids, texts)
                ids, texts, current = [], [], c
            item = json.loads(line)
            ids.append(item['id'])
            texts.append(item['t'])
        if ids:
            emit(current, ids, texts)
    print(json.dumps(dict(complete=True, chunk_lo=args.chunk_lo, chunk_hi=args.chunk_hi,
                          documents=done, seconds=round(time.time() - started, 1),
                          blocked_s=blocked,
                          cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'))), flush=True)


if __name__ == '__main__':
    main()
