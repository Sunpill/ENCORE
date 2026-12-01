"""Phase 3: encode + quantize one shard of chunks (pylate env, one GPU, selected by UUID).

Chunk c owns rows [c*chunk_docs, (c+1)*chunk_docs); shard s owns the chunks with c % shards == s,
so every chunk's first_doc is fixed by arithmetic and the shards never need to agree on anything.
first_token is global and is filled in later by assemble_manifest.py.

Nearest-centroid assignment is a torch fp16 inner-product argmax rather than faiss
GpuIndexFlatIP(useFloat16=True); faiss-gpu is not installed in the pylate env. Both compute the
same inner products in fp16, so only exact ties can differ.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time

import numpy as np

from lateon_common import (DATA, GIB, corpus_rows, free_gib, lateon_model, pack_residual, save,
                           sha)


def placement(out, shard, want):
    rows = subprocess.run(['nvidia-smi', '--query-compute-apps=pid,gpu_uuid',
                           '--format=csv,noheader'], capture_output=True, text=True).stdout
    mine = [r for r in rows.splitlines() if r.strip().startswith(str(os.getpid()))]
    save(out / f'GPU_PLACEMENT_shard{shard}.json',
         dict(requested=want, pid=os.getpid(), rows=mine, all_compute_apps=rows.splitlines()))
    assert mine and want and want in mine[0], (want, mine, rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--dataset', required=True)
    p.add_argument('--index', type=Path, required=True)
    p.add_argument('--codec', type=Path, required=True)
    p.add_argument('--shard', type=int, required=True)
    p.add_argument('--shards', type=int, required=True)
    p.add_argument('--chunk-docs', type=int, default=8192)
    p.add_argument('--batch-size', type=int, default=64)
    p.add_argument('--assign-batch', type=int, default=8192)
    p.add_argument('--min-free-gib', type=float, default=25.0)
    p.add_argument('--limit', type=int)
    args = p.parse_args()
    chunks_dir = args.index / 'chunks'
    chunks_dir.mkdir(parents=True, exist_ok=True)
    logs = args.index / 'shard_logs'
    logs.mkdir(exist_ok=True)
    import torch
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    codec = dict(np.load(args.codec))
    centroids = codec['centroids']
    cells = len(centroids)
    device = 'cuda'
    cent_t = torch.from_numpy(np.ascontiguousarray(centroids)).to(device).half().t().contiguous()
    model = lateon_model(device)
    placement(logs, args.shard, os.environ.get('CUDA_VISIBLE_DEVICES', ''))
    started = time.time()
    blocked = 0.0
    produced = 0

    def assign(vectors):
        codes = np.empty(len(vectors), dtype=np.uint32)
        for start in range(0, len(vectors), args.assign_batch):
            block = torch.from_numpy(vectors[start:start + args.assign_batch]).to(device).half()
            codes[start:start + args.assign_batch] = (block @ cent_t).argmax(1).to(torch.int32).cpu().numpy()
        assert codes.max() < cells
        return codes

    for c, rows, ids, texts in corpus_rows(args.dataset, args.chunk_docs,
                                           keep=lambda c: c % args.shards == args.shard,
                                           limit=args.limit):
        target = chunks_dir / f'{c:06d}'
        if (target / 'DONE.json').exists():
            produced += 1
            continue
        while free_gib(chunks_dir) < args.min_free_gib:
            if blocked % 120 == 0:
                print(json.dumps(dict(shard=args.shard, phase='backpressure', waited_s=blocked,
                                      free_gib=round(free_gib(chunks_dir), 2))), flush=True)
            time.sleep(20)
            blocked += 20
        assert rows[0] == c * args.chunk_docs and rows == list(range(rows[0], rows[0] + len(rows)))
        with torch.inference_mode():
            emb = model.encode(texts, batch_size=args.batch_size, is_query=False,
                               show_progress_bar=False, convert_to_numpy=True)
        lengths = np.array([len(v) for v in emb], dtype=np.uint16)
        assert len(lengths) == len(ids)
        vectors = np.concatenate([np.asarray(v, dtype=np.float16) for v in emb]).astype(np.float32)
        assert len(vectors) == int(lengths.sum())
        codes = assign(vectors)
        residual = vectors - centroids[codes]
        del vectors
        temp = chunks_dir / f'.tmp_{c:06d}'
        if temp.exists():
            for f in temp.iterdir():
                f.unlink()
            temp.rmdir()
        temp.mkdir()
        np.save(temp / 'doclens.npy', lengths)
        codes.astype('<u4').tofile(temp / 'codes.u32')
        for bits in (1, 2):
            pack_residual(residual, codec[f'cutoffs_b{bits}'], bits).tofile(temp / f'residual_b{bits}.u8')
        save(temp / 'doc_ids.json', ids)
        del residual
        record = dict(chunk=c, first_doc=int(rows[0]), documents=len(ids), tokens=int(lengths.sum()),
                      doclens_min=int(lengths.min()), doclens_max=int(lengths.max()),
                      files={f.name: dict(bytes=f.stat().st_size, sha256=sha(f))
                             for f in sorted(temp.iterdir()) if f.is_file()})
        save(temp / 'DONE.json', record)
        os.replace(temp, target)
        produced += 1
        print(json.dumps(dict(shard=args.shard, chunk=c, chunks_done=produced,
                             tokens=record['tokens'], free_gib=round(free_gib(chunks_dir), 1),
                             elapsed_s=round(time.time() - started, 1), blocked_s=blocked)), flush=True)
    save(logs / f'shard_{args.shard}.done',
         dict(shard=args.shard, chunks=produced, seconds=time.time() - started, blocked_s=blocked,
              cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES')))
    print(json.dumps(dict(shard=args.shard, complete=True, chunks=produced,
                          seconds=round(time.time() - started, 1))), flush=True)


if __name__ == '__main__':
    main()
