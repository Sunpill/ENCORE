"""Encode one shard of a corpus with LateOn and write chunk files for the indexer.

Copied from lateon_allcorpora_0923/scripts/lateon_encode_shard.py. The encode path (model
construction, model.encode arguments, fp16 cast, chunk file format, atomic rename) is unchanged.
Additions, none of which touches an embedding:
  --max-backlog-gib   wait while the chunk files still on disk exceed this many GiB, unless the
                      chunk about to be encoded is within --guard-chunks of the oldest chunk on
                      disk (the consumer needs those first, so they are never held back)
  --consumed-dir      a chunk with a marker here was already built and deleted; skip it on resume

Chunk c = row // 25000; shard s owns the chunks with c % shards == s, so the indexer can consume
chunks in global order. Each chunk is written to a .tmp file and renamed, so a partial file is
never visible to the indexer.
"""
import argparse, json, os, shutil, time
from pathlib import Path

DATA = Path('/encore/base/encbench/data')
SNAP = Path('/encore/base/hf_cache/hub/models--lightonai--LateOn/snapshots/'
            '62911e105059585d244384c7d17826e35f669c17')
CHUNK = 25000
GIB = 1024 ** 3


def backlog(path):
    total, lowest = 0, None
    with os.scandir(path) as it:
        for entry in it:
            name = entry.name
            if not (name.startswith('chunk_') and name.endswith('.npz')) or '.tmp' in name:
                continue
            try:
                total += entry.stat().st_size
            except FileNotFoundError:
                continue  # the consumer deleted it between scandir and stat
            index = int(name[6:12])
            lowest = index if lowest is None else min(lowest, index)
    return total, lowest


def wait_for_space(path, floor_gib, max_backlog_gib, guard_chunks, shard, chunk_index):
    waited = 0
    while True:
        free = shutil.disk_usage(path).free
        held, lowest = backlog(path)
        near_front = lowest is None or chunk_index < lowest + guard_chunks
        if free >= floor_gib * GIB and (held <= max_backlog_gib * GIB or near_front):
            return waited
        if waited % 120 == 0:
            print(json.dumps(dict(shard=shard, phase='backpressure', chunk=chunk_index,
                                  waited_s=waited, free_gib=round(free / GIB, 2),
                                  backlog_gib=round(held / GIB, 2), oldest_chunk=lowest)),
                  flush=True)
        time.sleep(20)
        waited += 20


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('dataset')
    ap.add_argument('out', type=Path)
    ap.add_argument('--shard', type=int, required=True)
    ap.add_argument('--shards', type=int, required=True)
    ap.add_argument('--limit', type=int)
    ap.add_argument('--batch-size', type=int, default=64)
    ap.add_argument('--min-free-gib', type=float, default=95.0)
    ap.add_argument('--max-backlog-gib', type=float, default=45.0)
    ap.add_argument('--guard-chunks', type=int, default=36)
    ap.add_argument('--consumed-dir', type=Path)
    args = ap.parse_args()
    import numpy as np
    import torch
    from pylate import models

    assert SNAP.is_dir(), SNAP
    args.out.mkdir(parents=True, exist_ok=True)
    model = models.ColBERT(model_name_or_path=str(SNAP), device='cuda')
    model.eval()
    started = time.time()
    done = 0
    blocked = 0

    def emit(chunk_index, ids, texts):
        nonlocal done, blocked
        path = args.out / ('chunk_%06d.npz' % chunk_index)
        consumed = args.consumed_dir is not None and \
            (args.consumed_dir / ('chunk_%06d' % chunk_index)).exists()
        if path.exists() or consumed:
            done += len(ids)
            return
        blocked += wait_for_space(args.out, args.min_free_gib, args.max_backlog_gib,
                                  args.guard_chunks, args.shard, chunk_index)
        with torch.inference_mode():
            emb = model.encode(texts, batch_size=args.batch_size, is_query=False,
                               show_progress_bar=False, convert_to_numpy=True)
        lens = np.array([len(v) for v in emb], dtype=np.int32)
        flat = np.concatenate([v.astype(np.float16) for v in emb], axis=0)
        tmp = args.out / ('chunk_%06d.tmp.npz' % chunk_index)
        np.savez(tmp, ids=np.array(ids), lens=lens, flat=flat)
        os.replace(tmp, path)
        done += len(ids)
        print(json.dumps(dict(shard=args.shard, chunk=chunk_index, done=done,
                              tokens=int(lens.sum()),
                              docs_per_second=round(done / (time.time() - started), 1),
                              blocked_s=blocked)), flush=True)

    ids, texts, current = [], [], None
    with (DATA / args.dataset / 'docs_ordered.jsonl').open(encoding='utf-8') as f:
        for row, line in enumerate(f):
            if args.limit and row >= args.limit:
                break
            c = row // CHUNK
            if c % args.shards != args.shard:
                continue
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
    (args.out.parent / ('encoder_%d.done' % args.shard)).write_text(json.dumps(
        dict(shard=args.shard, documents=done, seconds=time.time() - started, blocked_s=blocked,
             cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'))))
    print(json.dumps(dict(shard=args.shard, complete=True, documents=done,
                          seconds=round(time.time() - started, 1), blocked_s=blocked)), flush=True)


if __name__ == '__main__':
    main()
