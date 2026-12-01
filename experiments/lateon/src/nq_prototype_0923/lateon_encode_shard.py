"""Encode one shard of a corpus with LateOn and write chunk files for the indexer.

Chunk c = row // 25000; shard s owns the chunks with c % shards == s, so the indexer can consume
chunks in global order. Each chunk is written to a .tmp file and renamed, so a partial file is
never visible to the indexer.
"""
import argparse, json, os, time
from pathlib import Path

DATA = Path('/encore/base/encbench/data')
SNAP = next(iter(Path('/encore/base/hf_cache/hub/models--lightonai--LateOn/snapshots').iterdir()))
CHUNK = 25000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('dataset')
    ap.add_argument('out', type=Path)
    ap.add_argument('--shard', type=int, required=True)
    ap.add_argument('--shards', type=int, required=True)
    ap.add_argument('--limit', type=int)
    ap.add_argument('--batch-size', type=int, default=64)
    args = ap.parse_args()
    import numpy as np
    import torch
    from pylate import models

    args.out.mkdir(parents=True, exist_ok=True)
    model = models.ColBERT(model_name_or_path=str(SNAP), device='cuda')
    model.eval()
    started = time.time()
    done = 0

    def emit(chunk_index, ids, texts):
        nonlocal done
        with torch.inference_mode():
            emb = model.encode(texts, batch_size=args.batch_size, is_query=False,
                               show_progress_bar=False, convert_to_numpy=True)
        lens = np.array([len(v) for v in emb], dtype=np.int32)
        flat = np.concatenate([v.astype(np.float16) for v in emb], axis=0)
        path = args.out / ('chunk_%06d.npz' % chunk_index)
        tmp = args.out / ('chunk_%06d.tmp.npz' % chunk_index)
        np.savez(tmp, ids=np.array(ids), lens=lens, flat=flat)
        os.replace(tmp, path)
        done += len(ids)
        print(json.dumps(dict(shard=args.shard, chunk=chunk_index, done=done,
                              docs_per_second=round(done / (time.time() - started), 1))), flush=True)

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
    (args.out / ('shard_%d.done' % args.shard)).write_text(json.dumps(
        dict(shard=args.shard, documents=done, seconds=time.time() - started)))
    print(json.dumps(dict(shard=args.shard, complete=True, documents=done)), flush=True)


if __name__ == '__main__':
    main()
