"""Phase 1: encode the k-means training sample with LateOn (pylate env).

Sampling rule and sample size are the ColBERTv2 native pipeline's: 16*sqrt(n_docs) rows drawn
without replacement from a seeded Generator, then sorted. faiss lives in a different venv, so the
sample is handed over on disk and trained by train_codec.py.
"""
import argparse
import json
import math
from pathlib import Path
import time

import numpy as np

from lateon_common import DATA, corpus_rows, lateon_model, model_identity, save, sha, status


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--dataset', required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--seed', type=int, default=20260915)
    p.add_argument('--batch-size', type=int, default=64)
    p.add_argument('--sample-docs', type=int, default=0)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    stats = json.loads((DATA / args.dataset / '_stats.json').read_text())
    n_docs = stats['n_docs']
    rng = np.random.default_rng(args.seed)
    sample_size = min(n_docs, args.sample_docs or int(16 * math.sqrt(n_docs)))
    rows = np.sort(rng.choice(n_docs, sample_size, replace=False))
    np.save(args.out / 'sample_doc_rows.npy', rows)
    selected = set(rows.tolist())
    import torch
    model = lateon_model()
    started = time.time()
    arrays, lengths = [], []
    # One "chunk" per 4096 selected docs purely to bound the encode batch bookkeeping.
    buf_ids, buf_texts = [], []
    path = DATA / args.dataset / 'docs_ordered.jsonl'

    def flush():
        if not buf_texts:
            return
        with torch.inference_mode():
            emb = model.encode(buf_texts, batch_size=args.batch_size, is_query=False,
                               show_progress_bar=False, convert_to_numpy=True)
        for v in emb:
            arrays.append(np.asarray(v, dtype=np.float16))
            lengths.append(len(v))
        buf_ids.clear()
        buf_texts.clear()
        status(args.out, 'sample_encoding', sample_docs=len(lengths), target_docs=int(sample_size),
               tokens=int(sum(lengths)), elapsed_s=round(time.time() - started, 1))

    with path.open(encoding='utf-8') as f:
        for row, line in enumerate(f):
            if row > int(rows[-1]):
                break
            if row not in selected:
                continue
            item = json.loads(line)
            buf_ids.append(item['id'])
            buf_texts.append(item['t'])
            if len(buf_texts) >= 4096:
                flush()
    flush()
    assert len(lengths) == sample_size, (len(lengths), sample_size)
    sample = np.concatenate(arrays)
    assert sample.shape == (int(sum(lengths)), 128), sample.shape
    np.save(args.out / 'sample_tokens_fp16.npy', sample)
    np.save(args.out / 'sample_doclens.npy', np.array(lengths, dtype=np.int32))
    save(args.out / 'SAMPLE_COMPLETE.json', dict(
        dataset=args.dataset, n_docs=n_docs, sample_docs=int(sample_size),
        sample_tokens=int(sample.shape[0]), mean_tokens_per_sample_doc=float(np.mean(lengths)),
        seed=args.seed, batch_size=args.batch_size, model=model_identity(),
        sample_doc_rows_sha256=sha(args.out / 'sample_doc_rows.npy'),
        sample_tokens_sha256=sha(args.out / 'sample_tokens_fp16.npy'),
        elapsed_s=time.time() - started))
    status(args.out, 'sample_complete', sample_tokens=int(sample.shape[0]))


if __name__ == '__main__':
    main()
