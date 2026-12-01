import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import time

os.environ.update(OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
                  TOKENIZERS_PARALLELISM='false', HF_HUB_DISABLE_PROGRESS_BARS='1')

import numpy as np
import torch
from sentence_transformers import SentenceTransformer


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def save(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False))
    os.replace(temp, path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--model', required=True)
    p.add_argument('--revision', required=True)
    p.add_argument('--dataset', choices=['nq', 'msmarco'], required=True)
    p.add_argument('--shard', type=int, default=0)
    p.add_argument('--shards', type=int, default=2)
    p.add_argument('--cpu', type=int, required=True)
    p.add_argument('--limit', type=int)
    p.add_argument('--batch', type=int, default=64)
    p.add_argument('--group', default=None)
    args = p.parse_args()
    os.sched_setaffinity(0, {args.cpu})
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    data = Path('/encore/base/encbench/data') / args.dataset
    prepared = Path('/encore/runs/campaign_0915/quality/protocol_aligned/datasets') / args.dataset / 'prepared'
    meta = json.loads((prepared / 'prepared.done.json').read_text())
    count = meta['N'] if args.limit is None else min(meta['N'], args.limit)
    lo, hi = count * args.shard // args.shards, count * (args.shard + 1) // args.shards
    out = args.root / (args.group or ('smoke' if args.limit else 'encodings')) / args.dataset / f'shard{args.shard}'
    out.mkdir(parents=True, exist_ok=False)
    (out / 'OWNER.json').write_text(json.dumps(dict(pid=os.getpid(), start_ticks=Path('/proc/self/stat').read_text().split()[21],
        shard=args.shard, rows=[lo, hi], state='encoding')))
    assert shutil.disk_usage(args.root).free > (60 << 30) + (hi - lo) * 768 * 4
    start = time.time()
    model = SentenceTransformer(args.model, device='cuda:0', local_files_only=True)
    query_max_length = model.max_seq_length
    model.float()
    model.max_seq_length = 512
    vectors = np.lib.format.open_memmap(out / 'documents.npy', mode='w+', dtype=np.float32, shape=(hi-lo, 768))
    rows, texts, ids = [], [], []
    completed = 0

    def flush():
        nonlocal completed
        value = model.encode(texts, batch_size=args.batch, convert_to_numpy=True,
                             normalize_embeddings=False, show_progress_bar=False)
        assert value.dtype == np.float32 and value.shape == (len(rows), 768) and np.isfinite(value).all()
        vectors[np.asarray(rows) - lo] = value
        completed += len(rows)
        save(out / 'STATUS.json', dict(pid=os.getpid(), completed=completed, total=hi-lo, elapsed_s=time.time()-start))
        rows.clear()
        texts.clear()

    with (data / 'docs_ordered.jsonl').open() as f:
        for i, line in enumerate(f):
            if i >= hi:
                break
            if i < lo:
                continue
            row = json.loads(line)
            assert row['i'] == i
            # Official Tiptoe truncates document words before the tokenizer's 512-token limit.
            texts.append(' '.join(row['t'].split()[:512]))
            rows.append(i)
            ids.append(str(row['id']))
            if len(rows) == args.batch:
                flush()
    if rows:
        flush()
    assert completed == hi - lo
    vectors.flush()
    (out / 'doc_ids.json').write_text(json.dumps(ids))
    if args.shard == 0:
        model.max_seq_length = query_max_length
        query_ids = json.loads((prepared / 'query_ids.json').read_text())
        by_id = json.loads((prepared / 'query_texts.json').read_text())
        query_texts = [by_id[qid] for qid in query_ids]
        query_vectors = model.encode(query_texts, batch_size=args.batch, convert_to_numpy=True,
                                     normalize_embeddings=False, show_progress_bar=False)
        np.save(out / 'queries.npy', query_vectors.astype(np.float32))
    result = dict(dataset=args.dataset, model='sentence-transformers/msmarco-distilbert-base-tas-b',
                  model_revision=args.revision, row_start=lo, row_end=hi, full_documents=meta['N'],
                  sampled=bool(args.limit), document_max_tokens=512, document_word_prefix=512,
                  query_max_tokens=query_max_length, normalize=False, dtype='float32', autocast=False,
                  scope='Official Tiptoe encoder applied to shared BEIR document text and fixed 400 query cohort; new-corpus adaptation',
                  elapsed_s=time.time()-start, sources={f:sha(prepared/f) for f in ['prepared.done.json','query_ids.json','qrels.json','query_texts.json']},
                  files={p.name:dict(bytes=p.stat().st_size, sha256=sha(p)) for p in out.iterdir() if p.suffix in ['.npy']},
                  script_sha256=sha(Path(__file__)))
    save(out / 'COMPLETE.json', result)
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
