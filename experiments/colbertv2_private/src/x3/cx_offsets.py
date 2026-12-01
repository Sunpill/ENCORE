"""Byte offset of every chunk's first line in docs_ordered.jsonl, plus the file's sha256.

Chunk c owns rows [c*8192, (c+1)*8192), the published chunking. 8192 = 256 batches of 32, so a
worker that starts at a chunk boundary forms the same 32-document batches the published single
process formed.
"""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from cx_common import DATA, PUBLISHED_INDEX, read, save


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--dataset', required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--chunk-docs', type=int, default=8192)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    path = DATA / args.dataset / 'docs_ordered.jsonl'
    stats = read(DATA / args.dataset / '_stats.json')
    started = time.time()
    digest, offsets, lines, position = hashlib.sha256(), [0], 0, 0
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1 << 24), b''):
            digest.update(block)
            data = np.frombuffer(block, dtype=np.uint8)
            ends = np.flatnonzero(data == 10)
            # line k (0-based, global) starts right after newline k-1
            first = lines
            lines += len(ends)
            wanted = np.arange(((first // args.chunk_docs) + 1) * args.chunk_docs, lines + 1, args.chunk_docs)
            for row in wanted:
                offsets.append(position + int(ends[row - first - 1]) + 1)
            position += len(block)
    assert position == path.stat().st_size
    assert lines == stats['n_docs'], (lines, stats['n_docs'])
    chunks = (lines + args.chunk_docs - 1) // args.chunk_docs
    offsets = offsets[:chunks] + [position]
    assert len(offsets) == chunks + 1
    np.save(args.out / 'chunk_offsets.npy', np.array(offsets, dtype=np.int64))
    published = read(PUBLISHED_INDEX[args.dataset] / 'INPUTS.json')
    record = dict(dataset=args.dataset, path=str(path), bytes=position, documents=lines, chunks=chunks,
                  chunk_docs=args.chunk_docs, docs_ordered_sha256=digest.hexdigest(),
                  published_docs_ordered_sha256=published['docs_ordered_sha256'],
                  sha256_equal=digest.hexdigest() == published['docs_ordered_sha256'],
                  mtime_ns=path.stat().st_mtime_ns, published_corpus_stat=published['corpus_stat'],
                  elapsed_s=time.time() - started)
    assert record['sha256_equal'], record
    with path.open('rb') as f:
        for c in [0, 1, chunks // 2, chunks - 1]:
            f.seek(offsets[c])
            row = json.loads(f.readline())
            assert row['i'] == c * args.chunk_docs, (c, row['i'])
    save(args.out / 'OFFSETS.json', record)
    print(json.dumps(record), flush=True)


if __name__ == '__main__':
    main()
