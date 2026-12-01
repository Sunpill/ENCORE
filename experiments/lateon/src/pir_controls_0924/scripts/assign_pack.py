"""Assign LateOn token embeddings to codebook cells and pack residuals into native chunk files.

This is build_native_index.finish_chunk with the encoder split out into a separate process: the
encoder (pylate, one process per GPU) writes fp16 embeddings, this worker (faiss GPU) does the
nearest-centroid assignment and the residual packing. The arithmetic is unchanged --
faiss GpuIndexFlatIP(useFloat16=True) argmax, residual = vector - centroid, pack_residual with
the codec cutoffs.

first_doc / first_token are NOT written here because chunks may be produced out of order; they
are filled in by finalize_index.py, which also writes the canonical DONE.json and
chunks_manifest.json.
"""
import argparse, json, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from native_codec import gpu_flat, nearest, pack_residual, sha

ap = argparse.ArgumentParser()
ap.add_argument('emb', type=Path, help='directory of chunk_%06d.npz from the encoders')
ap.add_argument('root', type=Path, help='native index root (holds codec.npz, chunks/)')
ap.add_argument('--lo', type=int, required=True)
ap.add_argument('--hi', type=int, required=True)
ap.add_argument('--chunk-docs', type=int, default=25000)
a = ap.parse_args()

codec = dict(np.load(a.root / 'codec.npz'))
centroids = codec['centroids']
cells = len(centroids)
index, resource = gpu_flat(centroids)
(a.root / 'chunks').mkdir(parents=True, exist_ok=True)
(a.root / 'chunkinfo').mkdir(parents=True, exist_ok=True)

for c in range(a.lo, a.hi):
    info_path = a.root / 'chunkinfo' / ('%06d.json' % c)
    if info_path.exists():
        continue
    t0 = time.time()
    with np.load(a.emb / ('chunk_%06d.npz' % c)) as data:
        ids = [str(x) for x in data['ids']]
        lens = data['lens'].astype(np.int64)
        vectors = data['flat'].astype(np.float32)
    assert len(vectors) == int(lens.sum()) and len(ids) == len(lens)
    assert lens.min() > 0 and lens.max() <= 300, (int(lens.min()), int(lens.max()))
    codes = nearest(index, vectors)
    assert codes.max() < cells
    residual = vectors - centroids[codes]
    chunk = a.root / 'chunks' / ('%06d' % c)
    tmp = a.root / 'chunks' / ('%06d.tmp' % c)
    if tmp.exists():
        for p in tmp.iterdir():
            p.unlink()
        tmp.rmdir()
    tmp.mkdir()
    np.save(tmp / 'doclens.npy', lens.astype(np.uint16))
    codes.astype('<u4').tofile(tmp / 'codes.u32')
    for bits in (1, 2):
        pack_residual(residual, codec['cutoffs_b%d' % bits], bits).tofile(tmp / ('residual_b%d.u8' % bits))
    (tmp / 'doc_ids.json').write_text(json.dumps(ids, indent=2) + '\n')
    files = {p.name: dict(bytes=p.stat().st_size, sha256=sha(p)) for p in sorted(tmp.iterdir()) if p.is_file()}
    if chunk.exists():
        for p in chunk.iterdir():
            p.unlink()
        chunk.rmdir()
    tmp.rename(chunk)
    record = dict(chunk=c, first_doc=c * a.chunk_docs, documents=len(ids), tokens=len(vectors),
                  cell_counts_sha256=None, files=files, seconds=time.time() - t0)
    info_path.write_text(json.dumps(record, indent=2) + '\n')
    print(json.dumps(dict(chunk=c, documents=len(ids), tokens=len(vectors),
                          seconds=round(time.time() - t0, 1))), flush=True)
print(json.dumps(dict(done=True, lo=a.lo, hi=a.hi)), flush=True)
