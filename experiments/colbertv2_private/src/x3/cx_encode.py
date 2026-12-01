"""Encode worker: encode each claimed chunk ONCE and compress it against every codebook.

Encoding (published Encoder, batches of 32 consecutive documents, AMP fp16) does not depend on the
codebook, so one pass serves all three runs. Per chunk and per codebook the published steps are
  vectors  = concatenate(fp16 arrays).astype(float32)
  codes    = build_native_index.nearest(faiss GpuIndexFlatIP(useFloat16), vectors)      [published function]
  residual = vectors - centroids[codes]
  packed   = native_common.pack_residual(residual, cutoffs, bits)
The last two run on the GPU here (exact float32 subtraction, exact comparisons, integer packing).
The GPU packer is asserted equal to the published CPU function on every worker's first chunk.
Chunks are claimed with O_EXCL files, so workers can be added while a corpus is running.
A codebook named 'pub' is check-only (nothing written). --published-check NAME compares that
codebook's chunk bytes with the published chunk hashes (valid when its codec equals the published one).
"""
import argparse
import io
import json
import os
from pathlib import Path
import shutil
import time

import numpy as np

from cx_common import (DATA, PUBLISHED_INDEX, assert_floor, doc_maxlen, free_gib, gpu_placement, numerics,
                       published_modules, query_maxlen, read, save, sha, sha_bytes)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--dataset', required=True)
    p.add_argument('--root', type=Path, required=True, help='work/<dataset>')
    p.add_argument('--worker', required=True, help='label, unique per worker')
    p.add_argument('--codec', action='append', required=True, help='name=path/to/codec.npz ; name pub is check-only')
    p.add_argument('--published-check', default='', help='codec name whose bytes must equal the published chunks')
    p.add_argument('--chunk-docs', type=int, default=8192)
    p.add_argument('--batch-size', type=int, default=32)
    p.add_argument('--chunks', type=int, nargs='*', help='explicit chunk list (tests)')
    args = p.parse_args()
    import torch
    B, N = published_modules()
    numerics(4)
    device = 'cuda:0'
    offsets = np.load(args.root / 'chunk_offsets.npy')
    n_chunks = len(offsets) - 1
    n_docs = read(DATA / args.dataset / '_stats.json')['n_docs']
    order = list(range(n_chunks)) if args.chunks is None else list(args.chunks)
    logs, claims = args.root / 'encode_logs', args.root / 'claims'
    logs.mkdir(exist_ok=True)
    claims.mkdir(exist_ok=True)
    encoder = N.Encoder(doc_maxlen=doc_maxlen(args.dataset), query_maxlen=query_maxlen(args.dataset))
    gpu_placement(logs, f'w{args.worker}')
    manifest = {c['chunk']: c for c in read(PUBLISHED_INDEX[args.dataset] / 'chunks_manifest.json')}
    published_codec = sha(PUBLISHED_INDEX[args.dataset] / 'codec.npz')
    codecs = []
    for item in args.codec:
        name, path = item.split('=', 1)
        codec = dict(np.load(path))
        index, resource = B.gpu_flat(codec['centroids'])
        entry = dict(name=name, path=path, sha256=sha(path), codec=codec, index=index, resource=resource,
                     centroids=torch.from_numpy(np.ascontiguousarray(codec['centroids'])).to(device),
                     cutoffs={b: torch.from_numpy(codec[f'cutoffs_b{b}']).to(device) for b in (1, 2)})
        entry['check'] = name == 'pub' or name == args.published_check
        if entry['check']:
            assert entry['sha256'] == published_codec, (name, 'is not the published codec')
        if name == 'pub':
            (args.root / 'pubcheck').mkdir(exist_ok=True)
        else:
            entry['chunks'] = args.root / name / 'index' / 'chunks'
            entry['chunks'].mkdir(parents=True, exist_ok=True)
        codecs.append(entry)
    weights8 = torch.tensor([128, 64, 32, 16, 8, 4, 2, 1], device=device, dtype=torch.int64)

    def pack(vectors_t, entry, codes_t, bits):
        shifts = torch.arange(bits, device=device, dtype=torch.int64)
        out = []
        for s in range(0, len(vectors_t), 131072):
            residual = vectors_t[s:s + 131072] - entry['centroids'][codes_t[s:s + 131072]]
            labels = (residual.unsqueeze(-1) > entry['cutoffs'][bits]).sum(-1)
            flat = ((labels.unsqueeze(-1) >> shifts) & 1).reshape(len(labels), 16 * bits, 8)
            out.append((flat * weights8).sum(-1).to(torch.uint8))
        return torch.cat(out).cpu().numpy()

    def done(entry, c):
        if entry['name'] == 'pub':
            return (args.root / 'pubcheck' / f'{c:06d}.json').exists()
        return (entry['chunks'] / f'{c:06d}' / 'WORKER_DONE.json').exists()

    def claim(c):
        try:
            descriptor = os.open(claims / f'{c:06d}', os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o660)
        except FileExistsError:
            return False
        with os.fdopen(descriptor, 'w') as stream:
            json.dump(dict(pid=os.getpid(), worker=args.worker, chunk=c, time=time.time()), stream)
        return True

    started, produced, first = time.time(), 0, True
    corpus = (DATA / args.dataset / 'docs_ordered.jsonl').open('rb')
    for c in order:
        if all(done(e, c) for e in codecs) or not claim(c):
            continue
        assert_floor(args.root)
        t0 = time.time()
        corpus.seek(int(offsets[c]))
        blob = corpus.read(int(offsets[c + 1] - offsets[c]))
        docs = [json.loads(line) for line in blob.split(b'\n') if line]
        rows = [int(d['i']) for d in docs]
        expect = list(range(c * args.chunk_docs, min(n_docs, (c + 1) * args.chunk_docs)))
        assert rows == expect, (c, rows[:2], expect[:2], len(rows), len(expect))
        ids, texts = [d['id'] for d in docs], [d['t'] for d in docs]
        del docs, blob
        arrays = []
        for i in range(0, len(texts), args.batch_size):
            arrays.extend(encoder.encode(texts[i:i + args.batch_size]))
        t1 = time.time()
        vectors = np.concatenate(arrays).astype(np.float32)
        lengths = np.array([len(x) for x in arrays], dtype=np.uint16)
        del arrays
        assert int(lengths.sum()) == len(vectors)
        buffer = io.BytesIO()
        np.save(buffer, lengths)
        doclens_bytes = buffer.getvalue()
        ids_bytes = json.dumps(ids, indent=2, allow_nan=False).encode()
        vectors_t = torch.from_numpy(vectors).to(device)
        equal_published = None
        for entry in codecs:
            if done(entry, c):
                continue
            codes = B.nearest(entry['index'], vectors)
            codes_t = torch.from_numpy(codes.astype(np.int64)).to(device)
            packed = {bits: pack(vectors_t, entry, codes_t, bits) for bits in (1, 2)}
            del codes_t
            if first:
                residual = vectors - entry['codec']['centroids'][codes]
                for bits in (1, 2):
                    reference = N.pack_residual(residual, entry['codec'][f'cutoffs_b{bits}'], bits)
                    assert reference.dtype == packed[bits].dtype and np.array_equal(reference, packed[bits]), \
                        ('GPU packer differs from published pack_residual', entry['name'], c, bits)
                del residual
            payload = {'codes.u32': codes.astype('<u4').tobytes(), 'doc_ids.json': ids_bytes,
                       'doclens.npy': doclens_bytes, 'residual_b1.u8': packed[1].tobytes(),
                       'residual_b2.u8': packed[2].tobytes()}
            files = {name: dict(bytes=len(data), sha256=sha_bytes(data)) for name, data in payload.items()}
            record = dict(chunk=c, first_doc=expect[0], documents=len(ids), tokens=len(vectors), files=files,
                          codec=entry['name'], codec_sha256=entry['sha256'], worker=args.worker,
                          packer_verified_against_published=bool(first))
            if entry['check']:
                theirs = manifest[c]
                same = {name: files[name] == theirs['files'][name] for name in files}
                record['published'] = dict(first_doc=theirs['first_doc'], documents=theirs['documents'],
                                           tokens=theirs['tokens'], first_token=theirs['first_token'],
                                           files_equal=same, all_equal=all(same.values()))
                equal_published = record['published']['all_equal']
                if not equal_published:
                    base = PUBLISHED_INDEX[args.dataset] / 'chunks' / f'{c:06d}'
                    detail = dict(doclens_equal=bool(np.array_equal(np.load(base / 'doclens.npy'), lengths)))
                    if theirs['tokens'] == len(vectors) and detail['doclens_equal']:
                        old = np.fromfile(base / 'codes.u32', dtype='<u4')
                        detail['codes_different'] = int((old != codes).sum())
                        for bits in (1, 2):
                            old = np.fromfile(base / f'residual_b{bits}.u8', dtype=np.uint8).reshape(-1, 16 * bits)
                            detail[f'residual_b{bits}_rows_different'] = int(np.any(old != packed[bits], axis=1).sum())
                    record['published']['difference'] = detail
            if entry['name'] == 'pub':
                save(args.root / 'pubcheck' / f'{c:06d}.json', record)
            else:
                temp = entry['chunks'] / f'.tmp_{c:06d}_{os.getpid()}'
                if temp.exists():
                    shutil.rmtree(temp)
                temp.mkdir()
                for name, data in payload.items():
                    (temp / name).write_bytes(data)
                save(temp / 'WORKER_DONE.json', record)
                os.replace(temp, entry['chunks'] / f'{c:06d}')
            del packed, payload
        del vectors_t, vectors
        torch.cuda.empty_cache()
        first = False
        produced += 1
        print(json.dumps(dict(worker=args.worker, chunk=c, documents=len(ids), tokens=int(lengths.sum()),
                              encode_s=round(t1 - t0, 2), compress_s=round(time.time() - t1, 2),
                              equal_published=equal_published, done=produced,
                              elapsed_s=round(time.time() - started, 1),
                              free_gib=round(free_gib(args.root), 1))), flush=True)
    save(logs / f'worker_{args.worker}_{os.getpid()}.done',
         dict(worker=args.worker, produced=produced, seconds=time.time() - started,
              cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES')))
    print(json.dumps(dict(worker=args.worker, complete=True, produced=produced)), flush=True)


if __name__ == '__main__':
    main()
