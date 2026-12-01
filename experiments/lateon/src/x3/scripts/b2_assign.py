"""B2: assign every token to its nearest centroid and quantize its residual, under several global
codecs at once, reading the fp16 chunk files the quality pipeline already wrote.

Each corpus is encoded once. This worker consumes chunk_<c>.npz (ids, lens, flat fp16) and writes,
per codec, the chunk directory that assemble_manifest.py / export_pages.py / layout_gate.py of
lateon_pir_b_0924 expect:
    chunks/<c>/{doclens.npy, codes.u32, residual_b1.u8, residual_b2.u8, doc_ids.json, DONE.json}

Arithmetic, kept identical to lateon_pir_b_0924/scripts/encode_shard.py:
    codes    = argmax over centroids of (fp16 token @ fp16 centroid), torch, blocks of 8192
    residual = fp32(fp16 token) - fp32(fp16-rounded centroid)
    packed   = lateon_common.pack_residual(residual, cutoffs, nbits)
The residual and the packing run on the GPU here (three codecs, two bit widths per chunk would
otherwise dominate). Both are exact operations (one IEEE fp32 subtraction, comparisons against
fp32 cutoffs, bit packing), and every chunk and codec is checked against the verbatim numpy
pack_residual on a deterministic sample of tokens before anything is written.

A codec given with --codes-only gets centroid ids only (used for the published codec, as a control
of this assignment path against the published cell counts).
"""
import argparse
import json
import os
import shutil
import time
from pathlib import Path

import numpy as np

from gpu_check import assert_placement
from lateon_common import pack_residual, save, sha

GIB = 1 << 30
QUANT_BLOCK = 1 << 18


def named(items):
    return [(x.split('=', 1)[0], Path(x.split('=', 1)[1])) for x in items]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--chunks', type=Path, required=True, help='fp16 chunk directory of the quality pipeline')
    p.add_argument('--out', type=Path, required=True, help='B2 root of this corpus')
    p.add_argument('--chunk-count', type=int, required=True)
    p.add_argument('--chunk-docs', type=int, default=25000)
    p.add_argument('--documents', type=int, required=True)
    p.add_argument('--shard', type=int, required=True)
    p.add_argument('--shards', type=int, required=True)
    p.add_argument('--codec', action='append', default=[], help='name=path/codec.npz, codes and residuals')
    p.add_argument('--codes-only', action='append', default=[], help='name=path/codec.npz, codes only')
    p.add_argument('--assign-batch', type=int, default=8192)
    p.add_argument('--verify-tokens', type=int, default=4096)
    p.add_argument('--floor-gib', type=float, default=80.0)
    args = p.parse_args()

    import torch
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    placement = assert_placement()
    device = 'cuda'

    codecs = []
    for full, (name, path) in [(True, x) for x in named(args.codec)] + \
                              [(False, x) for x in named(args.codes_only)]:
        z = dict(np.load(path))
        centroids = np.ascontiguousarray(z['centroids'])
        assert centroids.dtype == np.float32 and centroids.shape[1] == 128
        codecs.append(dict(
            name=name, path=str(path), sha256=sha(path), full=full, cells=len(centroids),
            centroids=centroids,
            cent_t=torch.from_numpy(centroids).to(device).half().t().contiguous(),
            cent32=torch.from_numpy(centroids).to(device),
            cut={b: z['cutoffs_b%d' % b] for b in (1, 2)},
            cut_t={b: torch.from_numpy(z['cutoffs_b%d' % b]).to(device) for b in (1, 2)}))
        assert all(codecs[-1]['cut'][b].dtype == np.float32 and len(codecs[-1]['cut'][b]) == 2 ** b - 1
                   for b in (1, 2))
    byte_weights = torch.tensor([128, 64, 32, 16, 8, 4, 2, 1], device=device, dtype=torch.int64)
    shifts = {b: torch.arange(b, device=device, dtype=torch.int64) for b in (1, 2)}

    for codec in codecs:
        sub = 'chunks' if codec['full'] else 'codes'
        (args.out / codec['name'] / sub).mkdir(parents=True, exist_ok=True)
    (args.out / 'assign_done').mkdir(parents=True, exist_ok=True)
    print(json.dumps(dict(worker=args.shard, placement=placement,
                          codecs=[dict(name=c['name'], sha256=c['sha256'], cells=c['cells'],
                                       full=c['full']) for c in codecs])), flush=True)

    started = time.time()
    for c in range(args.chunk_count):
        if c % args.shards != args.shard:
            continue
        marker = args.out / 'assign_done' / ('%06d.json' % c)
        if marker.exists():
            continue
        src = args.chunks / ('chunk_%06d.npz' % c)
        while not src.exists():
            assert not (args.out / 'STOP').exists(), 'STOP requested'
            time.sleep(10)
        waited = 0
        while shutil.disk_usage(args.out).free < (args.floor_gib + 2) * GIB:
            if waited % 300 == 0:
                print(json.dumps(dict(worker=args.shard, phase='floor', waited_s=waited,
                                      free_gib=round(shutil.disk_usage(args.out).free / GIB, 2))),
                      flush=True)
            time.sleep(30)
            waited += 30
        t0 = time.time()
        with np.load(src) as data:
            ids = [str(x) for x in data['ids']]
            lens = data['lens'].astype(np.int64)
            flat = data['flat']
        tokens = len(flat)
        first_doc = c * args.chunk_docs
        expect_docs = min(args.chunk_docs, args.documents - first_doc)
        assert flat.dtype == np.float16 and flat.ndim == 2 and flat.shape[1] == 128
        assert len(ids) == len(lens) == expect_docs, (c, len(ids), expect_docs)
        assert tokens == int(lens.sum()) and lens.min() > 0 and lens.max() <= 300
        vec16 = torch.from_numpy(flat).to(device)
        rng = np.random.default_rng(1000003 * c + 17)
        pick = np.unique(np.r_[0, tokens - 1, rng.choice(tokens, min(tokens, args.verify_tokens),
                                                         replace=False)])
        pick32 = flat[pick].astype(np.float32)
        spread = np.linspace(0, len(pick) - 1, 64).astype(np.int64)
        report = {}
        for codec in codecs:
            codes = torch.empty(tokens, dtype=torch.int64, device=device)
            for s in range(0, tokens, args.assign_batch):
                codes[s:s + args.assign_batch] = (vec16[s:s + args.assign_batch] @ codec['cent_t']).argmax(1)
            codes_np = codes.cpu().numpy().astype('<u4')
            assert int(codes_np.max()) < codec['cells']
            # fp32 CPU cross-check of the assignment on 64 tokens: the chosen centroid must be the
            # best one up to fp16 resolution (gross errors only; near-ties may legitimately differ)
            few = pick[spread]
            ip = pick32[spread] @ codec['centroids'].T
            chosen = ip[np.arange(len(few)), codes_np[few]]
            assert float((ip.max(1) - chosen).max()) < 1e-2, (codec['name'], c)
            agree = int((ip.argmax(1) == codes_np[few]).sum())
            if not codec['full']:
                target = args.out / codec['name'] / 'codes' / ('%06d.u32' % c)
                temp = target.with_name(target.name + '.tmp')
                codes_np.tofile(temp)
                os.replace(temp, target)
                report[codec['name']] = dict(tokens=tokens, fp32_argmax_agree_of_64=agree,
                                             codes_sha256=sha(target))
                continue
            packed = {b: np.empty((tokens, 16 * b), dtype=np.uint8) for b in (1, 2)}
            for s in range(0, tokens, QUANT_BLOCK):
                residual = vec16[s:s + QUANT_BLOCK].float() - codec['cent32'][codes[s:s + QUANT_BLOCK]]
                for b in (1, 2):
                    labels = torch.bucketize(residual, codec['cut_t'][b], right=False)
                    bits = ((labels.unsqueeze(-1) >> shifts[b]) & 1).reshape(len(residual), 16 * b, 8)
                    packed[b][s:s + QUANT_BLOCK] = (bits * byte_weights).sum(-1).to(torch.uint8).cpu().numpy()
            reference_residual = pick32 - codec['centroids'][codes_np[pick]]
            for b in (1, 2):
                reference = pack_residual(reference_residual, codec['cut'][b], b)
                assert reference.shape == packed[b][pick].shape
                assert np.array_equal(reference, packed[b][pick]), \
                    ('GPU packing differs from numpy pack_residual', codec['name'], c, b)
            chunks_dir = args.out / codec['name'] / 'chunks'
            target = chunks_dir / ('%06d' % c)
            temp = chunks_dir / ('.tmp_%06d' % c)
            if temp.exists():
                shutil.rmtree(temp)
            assert not target.exists(), target
            temp.mkdir()
            np.save(temp / 'doclens.npy', lens.astype(np.uint16))
            codes_np.tofile(temp / 'codes.u32')
            for b in (1, 2):
                packed[b].tofile(temp / ('residual_b%d.u8' % b))
            save(temp / 'doc_ids.json', ids)
            record = dict(chunk=c, first_doc=first_doc, documents=len(ids), tokens=tokens,
                          doclens_min=int(lens.min()), doclens_max=int(lens.max()),
                          files={f.name: dict(bytes=f.stat().st_size, sha256=sha(f))
                                 for f in sorted(temp.iterdir()) if f.is_file()})
            assert record['files']['codes.u32']['bytes'] == 4 * tokens
            assert record['files']['residual_b1.u8']['bytes'] == 16 * tokens
            assert record['files']['residual_b2.u8']['bytes'] == 32 * tokens
            save(temp / 'DONE.json', record)
            os.replace(temp, target)
            report[codec['name']] = dict(tokens=tokens, fp32_argmax_agree_of_64=agree,
                                         packing_verified_tokens=int(len(pick)))
            del packed
        del vec16
        save(marker, dict(chunk=c, first_doc=first_doc, documents=len(ids), tokens=tokens,
                          source=str(src), source_bytes=src.stat().st_size, codecs=report,
                          seconds=time.time() - t0))
        print(json.dumps(dict(worker=args.shard, chunk=c, tokens=tokens,
                              seconds=round(time.time() - t0, 1),
                              elapsed_s=round(time.time() - started, 1),
                              free_gib=round(shutil.disk_usage(args.out).free / GIB, 1))), flush=True)
    save(args.out / ('assign_worker_%d.done' % args.shard),
         dict(worker=args.shard, seconds=time.time() - started, placement=placement))
    print(json.dumps(dict(worker=args.shard, complete=True,
                          seconds=round(time.time() - started, 1))), flush=True)


if __name__ == '__main__':
    main()
