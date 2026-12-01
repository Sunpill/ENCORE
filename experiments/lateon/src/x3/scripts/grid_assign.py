"""B2 on the PUBLISHED encode grid: encode + assign + quantize 8192-document chunks under several
codecs at once, exactly as lateon_pir_b_0924/scripts/encode_shard.py did for one codec.

Why a second encode: the quality pipeline encodes 25,000 documents per model.encode call, the
published B2 pipeline 8192. The two calls give fp16 embeddings that differ by one ulp in about a
quarter of the tokens and move about 0.004% of the tokens to another centroid (grid_spot.json),
so only an encode on the published grid can reproduce the published geometry to the page.

Work distribution: chunks are claimed dynamically (mkdir), so any number of workers can share a
corpus and a worker that is told to yield its GPU (--yield-while) simply waits between chunks.
Per chunk and codec the output directory is the published format (doclens.npy, codes.u32,
residual_b1.u8, residual_b2.u8, doc_ids.json, DONE.json). For the codec whose files are recorded
in the published index (seed 20260915) every hash is compared with the published DONE.json.
GPU packing is checked against the verbatim numpy pack_residual on a sample of every chunk.
"""
import argparse
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np

from gpu_check import assert_placement
from lateon_common import DATA, lateon_model, pack_residual, save, sha

GIB = 1 << 30
QUANT_BLOCK = 1 << 18
PUB = Path('/encore/runs/lateon_pir_b_0924/work')
PUBLISHED_INDEX = {'nq': PUB / 'index_nq', 'climate-fever': PUB / 'index_climate-fever'}


def named(items):
    return [(x.split('=', 1)[0], Path(x.split('=', 1)[1])) for x in items]


def line_offsets(dataset, cache):
    """byte offset of every row of docs_ordered.jsonl (built once, shared by the workers)"""
    if cache.exists():
        return np.load(cache)
    path = DATA / dataset / 'docs_ordered.jsonl'
    offsets = [0]
    with path.open('rb') as f:
        for line in f:
            offsets.append(offsets[-1] + len(line))
    offsets = np.array(offsets, dtype=np.int64)
    tmp = cache.with_name('.%s.%d.tmp' % (cache.name, os.getpid()))
    with open(tmp, 'wb') as f:
        np.save(f, offsets)
    os.replace(tmp, cache)
    return offsets


def read_chunk(dataset, offsets, c, chunk_docs, n_docs):
    lo, hi = c * chunk_docs, min((c + 1) * chunk_docs, n_docs)
    path = DATA / dataset / 'docs_ordered.jsonl'
    with path.open('rb') as f:
        f.seek(int(offsets[lo]))
        raw = f.read(int(offsets[hi] - offsets[lo]))
    rows, ids, texts = [], [], []
    for row, line in zip(range(lo, hi), raw.decode('utf-8').split('\n')):
        item = json.loads(line)
        assert int(item['i']) == row
        rows.append(row)
        ids.append(item['id'])
        texts.append(item['t'])
    assert len(rows) == hi - lo
    return rows, ids, texts


def busy(pattern):
    if not pattern:
        return False
    out = subprocess.run(['pgrep', '-u', str(os.getuid()), '-f', pattern],
                         capture_output=True, text=True).stdout.split()
    return any(int(pid) not in (os.getpid(), os.getppid()) for pid in out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--dataset', required=True)
    p.add_argument('--out', type=Path, required=True, help='root: <out>/<codec>/chunks/<c>')
    p.add_argument('--chunk-docs', type=int, default=8192)
    p.add_argument('--batch-size', type=int, default=64)
    p.add_argument('--assign-batch', type=int, default=8192)
    p.add_argument('--codec', action='append', default=[], help='name=path/codec.npz')
    p.add_argument('--published-codec', default='s20260915', help='codec name compared with the published hashes')
    p.add_argument('--worker', required=True)
    p.add_argument('--yield-while', default='', help='pgrep -f pattern; wait between chunks while it matches')
    p.add_argument('--verify-tokens', type=int, default=4096)
    p.add_argument('--floor-gib', type=float, default=80.0)
    args = p.parse_args()

    import torch
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    placement = assert_placement()
    device = 'cuda'
    stats = json.loads((DATA / args.dataset / '_stats.json').read_text())
    n_docs = stats['n_docs']
    n_chunks = -(-n_docs // args.chunk_docs)
    args.out.mkdir(parents=True, exist_ok=True)
    offsets = line_offsets(args.dataset, args.out / 'line_offsets.npy')
    assert len(offsets) == n_docs + 1

    codecs = []
    for name, path in named(args.codec):
        z = dict(np.load(path))
        centroids = np.ascontiguousarray(z['centroids'])
        codecs.append(dict(
            name=name, path=str(path), sha256=sha(path), cells=len(centroids), centroids=centroids,
            cent_t=torch.from_numpy(centroids).to(device).half().t().contiguous(),
            cent32=torch.from_numpy(centroids).to(device),
            cut={b: z['cutoffs_b%d' % b] for b in (1, 2)},
            cut_t={b: torch.from_numpy(z['cutoffs_b%d' % b]).to(device) for b in (1, 2)}))
        (args.out / name / 'chunks').mkdir(parents=True, exist_ok=True)
    byte_weights = torch.tensor([128, 64, 32, 16, 8, 4, 2, 1], device=device, dtype=torch.int64)
    shifts = {b: torch.arange(b, device=device, dtype=torch.int64) for b in (1, 2)}
    (args.out / 'claims').mkdir(exist_ok=True)
    (args.out / 'done').mkdir(exist_ok=True)
    model = lateon_model(device)
    print(json.dumps(dict(worker=args.worker, placement=placement, chunks=n_chunks,
                          codecs=[dict(name=c['name'], sha256=c['sha256'], cells=c['cells']) for c in codecs])),
          flush=True)

    started = time.time()
    produced = 0
    for c in range(n_chunks):
        if (args.out / 'done' / ('%06d.json' % c)).exists():
            continue
        try:
            os.mkdir(args.out / 'claims' / ('%06d' % c))
        except FileExistsError:
            continue
        waited = 0
        while busy(args.yield_while) or shutil.disk_usage(args.out).free < (args.floor_gib + 2) * GIB:
            if waited % 600 == 0:
                print(json.dumps(dict(worker=args.worker, phase='yield', chunk=c, waited_s=waited,
                                      free_gib=round(shutil.disk_usage(args.out).free / GIB, 1))), flush=True)
            time.sleep(20)
            waited += 20
        t0 = time.time()
        rows, ids, texts = read_chunk(args.dataset, offsets, c, args.chunk_docs, n_docs)
        assert rows[0] == c * args.chunk_docs
        with torch.inference_mode():
            emb = model.encode(texts, batch_size=args.batch_size, is_query=False,
                               show_progress_bar=False, convert_to_numpy=True)
        lengths = np.array([len(v) for v in emb], dtype=np.uint16)
        assert len(lengths) == len(ids)
        fp16 = np.concatenate([np.asarray(v, dtype=np.float16) for v in emb])
        tokens = len(fp16)
        assert tokens == int(lengths.sum())
        vec16 = torch.from_numpy(fp16).to(device)
        rng = np.random.default_rng(1000003 * c + 17)
        pick = np.unique(np.r_[0, tokens - 1, rng.choice(tokens, min(tokens, args.verify_tokens), replace=False)])
        pick32 = fp16[pick].astype(np.float32)
        spread = np.linspace(0, len(pick) - 1, 64).astype(np.int64)
        report = {}
        for codec in codecs:
            codes = torch.empty(tokens, dtype=torch.int64, device=device)
            for s in range(0, tokens, args.assign_batch):
                codes[s:s + args.assign_batch] = (vec16[s:s + args.assign_batch] @ codec['cent_t']).argmax(1)
            codes_np = codes.cpu().numpy().astype('<u4')
            assert int(codes_np.max()) < codec['cells']
            few = pick[spread]
            ip = pick32[spread] @ codec['centroids'].T
            chosen = ip[np.arange(len(few)), codes_np[few]]
            assert float((ip.max(1) - chosen).max()) < 1e-2, (codec['name'], c)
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
                assert np.array_equal(reference, packed[b][pick]), ('GPU packing differs', codec['name'], c, b)
            chunks_dir = args.out / codec['name'] / 'chunks'
            target = chunks_dir / ('%06d' % c)
            temp = chunks_dir / ('.tmp_%06d' % c)
            if temp.exists():
                shutil.rmtree(temp)
            if target.exists():
                shutil.rmtree(target)
            temp.mkdir()
            np.save(temp / 'doclens.npy', lengths)
            codes_np.tofile(temp / 'codes.u32')
            for b in (1, 2):
                packed[b].tofile(temp / ('residual_b%d.u8' % b))
            save(temp / 'doc_ids.json', ids)
            record = dict(chunk=c, first_doc=int(rows[0]), documents=len(ids), tokens=tokens,
                          doclens_min=int(lengths.min()), doclens_max=int(lengths.max()),
                          files={f.name: dict(bytes=f.stat().st_size, sha256=sha(f))
                                 for f in sorted(temp.iterdir()) if f.is_file()})
            entry = dict(tokens=tokens, fp32_argmax_agree_of_64=int((ip.argmax(1) == codes_np[few]).sum()),
                         packing_verified_tokens=int(len(pick)))
            if codec['name'] == args.published_codec and args.dataset in PUBLISHED_INDEX:
                published = json.loads((PUBLISHED_INDEX[args.dataset] / 'chunks' / ('%06d' % c) / 'DONE.json').read_text())
                entry['published_tokens'] = published['tokens']
                entry['published_files_equal'] = {k: record['files'][k]['sha256'] == published['files'][k]['sha256']
                                                  for k in published['files']}
                entry['all_published_files_equal'] = all(entry['published_files_equal'].values())
                record['published_comparison'] = entry['published_files_equal']
            save(temp / 'DONE.json', record)
            os.replace(temp, target)
            report[codec['name']] = entry
            del packed
        del vec16
        save(args.out / 'done' / ('%06d.json' % c), dict(chunk=c, first_doc=int(rows[0]), documents=len(ids),
                                                          tokens=tokens, worker=args.worker, codecs=report,
                                                          seconds=time.time() - t0))
        produced += 1
        print(json.dumps(dict(worker=args.worker, chunk=c, tokens=tokens, seconds=round(time.time() - t0, 1),
                              published_equal=report.get(args.published_codec, {}).get('all_published_files_equal'),
                              produced=produced, elapsed_s=round(time.time() - started, 1),
                              free_gib=round(shutil.disk_usage(args.out).free / GIB, 1))), flush=True)
    print(json.dumps(dict(worker=args.worker, complete=True, produced=produced,
                          seconds=round(time.time() - started, 1))), flush=True)


if __name__ == '__main__':
    main()
