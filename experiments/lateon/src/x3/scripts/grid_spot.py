"""Spot replication of the PUBLISHED B2 encode on its own chunk grid (8192 documents per call).

The published run deleted its codes and residuals but kept, per chunk, the sha256 of codes.u32,
residual_b1.u8, residual_b2.u8, doclens.npy and doc_ids.json. This script re-encodes a few of
those chunks with the published call (one model.encode per 8192-document chunk, batch 64),
assigns and packs with the published arithmetic (torch fp16 argmax in blocks of 8192, numpy
pack_residual) under the given codec, and compares the hashes.
If they are equal, the published pipeline is bit-reproducible end to end on those chunks.

With --quality-chunks it also measures how much the encode call size matters: the same documents
taken from this job's 25000-document chunk files are compared token by token with the
8192-document encode (fp16 bytes, nearest centroid).
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from gpu_check import assert_placement
from lateon_common import corpus_rows, lateon_model, pack_residual, save

PUB = Path('/encore/runs/lateon_pir_b_0924/work')
INDEX = {'nq': PUB / 'index_nq', 'climate-fever': PUB / 'index_climate-fever'}
CODEC = {'nq': PUB / 'codec' / 'codec.npz', 'climate-fever': PUB / 'codec_cf' / 'codec.npz'}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--dataset', required=True)
    p.add_argument('--chunks', type=int, nargs='+', required=True, help='published chunk indices')
    p.add_argument('--codec', type=Path, help='defaults to the published codec')
    p.add_argument('--quality-chunks', type=Path, help='this job\'s fp16 chunk directory')
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    import torch
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    placement = assert_placement()
    codec_path = args.codec or CODEC[args.dataset]
    codec = dict(np.load(codec_path))
    centroids = codec['centroids']
    cent_t = torch.from_numpy(np.ascontiguousarray(centroids)).to('cuda').half().t().contiguous()
    model = lateon_model('cuda')

    def assign(vectors):
        codes = np.empty(len(vectors), dtype=np.uint32)
        for start in range(0, len(vectors), 8192):
            block = torch.from_numpy(vectors[start:start + 8192]).to('cuda').half()
            codes[start:start + 8192] = (block @ cent_t).argmax(1).to(torch.int32).cpu().numpy()
        return codes

    wanted = set(args.chunks)
    report = dict(dataset=args.dataset, codec=str(codec_path),
                  codec_sha256=digest(Path(codec_path).read_bytes()), gpu=placement, chunks=[])
    for c, rows, ids, texts in corpus_rows(args.dataset, 8192, keep=lambda c: c in wanted):
        published = json.loads((INDEX[args.dataset] / 'chunks' / ('%06d' % c) / 'DONE.json').read_text())
        with torch.inference_mode():
            emb = model.encode(texts, batch_size=64, is_query=False,
                               show_progress_bar=False, convert_to_numpy=True)
        lengths = np.array([len(v) for v in emb], dtype=np.uint16)
        fp16 = np.concatenate([np.asarray(v, dtype=np.float16) for v in emb])
        vectors = fp16.astype(np.float32)
        codes = assign(vectors)
        residual = vectors - centroids[codes]
        mine = {'codes.u32': digest(codes.astype('<u4').tobytes())}
        for bits in (1, 2):
            mine['residual_b%d.u8' % bits] = digest(
                pack_residual(residual, codec['cutoffs_b%d' % bits], bits).tobytes())
        lens_file = args.out.parent / ('.grid_spot_doclens_%s_%06d.npy' % (args.dataset, c))
        np.save(lens_file, lengths)
        mine['doclens.npy'] = digest(lens_file.read_bytes())
        lens_file.unlink()
        ids_file = args.out.parent / ('.grid_spot_ids_%s_%06d.json' % (args.dataset, c))
        save(ids_file, ids)
        mine['doc_ids.json'] = digest(ids_file.read_bytes())
        ids_file.unlink()
        entry = dict(chunk=c, first_doc=rows[0], documents=len(ids), tokens=int(lengths.sum()),
                     published_tokens=published['tokens'],
                     files={k: dict(mine=v, published=published['files'][k]['sha256'],
                                    equal=v == published['files'][k]['sha256'])
                            for k, v in mine.items()})
        entry['all_equal'] = all(f['equal'] for f in entry['files'].values())
        if args.quality_chunks:
            # the same documents as encoded inside this job's 25000-document calls
            big, offset_docs = [], rows[0]
            lens_q, flat_q = [], []
            for q in sorted({r // 25000 for r in (rows[0], rows[-1])}):
                path = args.quality_chunks / ('chunk_%06d.npz' % q)
                if not path.exists():
                    big = None
                    break
                with np.load(path) as data:
                    lens = data['lens'].astype(np.int64)
                    flat = data['flat']
                lo = max(rows[0], q * 25000) - q * 25000
                hi = min(rows[-1] + 1, (q + 1) * 25000) - q * 25000
                offsets = np.r_[0, np.cumsum(lens)]
                lens_q.append(lens[lo:hi])
                flat_q.append(flat[offsets[lo]:offsets[hi]])
                big = True
            if big:
                lens_q, flat_q = np.concatenate(lens_q), np.concatenate(flat_q)
                same_lens = bool(np.array_equal(lens_q, lengths.astype(np.int64)))
                cmp = dict(per_document_token_counts_equal=same_lens)
                if same_lens:
                    differing = (flat_q != fp16).any(1)
                    codes_q = assign(flat_q.astype(np.float32))
                    delta = np.abs(flat_q.astype(np.float32) - vectors)
                    cmp.update(tokens=int(len(fp16)),
                               tokens_with_any_fp16_component_different=int(differing.sum()),
                               fp16_components_different=int((flat_q != fp16).sum()),
                               max_abs_component_difference=float(delta.max()),
                               nearest_centroid_different=int((codes_q != codes).sum()),
                               bytes_identical=bool(np.array_equal(flat_q, fp16)))
                entry['call_size_25000_vs_8192'] = cmp
        report['chunks'].append(entry)
        print(json.dumps({k: v for k, v in entry.items() if k != 'files'}), flush=True)
        for k, v in entry['files'].items():
            print('   ', k, 'EQUAL' if v['equal'] else 'DIFFERENT', v['mine'][:16], v['published'][:16], flush=True)
    report['all_chunks_equal'] = all(e['all_equal'] for e in report['chunks'])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    save(args.out, report)
    print(json.dumps(dict(chunks=len(report['chunks']), all_chunks_equal=report['all_chunks_equal'])))


if __name__ == '__main__':
    main()
