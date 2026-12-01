"""Embedding-level control for the re-encode.

The token count proves the tokenizer and the truncation are right; it says nothing about the
embeddings. This gate re-encodes a deterministic sample of documents with a FRESH LateOn model and
checks, against what the store actually holds:

  1  token counts per document agree with the stored doclens,
  2  the fresh vectors' nearest centroid equals the stored code (exact agreement rate),
  3  the fresh vectors agree with the vectors decompressed out of the store (cosine), and
  4  the codec actually buys something over the bare centroid (cosine vs centroid alone).

If the encode path had the wrong pooling or normalisation, (1) could still pass but (2) and (3)
would collapse.
"""
import argparse
import json
from pathlib import Path
import time

import numpy as np

from lateon_common import DATA, lateon_model, save, sha, unpack_residual


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--index', type=Path, required=True)
    p.add_argument('--codec', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--nbits', type=int, default=2)
    p.add_argument('--docs', type=int, default=512)
    p.add_argument('--seed', type=int, default=20260924)
    p.add_argument('--batch-size', type=int, default=64)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    started = time.time()
    root = args.index.resolve()
    inputs = json.loads((root / 'INPUTS.json').read_text())
    done = json.loads((root / 'ENCODE_COMPLETE.json').read_text())
    chunks = json.loads((root / 'chunks_manifest.json').read_text())
    doclens = np.load(root / 'doclens.npy').astype(np.int64)
    codec = dict(np.load(args.codec))
    centroids = codec['centroids']
    weights = codec[f'weights_b{args.nbits}']
    chunk_docs = inputs['chunk_docs']
    rng = np.random.default_rng(args.seed)
    rows = np.sort(rng.choice(done['documents'], args.docs, replace=False))

    # pull the stored codes/residuals for exactly those rows
    stored = {}
    by_chunk = {}
    for r in rows:
        by_chunk.setdefault(int(r) // chunk_docs, []).append(int(r))
    for c, wanted in sorted(by_chunk.items()):
        rec = chunks[c]
        base = root / 'chunks' / f'{c:06d}'
        codes = np.fromfile(base / 'codes.u32', dtype='<u4')
        residual = np.fromfile(base / f'residual_b{args.nbits}.u8', dtype='u1').reshape(-1, 16 * args.nbits)
        lens = doclens[rec['first_doc']:rec['first_doc'] + rec['documents']]
        offs = np.r_[0, np.cumsum(lens)]
        for r in wanted:
            j = r - rec['first_doc']
            a, b = int(offs[j]), int(offs[j + 1])
            stored[r] = (codes[a:b].copy(), residual[a:b].copy())

    # fresh encode of the same documents
    import torch
    model = lateon_model('cuda')
    texts, ids = [], []
    path = DATA / inputs['dataset'] / 'docs_ordered.jsonl'
    wanted_rows = set(int(x) for x in rows)
    with path.open(encoding='utf-8') as f:
        for row, line in enumerate(f):
            if row > int(rows[-1]):
                break
            if row in wanted_rows:
                item = json.loads(line)
                texts.append(item['t'])
                ids.append(row)
    assert ids == [int(x) for x in rows]
    fresh = []
    for s in range(0, len(texts), 4096):
        with torch.inference_mode():
            fresh.extend(model.encode(texts[s:s + 4096], batch_size=args.batch_size, is_query=False,
                                      show_progress_bar=False, convert_to_numpy=True))
    cent_t = torch.from_numpy(np.ascontiguousarray(centroids)).cuda().half().t().contiguous()

    length_equal = 0
    code_total = code_agree = 0
    cos_codec, cos_centroid = [], []
    for r, v in zip(rows, fresh):
        codes, residual = stored[int(r)]
        vec = np.asarray(v, dtype=np.float16).astype(np.float32)
        if len(vec) != len(codes):
            continue
        length_equal += 1
        got = (torch.from_numpy(vec).cuda().half() @ cent_t).argmax(1).cpu().numpy().astype(np.uint32)
        code_total += len(codes)
        code_agree += int((got == codes).sum())
        rec = centroids[codes].astype(np.float32) + unpack_residual(residual, weights, args.nbits)
        rec /= np.linalg.norm(rec, axis=1, keepdims=True)
        nv = vec / np.linalg.norm(vec, axis=1, keepdims=True)
        cos_codec.append((nv * rec).sum(1))
        cc = centroids[codes] / np.linalg.norm(centroids[codes], axis=1, keepdims=True)
        cos_centroid.append((nv * cc).sum(1))
    cos_codec = np.concatenate(cos_codec)
    cos_centroid = np.concatenate(cos_centroid)
    report = dict(
        index=str(root), nbits=args.nbits, documents_sampled=int(len(rows)), seed=args.seed,
        check1_doclens=dict(documents_with_matching_token_count=length_equal,
                            documents_sampled=int(len(rows)),
                            all_equal=length_equal == len(rows)),
        check2_codes=dict(tokens=code_total, nearest_centroid_agrees=code_agree,
                          agreement_rate=code_agree / code_total if code_total else None),
        check3_cosine_fresh_vs_decompressed=dict(
            mean=float(cos_codec.mean()), minimum=float(cos_codec.min()),
            p01=float(np.quantile(cos_codec, .01)), median=float(np.median(cos_codec))),
        check4_cosine_fresh_vs_centroid_only=dict(
            mean=float(cos_centroid.mean()), minimum=float(cos_centroid.min()),
            median=float(np.median(cos_centroid))),
        codec=str(args.codec), codec_sha256=sha(args.codec),
        elapsed_s=time.time() - started,
        scope='Deterministic document sample re-encoded with a fresh LateOn model and compared '
              'against the codes and residuals the store actually holds. Not a retrieval-quality '
              'measurement.')
    save(args.out / 'CODEC_FIDELITY.json', report)
    print(json.dumps(report, indent=2))
    assert report['check1_doclens']['all_equal'], 'token counts per document differ on re-encode'


if __name__ == '__main__':
    main()
