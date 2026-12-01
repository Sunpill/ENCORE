"""Fallback: build the LateOn index as independent shards, then retrieve across all of them.

pylate keeps a growing index resident, so a single index over 2.68M documents does not fit on one
48 GB GPU. Each shard here is built by its own create call in its own process, so nothing
accumulates. Retrieval asks every shard for its top k_shard and merges by MaxSim score, which is
what a sharded ColBERT deployment does. Index footprint is the sum over shards.

Two modes:
  build <shard> : build one shard from its chunk range
  search        : load every shard, retrieve, merge, score
"""
import argparse, json, math, os, time
from pathlib import Path

QUALITY400 = Path('/encore/runs/campaign_0915/quality')
SNAP = next(iter(Path('/encore/base/hf_cache/hub/models--lightonai--LateOn/snapshots').iterdir()))


def save(path, value):
    path = Path(path)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding='utf-8')
    tmp.replace(path)


def tree_bytes(path):
    total = 0
    for root, _, files in os.walk(path):
        for name in files:
            p = Path(root) / name
            if p.is_file():
                total += p.stat().st_size
    return total


def chunk_range(shard, shards, chunk_count):
    per = math.ceil(chunk_count / shards)
    return shard * per, min((shard + 1) * per, chunk_count)


def load_chunks(chunks, lo, hi):
    import numpy as np
    ids, emb, tokens = [], [], 0
    for c in range(lo, hi):
        with np.load(chunks / ('chunk_%06d.npz' % c)) as data:
            cids = [str(x) for x in data['ids']]
            lens = data['lens']
            flat = data['flat']
        offsets = np.concatenate([[0], np.cumsum(lens)])
        ids.extend(cids)
        emb.extend(flat[offsets[i]:offsets[i + 1]].astype(np.float32) for i in range(len(cids)))
        tokens += int(lens.sum())
    return ids, emb, tokens


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['build', 'search'])
    ap.add_argument('dataset')
    ap.add_argument('chunks', type=Path)
    ap.add_argument('output', type=Path)
    ap.add_argument('--chunk-count', type=int, required=True)
    ap.add_argument('--shards', type=int, required=True)
    ap.add_argument('--shard', type=int)
    ap.add_argument('--nbits', type=int, default=2)
    ap.add_argument('--kmeans-niters', type=int, default=4)
    ap.add_argument('--k-shard', type=int, default=100)
    args = ap.parse_args()
    import torch
    from pylate import indexes, models, retrieve

    args.output.mkdir(parents=True, exist_ok=True)
    started = time.time()

    if args.mode == 'build':
        assert args.shard is not None
        lo, hi = chunk_range(args.shard, args.shards, args.chunk_count)
        folder = args.output / ('shard_%02d' % args.shard)
        ids, emb, tokens = load_chunks(args.chunks, lo, hi)
        print(json.dumps(dict(phase='loaded', shard=args.shard, chunks=[lo, hi], documents=len(ids),
                              tokens=tokens, seconds=round(time.time() - started, 1))), flush=True)
        index = indexes.PLAID(index_folder=str(folder), index_name='lateon', override=True,
                              nbits=args.nbits, kmeans_niters=args.kmeans_niters, low_memory=True)
        index.add_documents(documents_ids=ids, documents_embeddings=emb)
        result = dict(shard=args.shard, chunk_lo=lo, chunk_hi=hi, documents=len(ids), tokens=tokens,
                      index_bytes=tree_bytes(folder), nbits=args.nbits,
                      seconds=time.time() - started)
        save(folder / 'SHARD.json', result)
        print(json.dumps(result), flush=True)
        return

    qids = json.loads((QUALITY400 / args.dataset / 'query_ids.json').read_text())
    qtext = json.loads((QUALITY400 / args.dataset / 'query_texts.json').read_text())
    qrels = json.loads((QUALITY400 / args.dataset / 'qrels.json').read_text())
    model = models.ColBERT(model_name_or_path=str(SNAP), device='cuda')
    model.eval()
    with torch.inference_mode():
        q = model.encode([qtext[x] for x in qids], batch_size=32, is_query=True,
                         show_progress_bar=False, convert_to_numpy=True)
    del model
    torch.cuda.empty_cache()

    merged = [dict() for _ in qids]
    total_bytes, total_docs, total_tokens = 0, 0, 0
    for s in range(args.shards):
        folder = args.output / ('shard_%02d' % s)
        info = json.loads((folder / 'SHARD.json').read_text())
        total_bytes += info['index_bytes']
        total_docs += info['documents']
        total_tokens += info['tokens']
        index = indexes.PLAID(index_folder=str(folder), index_name='lateon', override=False,
                              nbits=args.nbits, low_memory=True)
        hits = retrieve.ColBERT(index=index).retrieve(queries_embeddings=q, k=args.k_shard)
        for i, per_query in enumerate(hits):
            for h in per_query:
                merged[i][h['id']] = max(merged[i].get(h['id'], -1e30), float(h['score']))
        del index
        torch.cuda.empty_cache()
        print(json.dumps(dict(phase='searched', shard=s, documents=info['documents'],
                              index_bytes=info['index_bytes'])), flush=True)

    weight = [1 / math.log2(i + 2) for i in range(10)]
    ndcg = mrr = 0.0
    per_query = {}
    for qid, scores in zip(qids, merged):
        ranked = [d for d, _ in sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))][:10]
        relevant = {d: g for d, g in qrels[qid].items() if g > 0}
        grades = [relevant.get(d, 0) for d in ranked]
        ideal = sum(a * b for a, b in zip(sorted(relevant.values(), reverse=True), weight))
        value = sum(a * b for a, b in zip(grades, weight)) / ideal
        rr = next((1 / (i + 1) for i, g in enumerate(grades) if g > 0), 0.0)
        per_query[qid] = dict(ndcg_at10=value, mrr_at10=rr)
        ndcg += value
        mrr += rr

    result = dict(dataset=args.dataset, model='lightonai/LateOn', snapshot=str(SNAP),
                  documents=total_docs, tokens=total_tokens,
                  mean_tokens_per_document=total_tokens / total_docs,
                  nbits=args.nbits, shards=args.shards, k_per_shard=args.k_shard,
                  index_bytes=total_bytes, index_bytes_per_document=total_bytes / total_docs,
                  queries=len(qids), ndcg_at10=ndcg / len(qids), mrr_at10=mrr / len(qids),
                  per_query=per_query,
                  scope='sharded PLAID index; each shard built by its own create call; retrieval '
                        'merges the per-shard top-k by MaxSim score; quality on the campaign 400 '
                        'queries; no PIR layout or private cost is claimed here',
                  started=started, finished=time.time())
    save(args.output / 'RESULT.json', result)
    print(json.dumps({k: v for k, v in result.items() if k != 'per_query'}, indent=1), flush=True)


if __name__ == '__main__':
    main()
