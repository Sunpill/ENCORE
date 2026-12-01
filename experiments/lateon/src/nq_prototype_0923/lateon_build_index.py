"""Consume LateOn chunk files in global order, add them to a PLAID index, and retrieve.

Chunks are deleted after they are indexed, so peak disk stays near a few chunks instead of the
whole fp16 token store. Waits for encoder shards to produce each chunk in turn.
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('dataset')
    ap.add_argument('chunks', type=Path)
    ap.add_argument('output', type=Path)
    ap.add_argument('--chunk-count', type=int, required=True)
    ap.add_argument('--shards', type=int, required=True)
    ap.add_argument('--nbits', type=int, default=2)
    ap.add_argument('--kmeans-niters', type=int, default=4)
    ap.add_argument('--keep-chunks', action='store_true')
    args = ap.parse_args()
    import numpy as np
    import torch
    from pylate import indexes, models, retrieve

    args.output.mkdir(parents=True, exist_ok=True)
    started = time.time()
    index = indexes.PLAID(index_folder=str(args.output / 'index'), index_name='lateon',
                          override=True, nbits=args.nbits, kmeans_niters=args.kmeans_niters)

    def checkpoint(phase, **extra):
        save(args.output / 'STATUS.json', dict(phase=phase, pid=os.getpid(), updated=time.time(), **extra))
        print(json.dumps(dict(phase=phase, **extra)), flush=True)

    done, tokens, peak_chunk_bytes = 0, 0, 0
    for c in range(args.chunk_count):
        path = args.chunks / ('chunk_%06d.npz' % c)
        waited = 0.0
        while not path.exists():
            if all((args.chunks / ('shard_%d.done' % s)).exists() for s in range(args.shards)):
                raise SystemExit('chunk %d missing after every shard finished' % c)
            time.sleep(2.0)
            waited += 2.0
        peak_chunk_bytes = max(peak_chunk_bytes, tree_bytes(args.chunks))
        with np.load(path) as data:
            ids = [str(x) for x in data['ids']]
            lens = data['lens']
            flat = data['flat']
        offsets = np.concatenate([[0], np.cumsum(lens)])
        emb = [flat[offsets[i]:offsets[i + 1]].astype(np.float32) for i in range(len(ids))]
        index.add_documents(documents_ids=ids, documents_embeddings=emb)
        done += len(ids)
        tokens += int(lens.sum())
        if not args.keep_chunks:
            path.unlink()
        checkpoint('index', chunk=c, done=done, tokens=tokens, waited_seconds=waited,
                   index_bytes=tree_bytes(args.output / 'index'),
                   seconds=round(time.time() - started, 1))

    index_bytes = tree_bytes(args.output / 'index')
    checkpoint('retrieve', documents=done, index_bytes=index_bytes)
    qids = json.loads((QUALITY400 / args.dataset / 'query_ids.json').read_text())
    qtext = json.loads((QUALITY400 / args.dataset / 'query_texts.json').read_text())
    qrels = json.loads((QUALITY400 / args.dataset / 'qrels.json').read_text())
    model = models.ColBERT(model_name_or_path=str(SNAP), device='cuda')
    model.eval()
    with torch.inference_mode():
        q = model.encode([qtext[x] for x in qids], batch_size=32, is_query=True,
                         show_progress_bar=False, convert_to_numpy=True)
    retriever = retrieve.ColBERT(index=index)
    scored = retriever.retrieve(queries_embeddings=q, k=10)

    weight = [1 / math.log2(i + 2) for i in range(10)]
    ndcg = mrr = 0.0
    per_query = {}
    for qid, hits in zip(qids, scored):
        relevant = {d: g for d, g in qrels[qid].items() if g > 0}
        ranked = [h['id'] for h in hits][:10]
        grades = [relevant.get(d, 0) for d in ranked]
        ideal = sum(a * b for a, b in zip(sorted(relevant.values(), reverse=True), weight))
        value = sum(a * b for a, b in zip(grades, weight)) / ideal
        rr = next((1 / (i + 1) for i, g in enumerate(grades) if g > 0), 0.0)
        per_query[qid] = dict(ndcg_at10=value, mrr_at10=rr)
        ndcg += value
        mrr += rr

    result = dict(dataset=args.dataset, model='lightonai/LateOn', snapshot=str(SNAP),
                  documents=done, tokens=tokens, mean_tokens_per_document=tokens / done,
                  nbits=args.nbits, kmeans_niters=args.kmeans_niters,
                  index_bytes=index_bytes, index_bytes_per_document=index_bytes / done,
                  peak_chunk_store_bytes=peak_chunk_bytes,
                  queries=len(qids), ndcg_at10=ndcg / len(qids), mrr_at10=mrr / len(qids),
                  per_query=per_query,
                  scope='PLAID index built by pylate from sharded LateOn encodings; quality on the '
                        'campaign 400 queries; no PIR layout or private cost is claimed here',
                  started=started, finished=time.time())
    save(args.output / 'RESULT.json', result)
    print(json.dumps({k: v for k, v in result.items() if k != 'per_query'}, indent=1), flush=True)


if __name__ == '__main__':
    main()
