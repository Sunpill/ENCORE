"""LateOn on NQ: encode, build a PLAID index, measure its real footprint, and retrieve.

Reuses the corpus text, query IDs and qrels of the existing campaign. LateOn is a different
checkpoint from ColBERTv2, so nothing of the ColBERTv2 index is reused.
"""
import argparse, hashlib, json, math, os, shutil, time
from pathlib import Path

DATA = Path('/encore/base/encbench/data')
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
    ap.add_argument('output', type=Path)
    ap.add_argument('--limit', type=int)
    ap.add_argument('--nbits', type=int, default=2)
    ap.add_argument('--batch-size', type=int, default=64)
    ap.add_argument('--kmeans-niters', type=int, default=4)
    args = ap.parse_args()
    import torch
    from pylate import indexes, models, retrieve

    args.output.mkdir(parents=True, exist_ok=False)
    started = time.time()

    def checkpoint(phase, **extra):
        save(args.output / 'STATUS.json', dict(phase=phase, pid=os.getpid(), updated=time.time(), **extra))
        print(json.dumps(dict(phase=phase, **extra)), flush=True)

    qids = json.loads((QUALITY400 / args.dataset / 'query_ids.json').read_text())
    qtext = json.loads((QUALITY400 / args.dataset / 'query_texts.json').read_text())
    qrels = json.loads((QUALITY400 / args.dataset / 'qrels.json').read_text())

    model = models.ColBERT(model_name_or_path=str(SNAP), device='cuda')
    model.eval()
    index = indexes.PLAID(index_folder=str(args.output / 'index'), index_name='lateon',
                          override=True, nbits=args.nbits, kmeans_niters=args.kmeans_niters)

    checkpoint('encode_and_index', nbits=args.nbits)
    ids, texts, done, tokens = [], [], 0, 0
    peak = 0
    corpus = DATA / args.dataset / 'docs_ordered.jsonl'

    def flush():
        nonlocal done, tokens, peak
        if not ids:
            return
        with torch.inference_mode():
            emb = model.encode(texts, batch_size=args.batch_size, is_query=False,
                               show_progress_bar=False, convert_to_numpy=True)
        tokens += sum(len(v) for v in emb)
        index.add_documents(documents_ids=list(ids), documents_embeddings=emb)
        done += len(ids)
        peak = max(peak, tree_bytes(args.output / 'index'))
        checkpoint('encode_and_index', done=done, tokens=tokens,
                   index_bytes=peak, seconds=round(time.time() - started, 1))
        ids.clear()
        texts.clear()

    with corpus.open(encoding='utf-8') as f:
        for row, line in enumerate(f):
            if args.limit and row >= args.limit:
                break
            item = json.loads(line)
            ids.append(item['id'])
            texts.append(item['t'])
            if len(ids) == 25000:
                flush()
        flush()

    index_bytes = tree_bytes(args.output / 'index')
    checkpoint('retrieve', documents=done, index_bytes=index_bytes)
    retriever = retrieve.ColBERT(index=index)
    with torch.inference_mode():
        q = model.encode([qtext[x] for x in qids], batch_size=32, is_query=True,
                         show_progress_bar=False, convert_to_numpy=True)
    scored = retriever.retrieve(queries_embeddings=q, k=10)

    weight = [1 / math.log2(i + 2) for i in range(10)]
    ndcg, mrr, judged = 0.0, 0.0, 0
    per_query = {}
    for qid, hits in zip(qids, scored):
        relevant = {d: g for d, g in qrels[qid].items() if g > 0}
        if not relevant:
            continue
        judged += 1
        ranked = [h['id'] for h in hits][:10]
        grades = [relevant.get(d, 0) for d in ranked]
        ideal = sum(a * b for a, b in zip(sorted(relevant.values(), reverse=True), weight))
        value = sum(a * b for a, b in zip(grades, weight)) / ideal
        rr = next((1 / (i + 1) for i, g in enumerate(grades) if g > 0), 0.0)
        per_query[qid] = dict(ndcg_at10=value, mrr_at10=rr)
        ndcg += value
        mrr += rr

    result = dict(dataset=args.dataset, model='lightonai/LateOn', snapshot=str(SNAP),
                  documents=done, limit=args.limit, tokens=tokens,
                  mean_tokens_per_document=tokens / done if done else 0,
                  nbits=args.nbits, kmeans_niters=args.kmeans_niters,
                  index_bytes=index_bytes, peak_index_bytes=peak,
                  index_bytes_per_document=index_bytes / done if done else 0,
                  queries=judged, ndcg_at10=ndcg / judged if judged else 0,
                  mrr_at10=mrr / judged if judged else 0, per_query=per_query,
                  scope='PLAID index built by pylate; quality on the campaign 400 queries; '
                        'no PIR layout or private cost is claimed here',
                  started=started, finished=time.time())
    save(args.output / 'RESULT.json', result)
    print(json.dumps({k: v for k, v in result.items() if k != 'per_query'}, indent=1), flush=True)


if __name__ == '__main__':
    main()
