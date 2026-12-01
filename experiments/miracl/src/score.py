"""ettin-reranker-17m on the first 32 candidates of every list of the MIRACL-en builds at L, and the metrics of the published
runs: nDCG@10 and MRR@10 over the qrels (cross-encoder score descending, document id ascending), nDCG@10 on the candidate
order alone ("own"), Crecall@32 = |first 32 AND relevant| / |relevant|, and, because MIRACL judges only pooled passages,
Judged@10 (share of the reranked top 10 that has a judgment) and the condensed nDCG'@10 (unjudged passages removed before
cutting at 10). The cross-encoder reads the query and the first 2 KiB of field t, FP32, batch 64; scores are cached in
ce/scores.json. The exhaustive FP32 top 256 (prepare.py) is the reference row. p is chosen on the 400 train queries by the
0.5-point rule used for Wiki6M: the smallest p in {64, 128} whose MRR@10 and nDCG@10 of the first seed's FP32 + CE lists both
lie within 0.5 points of the best. CE=150m scores with ettin-reranker-150m instead (ce/scores_150m.json, results/L<L>_150m.json).
usage: [CE=150m] score.py ROOT L"""
import json, math, os, sys, time
from pathlib import Path

import numpy as np

CE_MODEL = os.environ.get("CE", "17m")
CE_SNAPSHOT = {"17m": "/encore/base/hf_cache/hub/models--cross-encoder--ettin-reranker-17m-v1/snapshots/9e4aa35321a6dd1a43ca313f500c4b4f7cfb5cc6",
               "150m": "/encore/base/hf_cache/hub/models--cross-encoder--ettin-reranker-150m-v1/snapshots/025501c4e0f9bbeb4c5b198318e0089ff061cc14"}[CE_MODEL]
TAG = "" if CE_MODEL == "17m" else f"_{CE_MODEL}"
SEEDS = (1, 2, 3)
METRICS = ("ce_ndcg10", "ce_mrr10", "own_ndcg10", "crecall32", "judged10", "ce_ndcg10_condensed")
CHOICES = (64, 128)


def save(path, value):
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False))
    tmp.replace(path)


def ndcg10(ranked, relevant, ideal):
    return sum(relevant.get(doc, 0) / math.log2(i + 2) for i, doc in enumerate(ranked[:10])) / ideal


def mrr10(ranked, relevant):
    return next((1 / (i + 1) for i, doc in enumerate(ranked[:10]) if doc in relevant), 0.0)


def metrics(l, qids, qrels, cache):
    m = []
    for q in qids:
        judged = qrels[q]
        relevant = {doc: g for doc, g in judged.items() if g > 0}
        ideal = sum(g / math.log2(i + 2) for i, g in enumerate(sorted(relevant.values(), reverse=True)[:10]))
        docs = l[q][:32]
        assert len(docs) == len(set(docs)) == 32
        ranked = sorted(docs, key=lambda doc: (-cache[f"{q}\t{doc}"], doc))
        m.append((ndcg10(ranked, relevant, ideal), mrr10(ranked, relevant), ndcg10(docs, relevant, ideal),
                  len(set(docs) & relevant.keys()) / len(relevant), sum(doc in judged for doc in ranked[:10]) / 10,
                  ndcg10([doc for doc in ranked if doc in judged], relevant, ideal)))
    return dict(zip(METRICS, map(float, np.mean(m, axis=0))))


def main():
    root, L = Path(sys.argv[1]), int(sys.argv[2])
    pre = root / "prepared"
    split = {}
    for name, d in (("dev", pre), ("train", pre / "train")):
        split[name] = dict(qids=json.loads((d / "query_ids.json").read_text()), qtext=json.loads((d / "query_texts.json").read_text()),
                           qrels=json.loads((d / "qrels.json").read_text()))
    lists = {("dev", 0, "exhaustive_fp32"): json.loads((pre / "exhaustive_fp32_top256.json").read_text())}
    seeds = [s for s in SEEDS if (root / "builds" / f"L{L}" / f"s{s}" / "BUILD.json").exists()]
    for s in seeds:
        b = root / "builds" / f"L{L}" / f"s{s}"
        lists |= {("dev", s, f"exact_fp32_p{p}"): v for p, v in json.loads((b / "exact_fp32.json").read_text()).items()}
        lists |= {("dev", s, name): v for name, v in json.loads((b / "candidates.json").read_text()).items()}
    first = json.loads((root / "builds" / f"L{L}" / f"s{seeds[0]}" / "exact_fp32_train.json").read_text())
    lists |= {("train", seeds[0], f"exact_fp32_p{p}"): first[str(p)] for p in CHOICES}

    cache_path = root / "ce" / f"scores{TAG}.json"
    cache_path.parent.mkdir(exist_ok=True)
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    need = sorted({(sp, q, doc) for (sp, _, _), l in lists.items() for q in split[sp]["qids"] for doc in l[q][:32]
                   if f"{q}\t{doc}" not in cache})
    print(json.dumps(dict(lists=len(lists), new_pairs=len(need))), flush=True)
    if need:
        wanted = {doc for _, _, doc in need}
        texts = {}
        with (root / "data" / "docs_ordered.jsonl").open() as f:
            for line in f:
                o = json.loads(line)
                if o["id"] in wanted:
                    texts[o["id"]] = o["t"].encode("utf-8")[:2048].decode("utf-8", errors="ignore")
        assert wanted == texts.keys()
        from sentence_transformers import CrossEncoder
        ce = CrossEncoder(CE_SNAPSHOT, device="cuda")
        t0 = time.time()
        for i in range(0, len(need), 8192):
            chunk = need[i:i + 8192]
            v = ce.predict([(split[sp]["qtext"][q], texts[doc]) for sp, q, doc in chunk], batch_size=64, show_progress_bar=False)
            assert np.isfinite(v).all()
            cache |= {f"{q}\t{doc}": float(x) for (_, q, doc), x in zip(chunk, v)}
            save(cache_path, cache)
            print(json.dumps(dict(done=i + len(chunk), of=len(need), pairs_per_s=round((i + len(chunk)) / (time.time() - t0)))), flush=True)

    per = {}
    for (sp, s, name), l in lists.items():
        per.setdefault(sp, {}).setdefault(name, {})[s] = metrics(l, split[sp]["qids"], split[sp]["qrels"], cache)
    summary = {sp: {name: {k: float(np.mean([v[k] for v in runs.values()])) for k in METRICS} | dict(runs=len(runs))
                    for name, runs in names.items()} for sp, names in per.items()}
    sel = {p: summary["train"][f"exact_fp32_p{p}"] for p in CHOICES}
    best = {k: max(v[k] for v in sel.values()) for k in ("ce_ndcg10", "ce_mrr10")}
    chosen = next(p for p in CHOICES if all(sel[p][k] >= best[k] - 0.005 for k in best))
    (root / "results").mkdir(exist_ok=True)
    save(root / "results" / f"L{L}{TAG}.json", dict(L=L, ce=CE_MODEL, seeds=seeds, NQ=len(split["dev"]["qids"]), selected_p=chosen,
                                              selection=dict(queries="400 train", seed=seeds[0], rule="0.5-point, FP32 + CE", values=sel),
                                              summary=summary, per_seed=per))
    print(f"selected p = {chosen} on 400 train queries: " + ", ".join(f"p{p} nDCG {100 * v['ce_ndcg10']:.2f} MRR {100 * v['ce_mrr10']:.2f}" for p, v in sel.items()))
    for name in sorted(summary["dev"]):
        v = summary["dev"][name]
        print(f"dev L{L} {name:18s} runs {v['runs']}  CE nDCG@10 {100 * v['ce_ndcg10']:.2f}  MRR {100 * v['ce_mrr10']:.2f}  own {100 * v['own_ndcg10']:.2f}  "
              f"Crec@32 {100 * v['crecall32']:.2f}  Judged@10 {100 * v['judged10']:.1f}  nDCG'@10 {100 * v['ce_ndcg10_condensed']:.2f}", flush=True)


if __name__ == "__main__":
    main()
