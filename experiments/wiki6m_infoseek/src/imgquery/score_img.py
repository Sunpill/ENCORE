"""Candidates -> jina-reranker-m0 (image query, 2 KiB text record) -> metrics, with score_seed.py's metric definitions.
usage: score_img.py pairs | score_img.py ce K N | score_img.py metrics"""
import gzip, json, math, sys, time
from pathlib import Path
import numpy as np
from common import BUILDS, D, DRY, GRID, GZ, QSETS, SEEDS, record, save

CE_DIR, RES = D / "ce", D / "results"
CE_P = (64, 128)
RERANKER = "/encore/base/hf_cache/hub/models--jinaai--jina-reranker-m0/snapshots/94bfe0aeb2d4dd7978362699cddd5893d4e0adc8"


def load(qset):
    first = BUILDS / "s1" / f"prepared_{qset}"
    out = dict(qids=json.loads((first / "query_ids.json").read_text()),
               rels=json.loads((first / "qrels.json").read_text()),
               images=dict(zip(json.loads((first / "query_ids.json").read_text()), json.loads((first / "query_texts.json").read_text()))),
               exact10=json.loads((first / "exact_top10.json").read_text()),
               exact32=json.loads((first / "exact_top32.json").read_text()), fp32={}, saq={})
    for s in SEEDS:
        ex = json.loads((BUILDS / f"s{s}" / f"prepared_{qset}" / "exact_candidates.json").read_text())
        sq = json.loads((BUILDS / f"s{s}" / f"saq_candidates_{qset}.json").read_text())
        out["fp32"][s] = {c["p"]: c["routed"] for c in ex["configs"]}
        out["saq"][s] = {c["p"]: c["routed"] for c in sq["configs"]}
    return out


def ce_lists(qset, d):
    lists = [d["exact32"]]
    seeds = (1,) if qset == "dev" else SEEDS
    for s in seeds:
        for p in CE_P:
            lists.append(d["fp32"][s][p])
            if qset == "test":
                lists.append(d["saq"][s][p])
    return lists


def pairs():
    CE_DIR.mkdir(exist_ok=True)
    need, out = set(), {}
    for qset in ("dev", "test"):
        d = load(qset)
        if DRY:
            d["qids"] = d["qids"][:3]
        ps = sorted({(q, doc) for lst in ce_lists(qset, d) for q in d["qids"] for doc in lst[q][:32]})
        out[qset] = [[q, doc, d["images"][q]] for q, doc in ps]
        need.update(doc for _, doc in ps)
    texts = {}
    with gzip.open(GZ, "rt", encoding="utf-8") as f:
        for line in f:
            i = line.find('"wikidata_id": "') + 16
            wid = line[i:line.index('"', i)]
            if wid in need and wid not in texts:
                texts[wid] = record(json.loads(line))
    assert len(texts) == len(need), (len(texts), len(need))
    save(CE_DIR / "texts.json", texts)
    save(CE_DIR / "pairs.json", out)
    print("pairs", {k: len(v) for k, v in out.items()}, "docs", len(texts), flush=True)


def ce(k, n):
    import torch
    from transformers import AutoModel
    from transformers.models.qwen2_vl.modeling_qwen2_vl import Qwen2VLForConditionalGeneration
    forward = Qwen2VLForConditionalGeneration.forward

    def drop(self, *a, **kw):
        kw.pop("mm_token_type_ids", None)
        return forward(self, *a, **kw)
    Qwen2VLForConditionalGeneration.forward = drop
    model = AutoModel.from_pretrained(RERANKER, torch_dtype=torch.bfloat16, trust_remote_code=True,
                                      attn_implementation="eager").to("cuda").eval()
    texts = json.loads((CE_DIR / "texts.json").read_text())
    allp = json.loads((CE_DIR / "pairs.json").read_text())
    work = [(qset, q, doc, img) for qset in ("dev", "test") for q, doc, img in allp[qset]]
    queries = sorted({(w[0], w[1]) for w in work})
    mine = set(queries[k::n])
    work = [w for w in work if (w[0], w[1]) in mine]
    out_path = CE_DIR / f"scores_{k:02d}.json"
    scores = json.loads(out_path.read_text()) if out_path.exists() else {}
    t0, done = time.time(), 0
    for i in range(0, len(work), 16):
        batch = [w for w in work[i:i + 16] if f"{w[0]}|{w[1]}|{w[2]}" not in scores]
        if not batch:
            continue
        with torch.no_grad():
            v = model.compute_score([[img, texts[doc]] for _, _, doc, img in batch], query_type="image", doc_type="text", batch_size=16)
        for w, s in zip(batch, np.atleast_1d(np.asarray(v, dtype=np.float64)).tolist()):
            scores[f"{w[0]}|{w[1]}|{w[2]}"] = s
        done += len(batch)
        if (i // 16) % 50 == 0:
            save(out_path, scores)
            print(json.dumps(dict(worker=k, done=done, of=len(work), pairs_per_s=round(done / (time.time() - t0), 2))), flush=True)
    save(out_path, scores)
    print("ce done", k, len(scores), flush=True)


def metric(ranked, positive, candidates=None, exact10=None, est10=None):
    gains = [positive.get(doc, 0.0) for doc in ranked[:10]]
    ideal = sorted(positive.values(), reverse=True)[:10]
    ndcg = sum(g / math.log2(i + 2) for i, g in enumerate(gains)) / sum(g / math.log2(i + 2) for i, g in enumerate(ideal))
    mrr = next((1.0 / (i + 1) for i, g in enumerate(gains) if g > 0), 0.0)
    m = dict(ndcg10=ndcg, mrr10=mrr, hit10=float(any(g > 0 for g in gains)))
    if candidates is not None:
        m["crecall32"] = len(set(candidates[:32]) & set(positive)) / len(positive)
    if exact10 is not None and est10 is not None:
        m["ann_top10_agreement"] = len(set(est10[:10]) & set(exact10)) / 10
    return m


def mean(ms):
    return {k: float(np.mean([m[k] for m in ms])) for k in ms[0]}


def metrics():
    RES.mkdir(exist_ok=True)
    scores = {}
    for f in sorted(CE_DIR.glob("scores_*.json")):
        scores.update(json.loads(f.read_text()))
    result = {}
    for qset in ("dev", "test"):
        d = load(qset)
        if DRY:
            d["qids"] = d["qids"][:3]
        rels = {q: {doc: float(g) for doc, g in d["rels"][q].items() if g > 0} for q in d["qids"]}

        def rerank(q, lst):
            return sorted(lst[:32], key=lambda doc: (-scores[f"{qset}|{q}|{doc}"], doc))

        r = dict(exhaustive_bi=mean([metric(d["exact10"][q], rels[q]) for q in d["qids"]]),
                 exhaustive_ce=mean([metric(rerank(q, d["exact32"][q]), rels[q], d["exact32"][q]) for q in d["qids"]]))
        seeds = (1,) if qset == "dev" else SEEDS
        for s in seeds:
            for p in GRID:
                fp, sq = d["fp32"][s][p], d["saq"][s][p]
                r[f"s{s}_p{p}_fp32_est"] = mean([metric(fp[q], rels[q], fp[q], d["exact10"][q], fp[q]) for q in d["qids"]])
                r[f"s{s}_p{p}_saq2_est"] = mean([metric(sq[q], rels[q], sq[q], d["exact10"][q], sq[q]) for q in d["qids"]])
                if p in CE_P:
                    r[f"s{s}_p{p}_fp32_ce"] = mean([metric(rerank(q, fp[q]), rels[q], fp[q]) for q in d["qids"]])
                    if qset == "test":
                        r[f"s{s}_p{p}_saq2_ce"] = mean([metric(rerank(q, sq[q]), rels[q], sq[q]) for q in d["qids"]])
        result[qset] = r
    dev = result["dev"]
    best_m = max(dev[f"s1_p{p}_fp32_ce"]["mrr10"] for p in CE_P)
    best_n = max(dev[f"s1_p{p}_fp32_ce"]["ndcg10"] for p in CE_P)
    ok = [p for p in CE_P if best_m - dev[f"s1_p{p}_fp32_ce"]["mrr10"] <= 0.005 and best_n - dev[f"s1_p{p}_fp32_ce"]["ndcg10"] <= 0.005]
    regret = lambda p: max(best_m - dev[f"s1_p{p}_fp32_ce"]["mrr10"], best_n - dev[f"s1_p{p}_fp32_ce"]["ndcg10"])
    p_sel = min(ok) if ok else min(CE_P, key=lambda p: (regret(p), p))
    test = result["test"]
    summary = dict(p_selected_on_dev=p_sel, exhaustive_bi=test["exhaustive_bi"], exhaustive_ce=test["exhaustive_ce"])
    for p in CE_P:
        for arm in ("fp32_ce", "saq2_ce", "saq2_est", "fp32_est"):
            summary[f"p{p}_{arm}_mean3"] = mean([test[f"s{s}_p{p}_{arm}"] for s in SEEDS])
    summary["ann_curve_test_mean3"] = {p: {arm: mean([test[f"s{s}_p{p}_{arm}"] for s in SEEDS])["ann_top10_agreement"]
                                           for arm in ("fp32_est", "saq2_est")} for p in GRID}
    save(RES / "RESULTS.json", dict(summary=summary, per_cell=result, scored_pairs=len(scores), finished=time.time()))
    rows = [("Exhaustive bi-encoder", test["exhaustive_bi"]), ("Exhaustive top-32 + CE", test["exhaustive_ce"])]
    for p in CE_P:
        rows += [(f"COURIER SAQ2 p={p} est-only", summary[f"p{p}_saq2_est_mean3"]),
                 (f"COURIER SAQ2 p={p} + CE", summary[f"p{p}_saq2_ce_mean3"]),
                 (f"IVF FP32 p={p} + CE", summary[f"p{p}_fp32_ce_mean3"])]
    lines = [f"p selected on dev (seed 1, FP32+CE rule): {p_sel}", "",
             "| arm (test 400, 3-seed mean) | nDCG@10 | MRR@10 | Hit@10 | Crecall@32 | ANN top-10 |", "|---|---|---|---|---|---|"]
    for name, m in rows:
        lines.append(f"| {name} | " + " | ".join(f"{100 * m[k]:.2f}" if k in m else "-" for k in
                                                   ("ndcg10", "mrr10", "hit10", "crecall32", "ann_top10_agreement")) + " |")
    (RES / "TABLE.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    {"pairs": pairs, "metrics": metrics}.get(sys.argv[1], lambda: ce(int(sys.argv[2]), int(sys.argv[3])))()
