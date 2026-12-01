"""Candidates of every system -> jina-reranker-m0 (text query, image document) on each list's top 32 -> metrics with
graded NIST gains (nDCG@10 over grades 1 and 2, ideal from all positives), MRR@10, Hit@10, Crecall@32 and judged@10
(the share of the top 10 that NIST judged at any grade; unjudged images count as non-relevant in every metric).
Ranking files hold one line of corpus row indices per query, in query order. One CE cache serves all systems.
usage: score_atomic.py todo [name=rankings.txt ...] | ce K N | metrics [name=rankings.txt ...]"""
import json, math, sys, time
from pathlib import Path
import numpy as np
from common import BUILDS, CORPUS, D, DRY, GRID, QSET, SEEDS, image_files, save

CE_DIR, RES = D / "ce", D / "results"
CE_P = (64, 128)
RERANKER = "/encore/base/hf_cache/hub/models--jinaai--jina-reranker-m0/snapshots/94bfe0aeb2d4dd7978362699cddd5893d4e0adc8"
PREP = BUILDS / "s1" / f"prepared_{QSET}"


def courier():
    out = dict(qids=json.loads((PREP / "query_ids.json").read_text()), rels=json.loads((PREP / "qrels.json").read_text()),
               texts=dict(zip(json.loads((PREP / "query_ids.json").read_text()), json.loads((PREP / "query_texts.json").read_text()))),
               exact10=json.loads((PREP / "exact_top10.json").read_text()), exact32=json.loads((PREP / "exact_top32.json").read_text()),
               fp32={}, saq={}, saq1={})
    for s in SEEDS:
        ex = json.loads((BUILDS / f"s{s}" / f"prepared_{QSET}" / "exact_candidates.json").read_text())
        sq = json.loads((BUILDS / f"s{s}" / f"saq_candidates_{QSET}.json").read_text())
        out["fp32"][s] = {c["p"]: c["routed"] for c in ex["configs"]}
        out["saq"][s] = {c["p"]: c["routed"] for c in sq["configs"]}
        b1 = BUILDS / f"s{s}" / f"saq_candidates_{QSET}_b1.json"
        if b1.exists():
            out["saq1"][s] = {c["p"]: c["routed"] for c in json.loads(b1.read_text())["configs"]}
    out["scored_qids"] = out["qids"][:3] if DRY else out["qids"]
    return out


def ranking_arms(args, qids):
    ids = json.loads((CORPUS / "doc_ids.json").read_text())
    arms = {}
    for a in args:
        name, path = a.split("=", 1)
        lines = Path(path).read_text().splitlines()
        assert len(lines) == len(qids), (name, len(lines), len(qids))
        arms[name] = {q: [ids[int(x)] for x in line.split()][:100] for q, line in zip(qids, lines)}
    return arms


def lists_of(d, arms):
    lists = [d["exact32"]]
    for s in SEEDS:
        for p in CE_P:
            lists += [d["fp32"][s][p], d["saq"][s][p]] + ([d["saq1"][s][p]] if s in d["saq1"] else [])
    return lists + list(arms.values())


def cached():
    scores = {}
    for f in sorted(CE_DIR.glob("ce_*.json")):
        scores.update(json.loads(f.read_text()))
    return scores


def todo(args):
    CE_DIR.mkdir(exist_ok=True)
    d = courier()
    arms = ranking_arms(args, d["qids"])
    scores = cached()
    work = sorted({(q, doc) for lst in lists_of(d, arms) for q in d["scored_qids"] for doc in lst[q][:32] if f"{q}|{doc}" not in scores})
    written = image_files({doc for _, doc in work}, CE_DIR / "images")
    save(CE_DIR / "todo.json", dict(pairs=work, texts=d["texts"]))
    print(json.dumps(dict(todo=len(work), new_images=written)), flush=True)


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
    t = json.loads((CE_DIR / "todo.json").read_text())
    path = CE_DIR / f"ce_{k:02d}.json"
    scores = json.loads(path.read_text()) if path.exists() else {}
    work = [(q, doc) for q, doc in t["pairs"][k::n] if f"{q}|{doc}" not in scores]
    t0 = time.time()
    for i in range(0, len(work), 16):
        batch = work[i:i + 16]
        with torch.no_grad():
            v = model.compute_score([[t["texts"][q], str(CE_DIR / "images" / f"{doc}.webp")] for q, doc in batch],
                                    query_type="text", doc_type="image", batch_size=16)
        for (q, doc), s in zip(batch, np.atleast_1d(np.asarray(v, dtype=np.float64)).tolist()):
            scores[f"{q}|{doc}"] = s
        if (i // 16) % 50 == 0:
            save(path, scores)
            print(json.dumps(dict(worker=k, done=i + len(batch), of=len(work), pairs_per_s=round((i + len(batch)) / (time.time() - t0), 2))), flush=True)
    save(path, scores)
    print("ce done", k, len(work), flush=True)


def metric(ranked, judged, candidates=None):
    positive = {doc: float(g) for doc, g in judged.items() if g > 0}
    gains = [positive.get(doc, 0.0) for doc in ranked[:10]]
    ideal = sorted(positive.values(), reverse=True)[:10]
    ndcg = sum(g / math.log2(i + 2) for i, g in enumerate(gains)) / sum(g / math.log2(i + 2) for i, g in enumerate(ideal))
    m = dict(ndcg10=ndcg, mrr10=next((1.0 / (i + 1) for i, g in enumerate(gains) if g > 0), 0.0),
             hit10=float(any(g > 0 for g in gains)), judged10=sum(doc in judged for doc in ranked[:10]) / 10)
    if candidates is not None:
        m["crecall32"] = len(set(candidates[:32]) & set(positive)) / len(positive)
    return m


def mean(ms):
    return {k: float(np.mean([m[k] for m in ms])) for k in ms[0]}


def metrics(args):
    RES.mkdir(exist_ok=True)
    d = courier()
    arms = ranking_arms(args, d["qids"])
    scores = cached()
    qids, rels = d["scored_qids"], d["rels"]
    assert all(any(g > 0 for g in rels[q].values()) for q in qids)

    def rerank(q, lst):
        return sorted(lst[:32], key=lambda doc: (-scores[f"{q}|{doc}"], doc))

    def arm(lists, ce_too=True):
        own = mean([metric(lists[q], rels[q], lists[q]) for q in qids])
        return dict(own=own, ce=mean([metric(rerank(q, lists[q]), rels[q], lists[q]) for q in qids])) if ce_too else dict(own=own)
    r = dict(exhaustive=dict(own=mean([metric(d["exact10"][q], rels[q], d["exact32"][q]) for q in qids]),
                             ce=mean([metric(rerank(q, d["exact32"][q]), rels[q], d["exact32"][q]) for q in qids])))
    for s in SEEDS:
        for p in GRID:
            r[f"courier_saq2_p{p}_s{s}"] = arm(d["saq"][s][p], p in CE_P)
            r[f"ivf_fp32_p{p}_s{s}"] = arm(d["fp32"][s][p], p in CE_P)
            if s in d["saq1"]:
                r[f"courier_saq1_p{p}_s{s}"] = arm(d["saq1"][s][p], p in CE_P)
    for name, lists in arms.items():
        r[name] = arm(lists)
    groups = {}
    for name in r:
        base = name.rsplit("_s", 1)[0] if name[-3:-1] == "_s" else name
        groups.setdefault(base, []).append(name)
    summary = {base: {part: mean([r[n][part] for n in names]) for part in r[names[0]]} | dict(runs=len(names))
               for base, names in groups.items()}
    save(RES / "RESULTS.json", dict(summary=summary, per_run=r, rankings=args, scored_pairs=len(scores), finished=time.time()))
    lines = ["| system | runs | nDCG@10 | judged@10 | MRR@10 | Crecall@32 | + CE nDCG@10 | + CE judged@10 |", "|---|---|---|---|---|---|---|---|"]
    for base, s in summary.items():
        if base.startswith(("courier", "ivf")) and not any(f"_p{p}" == base[-len(f'_p{p}'):] for p in CE_P):
            continue
        ce = s.get("ce")
        lines.append(f"| {base} | {s['runs']} | {100 * s['own']['ndcg10']:.2f} | {100 * s['own']['judged10']:.1f} | {100 * s['own']['mrr10']:.2f} | "
                     f"{100 * s['own'].get('crecall32', float('nan')):.2f} | " + (f"{100 * ce['ndcg10']:.2f} | {100 * ce['judged10']:.1f} |" if ce else "- | - |"))
    (RES / "TABLE.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "ce":
        ce(int(sys.argv[2]), int(sys.argv[3]))
    else:
        {"todo": todo, "metrics": metrics}[mode](sys.argv[2:])
