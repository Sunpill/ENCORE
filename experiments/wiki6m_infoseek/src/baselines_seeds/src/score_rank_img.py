"""Ranking files (row indices into the image-query test build) -> each run's own ranking and its top-32 reranked by
jina-reranker-m0, with score_img.py's metric definitions. CE scores are cached per (query, document) across the image
chain, the BEIR-4 Tiptoe run and this one, so only new pairs are scored.
usage: score_rank_img.py todo OUT name=rankings.txt ... | ce OUT K N | metrics OUT name=rankings.txt ..."""
import gzip, json, sys, time
from pathlib import Path
import numpy as np

IMG = Path("/encore/runs/imgquery_infoseek_1103")
sys.path.insert(0, str(IMG / "src"))
from common import GZ, record, save  # noqa: E402
from score_img import BUILDS, CE_DIR, RERANKER, mean, metric  # noqa: E402

PREP = BUILDS / "s1" / "prepared_test"
CACHES = sorted(CE_DIR.glob("scores_*.json")) + [Path("/encore/runs/beir4_baselines_1103/imgquery/tiptoe/ce_scores.json")]


def arms(args):
    ids = json.loads((PREP / "doc_ids.json").read_text())
    qids = json.loads((PREP / "query_ids.json").read_text())
    out = {}
    for a in args:
        name, path = a.split("=", 1)
        lines = Path(path).read_text().splitlines()
        assert len(lines) == len(qids), (name, len(lines))
        out[name] = {q: [ids[int(x)] for x in line.split()][:100] for q, line in zip(qids, lines)}
    return qids, out


def cached(out):
    scores = {}
    for f in CACHES + sorted(out.glob("ce_*.json")):
        scores.update(json.loads(f.read_text()))
    return scores


def todo(out, args):
    out.mkdir(parents=True, exist_ok=True)
    qids, lists = arms(args)
    scores = cached(out)
    work = sorted({(q, d) for L in lists.values() for q in qids for d in L[q][:32] if f"test|{q}|{d}" not in scores})
    texts = json.loads((CE_DIR / "texts.json").read_text())
    need = {d for _, d in work} - texts.keys()
    if need:
        with gzip.open(GZ, "rt", encoding="utf-8") as f:
            for line in f:
                i = line.find('"wikidata_id": "') + 16
                wid = line[i:line.index('"', i)]
                if wid in need and wid not in texts:
                    texts[wid] = record(json.loads(line))
    images = dict(zip(qids, json.loads((PREP / "query_texts.json").read_text())))
    save(out / "todo.json", dict(pairs=work, images=images, texts={d: texts[d] for _, d in work}))
    print(json.dumps(dict(todo=len(work), new_texts=len(need))), flush=True)


def ce(out, k, n):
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
    t = json.loads((out / "todo.json").read_text())
    path = out / f"ce_{k:02d}.json"
    scores = json.loads(path.read_text()) if path.exists() else {}
    work = [(q, d) for q, d in t["pairs"][k::n] if f"test|{q}|{d}" not in scores]
    t0 = time.time()
    for i in range(0, len(work), 16):
        batch = work[i:i + 16]
        with torch.no_grad():
            v = model.compute_score([[t["images"][q], t["texts"][d]] for q, d in batch], query_type="image", doc_type="text", batch_size=16)
        for (q, d), s in zip(batch, np.atleast_1d(np.asarray(v, dtype=np.float64)).tolist()):
            scores[f"test|{q}|{d}"] = s
        if (i // 16) % 50 == 0:
            save(path, scores)
            print(json.dumps(dict(worker=k, done=i + len(batch), of=len(work), pairs_per_s=round((i + len(batch)) / (time.time() - t0), 2))), flush=True)
    save(path, scores)
    print("ce done", k, len(work), flush=True)


def metrics(out, args):
    qids, lists = arms(args)
    rels = {q: {d: float(g) for d, g in r.items() if g > 0} for q, r in json.loads((PREP / "qrels.json").read_text()).items()}
    scores = cached(out)

    def rerank(L, q):
        return sorted(L[q][:32], key=lambda d: (-scores[f"test|{q}|{d}"], d))
    res = {name: dict(own=mean([metric(L[q], rels[q], L[q]) for q in qids]),
                      ce=mean([metric(rerank(L, q), rels[q], L[q]) for q in qids])) for name, L in lists.items()}
    save(out / "RESULTS.json", dict(arms=res, rankings=args, finished=time.time()))
    for name, r in res.items():
        print(name, " ".join(f"{k} {100 * v:.2f}" for k, v in r["own"].items()), "| +CE", " ".join(f"{k} {100 * v:.2f}" for k, v in r["ce"].items()), flush=True)


if __name__ == "__main__":
    mode, out = sys.argv[1], Path(sys.argv[2])
    if mode == "ce":
        ce(out, int(sys.argv[3]), int(sys.argv[4]))
    else:
        {"todo": todo, "metrics": metrics}[mode](out, sys.argv[3:])
