"""Tiptoe on the image-query Wiki6M test set: its own ranking and its top-32 reranked by jina-reranker-m0, with the
metric definitions of the image chain's score_img.py. Reuses the chain's CE scores where a (query, document) pair
was already scored. usage: score_tiptoe_img.py ROOT   (ROOT/tiptoe_results/queries.jsonl -> ROOT/RESULTS.json)"""
import gzip, json, sys, time
from pathlib import Path
import numpy as np

sys.path.insert(0, "/encore/runs/imgquery_infoseek_1103/src")
from common import GZ, record, save  # noqa: E402
from score_img import BUILDS, CE_DIR, RERANKER, mean, metric  # noqa: E402


def main():
    root = Path(sys.argv[1])
    prep = BUILDS / "s1" / "prepared_test"
    ids = json.loads((prep / "doc_ids.json").read_text())
    qids = json.loads((prep / "query_ids.json").read_text())
    images = dict(zip(qids, json.loads((prep / "query_texts.json").read_text())))
    rels = {q: {d: float(g) for d, g in r.items() if g > 0} for q, r in json.loads((prep / "qrels.json").read_text()).items()}
    items = [json.loads(l) for l in (root / "tiptoe_results/queries.jsonl").read_text().splitlines()]
    ranked = {q: [ids[s["Row"]] for s in v["scores"]] for q, v in zip(qids, items)}

    scores = {}
    for f in sorted(CE_DIR.glob("scores_*.json")):
        scores.update(json.loads(f.read_text()))
    own = root / "ce_scores.json"
    if own.exists():
        scores.update(json.loads(own.read_text()))
    texts = json.loads((CE_DIR / "texts.json").read_text())
    todo = [(q, d) for q in qids for d in ranked[q][:32] if f"test|{q}|{d}" not in scores]
    missing = {d for _, d in todo if d not in texts}
    if missing:
        with gzip.open(GZ, "rt", encoding="utf-8") as f:
            for line in f:
                i = line.find('"wikidata_id": "') + 16
                wid = line[i:line.index('"', i)]
                if wid in missing and wid not in texts:
                    texts[wid] = record(json.loads(line))
    if todo:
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
        new = {}
        for i in range(0, len(todo), 16):
            batch = todo[i:i + 16]
            with torch.no_grad():
                v = model.compute_score([[images[q], texts[d]] for q, d in batch], query_type="image", doc_type="text", batch_size=16)
            for (q, d), s in zip(batch, np.atleast_1d(np.asarray(v, dtype=np.float64)).tolist()):
                new[f"test|{q}|{d}"] = s
            if (i // 16) % 50 == 0:
                save(own, new); print(json.dumps(dict(done=len(new), of=len(todo))), flush=True)
        save(own, new)
        scores.update(new)

    def rerank(q):
        return sorted(ranked[q][:32], key=lambda d: (-scores[f"test|{q}|{d}"], d))
    result = dict(tiptoe=mean([metric(ranked[q], rels[q], ranked[q]) for q in qids]),
                  tiptoe_ce=mean([metric(rerank(q), rels[q], ranked[q]) for q in qids]),
                  new_ce_pairs=len(todo), finished=time.time())
    save(root / "RESULTS.json", result)
    print(json.dumps(result, indent=1), flush=True)


if __name__ == "__main__":
    main()
