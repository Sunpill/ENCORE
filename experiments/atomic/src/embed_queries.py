"""The 74 TREC 2023 image-suggestion topics with NIST judgments: query text = page title. section title. section text,
embedded with the jina-clip-v2 text tower (bf16, 768, normalized). qrels keep every judged grade (0, 1, 2), so judged@10
can be measured; metrics use the positive grades as gains."""
import json, time
import numpy as np, torch
from transformers import AutoModel
from common import DATA, QSET, QSETS, SNAP, parts, D, query_text, save


def main():
    topics = [json.loads(l) for l in open(DATA / "nist2023/query.jsonl", encoding="utf-8")]
    qrels = {}
    for l in open(DATA / "nist2023/qrels.jsonl", encoding="utf-8"):
        r = json.loads(l)
        qrels.setdefault(r["query-id"], {})[r["corpus-id"]] = int(r["score"])
    topics = [t for t in topics if t["id"] in qrels]
    have = set()
    for k, p in parts():
        have.update(json.loads((D / f"emb/ids_{k}_{p}.json").read_text()))
    out = QSETS / QSET
    out.mkdir(parents=True, exist_ok=True)
    texts = [query_text(t) for t in topics]
    m = AutoModel.from_pretrained(SNAP, trust_remote_code=True, torch_dtype=torch.bfloat16).to("cuda").eval()
    with torch.no_grad():
        q = np.asarray(m.encode_text(texts, truncate_dim=768, batch_size=16), dtype=np.float32)
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    np.save(out / "queries.npy", q)
    save(out / "query_ids.json", [t["id"] for t in topics])
    save(out / "query_texts.json", texts)
    save(out / "qrels.json", {t["id"]: qrels[t["id"]] for t in topics})
    judged = [d for t in topics for d in qrels[t["id"]]]
    pos = [d for t in topics for d, g in qrels[t["id"]].items() if g > 0]
    save(QSETS / "QUERIES.json", dict(queries=len(topics), judgments=len(judged), positives=len(pos),
                                     judged_in_corpus=float(np.mean([d in have for d in judged])),
                                     positives_in_corpus=float(np.mean([d in have for d in pos])),
                                     text_rule="page_title. section_title. context_section_description", truncate_dim=768,
                                     finished=time.time()))
    print("queries", len(topics), "judged in corpus", np.mean([d in have for d in judged]), flush=True)


if __name__ == "__main__":
    main()
