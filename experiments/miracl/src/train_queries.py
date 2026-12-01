"""The 400 MIRACL-en train queries that choose p (the 0.5-point rule on the first seed's FP32 + CE lists, as for Wiki6M),
disjoint from the 799 dev queries reported: RandomState(20260915).choice of the 2,863 train topics, kept in topic-file order,
DenseOn-encoded with encode.py's settings and rotated by prepare.py's basis into prepared/train/. usage: train_queries.py ROOT"""
import json, sys
from pathlib import Path

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

SNAPSHOT = "/encore/base/hf_cache/hub/models--lightonai--DenseOn/snapshots/cb9947ebccb33862d24e3c7ca2edb25e51acd887"
COUNT = 400


def save(path, value):
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False))
    tmp.replace(path)


def main():
    root = Path(sys.argv[1])
    raw, pre, out = root / "raw" / "miracl-v1.0-en", root / "prepared", root / "prepared" / "train"
    out.mkdir(exist_ok=True)
    if (out / "TRAIN.json").exists():
        print("already done"); return
    topics = dict(line.split("\t", 1) for line in (raw / "topics/topics.miracl-v1.0-en-train.tsv").read_text(encoding="utf-8").splitlines())
    qrels = {}
    for line in (raw / "qrels/qrels.miracl-v1.0-en-train.tsv").read_text(encoding="utf-8").splitlines():
        qid, _, docid, grade = line.split("\t")
        qrels.setdefault(qid, {})[docid] = int(grade)
    order = list(topics)
    keep = sorted(np.random.RandomState(20260915).choice(len(order), COUNT, replace=False))
    qids = [order[i] for i in keep]
    dev = set(json.loads((pre / "query_ids.json").read_text()))
    known = set(json.loads((pre / "doc_ids.json").read_text()))
    assert not dev & set(qids) and all(any(g > 0 for g in qrels[q].values()) for q in qids)
    assert json.loads((root / "data" / "CONVERT.json").read_text()).get("gate") or all(d in known for q in qids for d in qrels[q])

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    model = SentenceTransformer(SNAPSHOT, device="cuda:0", trust_remote_code=False)
    model.float().eval()
    assert model.max_seq_length == 512 and model.prompts["query"] == "query: "
    with torch.inference_mode(), torch.autocast("cuda", enabled=False):
        q = model.encode([topics[x] for x in qids], prompt_name="query", batch_size=64, convert_to_numpy=True,
                         normalize_embeddings=True, show_progress_bar=False)
    assert q.dtype == np.float32 and q.shape == (COUNT, 768) and np.isfinite(q).all()
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    basis = np.load(pre / "pca.npz")["basis"]
    np.save(out / "queries.npy", q)
    (q @ basis).astype(np.float32).tofile(out / "queries_pca.f32")
    save(out / "query_ids.json", qids)
    save(out / "query_texts.json", {x: topics[x] for x in qids})
    save(out / "qrels.json", {x: qrels[x] for x in qids})
    save(out / "TRAIN.json", dict(NQ=COUNT, of=len(order), seed=20260915, purpose="p selection only"))
    print("train queries", COUNT, flush=True)


if __name__ == "__main__":
    main()
