"""Interim look at the finished mscale sizes: 17M CE nDCG@10 gap to the subsample's exhaustive FP32 + CE, per family and
absolute p, 3-seed means (mscale.py's final score does both scorers over every size). usage: peek_mscale.py ROOT SIZE..."""
import json, math, re, sys
from collections import defaultdict
from pathlib import Path

import numpy as np

root, sizes = Path(sys.argv[1]), sys.argv[2:]
PUB = Path("/encore/archive/miracl/prepared")
qids = json.loads((PUB / "query_ids.json").read_text())
qtext = json.loads((PUB / "query_texts.json").read_text())
qrels = json.loads((PUB / "qrels.json").read_text())
cands = {}
for size in sizes:
    for s in (1, 2, 3):
        top = root / size / f"s{s}"
        cands[size, s, "exhaustive", 0] = json.loads((top / "EXHAUSTIVE.json").read_text())
        for fam in ("c540", "c2159"):
            for p, lists in json.loads((top / fam / "candidates.json").read_text())["routed"].items():
                cands[size, s, fam, int(p)] = lists
wanted = {d for v in cands.values() for docs in v.values() for d in docs}
texts, idre = {}, re.compile(r'"id": "([^"]*)"')
with open("/encore/archive/miracl/data/docs_ordered.jsonl") as f:
    for line in f:
        m = idre.search(line, 0, 200)
        if m and m.group(1) in wanted:
            texts[m.group(1)] = json.loads(line)["t"].encode("utf-8")[:2048].decode("utf-8", errors="ignore")
assert wanted == texts.keys()
pairs = sorted({(q, d) for v in cands.values() for q, docs in v.items() for d in docs})
meta = json.loads(Path("/encore/runs/campaign_0915/quality/nq/ettin-reranker-17m-v1/model_metadata.json").read_text())
import torch
from sentence_transformers import CrossEncoder
torch.backends.cuda.matmul.allow_tf32 = False
ce = CrossEncoder(meta["snapshot"], device="cuda:0")
assert ce.max_length == meta["max_length"]
score = dict(zip(pairs, map(float, ce.predict([(qtext[q], texts[d]) for q, d in pairs], batch_size=64, show_progress_bar=False))))


def ndcg(q, ranked):
    rel = {d for d, g in qrels[q].items() if g > 0}
    ideal = sum(1 / math.log2(i + 2) for i in range(min(10, len(rel))))
    return sum(1 / math.log2(i + 2) for i, d in enumerate(ranked[:10]) if d in rel) / ideal


val = {}
for key, lists in cands.items():
    val[key] = 100 * np.mean([ndcg(q, sorted(lists[q], key=lambda d: (-score[q, d], d))) for q in qids])
gap = defaultdict(list)
for (size, s, fam, p), v in val.items():
    if fam != "exhaustive":
        gap[size, fam, p].append(val[size, s, "exhaustive", 0] - v)
out = dict(pairs=len(pairs), exhaustive={size: float(np.mean([val[size, s, "exhaustive", 0] for s in (1, 2, 3)])) for size in sizes},
           gap={f"{size} {fam} {p}": float(np.mean(v)) for (size, fam, p), v in sorted(gap.items())})
print(json.dumps(out, indent=1))
