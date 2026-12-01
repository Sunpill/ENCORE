"""A 50,000-row copy of the run (the first two encoded chunks, all 799 queries) to test prepare/build/score end to end
before the full encode. usage: gate_setup.py ROOT GATE"""
import json, sys
from pathlib import Path

root, gate = Path(sys.argv[1]), Path(sys.argv[2])
n = 50000
(gate / "data").mkdir(parents=True, exist_ok=True)
(gate / "emb").mkdir(exist_ok=True)
with (root / "data" / "docs_ordered.jsonl").open("rb") as f, (gate / "data" / "docs_ordered.jsonl").open("wb") as g:
    for _ in range(n):
        g.write(f.readline())
ids = json.loads((root / "data" / "doc_ids.json").read_text())[:n]
(gate / "data" / "doc_ids.json").write_text(json.dumps(ids))
(gate / "data" / "CONVERT.json").write_text(json.dumps(dict(N=n, gate=True)))
for name in ("query_ids.json", "query_texts.json", "qrels.json"):
    (gate / "data" / name).symlink_to(root / "data" / name)
for name in ("emb_000000.npy", "emb_000000.ok", "emb_000001.npy", "emb_000001.ok", "queries.npy"):
    (gate / "emb" / name).symlink_to(root / "emb" / name)
print("gate ready", n)
