"""Tiptoe's decrypted per-query ranking (queries.jsonl, rows in score order) -> one line of row indices per query,
the ranking-file format score_x3.py reads. usage: tiptoe_rankings.py ROOT  (ROOT/tiptoe_results -> ROOT/rankings.txt)"""
import json, sys
from pathlib import Path

root = Path(sys.argv[1])
items = [json.loads(l) for l in (root / "tiptoe_results/queries.jsonl").read_text().splitlines()]
assert [v["query_index"] for v in items] == list(range(400))
(root / "rankings.txt").write_text("".join(" ".join(str(s["Row"]) for s in v["scores"][:100]) + "\n" for v in items))
