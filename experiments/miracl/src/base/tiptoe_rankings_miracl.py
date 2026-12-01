"""Tiptoe's decrypted per-query ranking (ROOT/tiptoe_results/queries.jsonl) -> ROOT/rankings.txt, one line of row indices per
query, after checking it against the preparation's plaintext oracle (the decrypted integer scores must reproduce it).
usage: tiptoe_rankings_miracl.py ROOT ORACLE_JSON"""
import json, sys
from pathlib import Path

root, oracle = Path(sys.argv[1]), Path(sys.argv[2])
items = [json.loads(l) for l in (root / "tiptoe_results/queries.jsonl").read_text().splitlines()]
assert [v["query_index"] for v in items] == list(range(799))
ranks = [[s["Row"] for s in v["scores"][:100]] for v in items]
assert ranks == json.loads(oracle.read_text()), "decrypted ranks differ from the oracle"
(root / "rankings.txt").write_text("".join(" ".join(map(str, r)) + "\n" for r in ranks))
print("rankings", len(ranks), "queries, equal to the oracle")
