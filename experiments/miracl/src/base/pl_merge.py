"""PREFIX_<tag>.json for each clustered order -> PREFIX.json, the Tree candidates pl_score.py reads (5 configurations x
2 query modes x 3 orders), as run_split_tree.sh merged them. usage: pl_merge.py PREFIX TAG..."""
import json, sys

prefix, tags = sys.argv[1], sys.argv[2:]
parts = [json.load(open(f"{prefix}_{t}.json")) for t in tags]
merged = dict(parts[0], variants={k: v for p in parts for k, v in p["variants"].items()})
assert len(merged["variants"]) == 30, len(merged["variants"])
json.dump(merged, open(f"{prefix}.json", "w"))
print("merged", len(merged["variants"]), "variants")
