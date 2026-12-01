"""Plan for two more passes of every bucket shape behind the main cost table other than the PACMANN step shape (which has
its own three repeat passes): the PILLAR tree levels and embedding blocks, our clusters and the two document rounds, on
NQ, MS MARCO and MIRACL. Same shapes as SHAPES_PLAN.json under new names; pass 1 over the three corpora, then pass 2.
usage: python make_rep2_plan.py   -> SHAPES_PLAN_rep2.json"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
plan = {s["name"]: s for s in json.loads((HERE / "SHAPES_PLAN.json").read_text())}
SHAPES = ("pillar_c3_level0", "pillar_c3_level1", "pillar_c3_level2", "pillar_c3_level3", "pillar_c3_emb", "ours_cluster", "ours_text32", "text10")
rep = []
for p in (1, 2):
    for ds in ("nq", "msmarco", "miracl"):
        for x in SHAPES:
            rep.append(dict(plan[f"{ds}_{x}"], name=f"rep{p}_{ds}_{x}"))
(HERE / "SHAPES_PLAN_rep2.json").write_text(json.dumps(rep, indent=1) + "\n", newline="\n")
print(len(rep), "shapes")
