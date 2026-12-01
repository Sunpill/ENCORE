"""Plan for repeat passes of the PACMANN step shape of every text corpus (run-to-run variation of the server time):
three passes, each over the seven corpora, same shapes as SHAPES_PLAN.json under new names.
usage: python make_rep_plan.py   -> SHAPES_PLAN_rep.json"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
plan = {s["name"]: s for s in json.loads((HERE / "SHAPES_PLAN.json").read_text())}
rep = []
for p in (1, 2, 3):
    for ds in ("nq", "msmarco", "miracl", "dbpedia", "hotpotqa", "fever", "climate-fever"):
        rep.append(dict(plan[f"{ds}_pacmann192_step"], name=f"rep{p}_{ds}_pacmann192_step"))
(HERE / "SHAPES_PLAN_rep.json").write_text(json.dumps(rep, indent=1) + "\n", newline="\n")
print(len(rep), "shapes")
