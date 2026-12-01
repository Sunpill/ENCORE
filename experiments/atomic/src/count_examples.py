"""How many queries qualify as figure examples under each selection rule (top 1 after the m0 rerank of the top 32, or
each system's own top 1). usage: count_examples.py name=rankings.txt ..."""
import json, sys
from common import SEEDS
from score_atomic import cached, courier, ranking_arms

THEIRS = ["pillar_c3", "pacmann192", "tiptoe"]
d = courier()
arms = ranking_arms(sys.argv[1:], d["qids"])
scores, rels = cached(), d["rels"]
lists = {(f"courier{p}", s): d["saq"][s][p] for s in SEEDS for p in (64, 128)}
for name, l in arms.items():
    base, s = name.rsplit("_s", 1)
    lists[(base, int(s))] = l


def top1(q, k, ce):
    lst = lists[k][q]
    return sorted(lst[:32], key=lambda doc: (-scores[f"{q}|{doc}"], doc))[0] if ce else lst[0]


def rel(q, doc):
    return (rels[q].get(doc) or 0) > 0


out = {}
for ours in ("courier128", "courier64"):
    for ce in (True, False):
        for need in (3, 2, 1):
            hits = []
            for q in d["qids"]:
                h = {"ours": sum(rel(q, top1(q, (ours, s), ce)) for s in SEEDS)} | {b: sum(not rel(q, top1(q, (b, s), ce)) for s in SEEDS) for b in THEIRS}
                if min(h.values()) >= need:
                    hits.append(q)
            out[f"{ours} {'+CE' if ce else 'own'} >= {need}/3 runs"] = len(hits)
        out[f"{ours} {'+CE' if ce else 'own'}: ours top1 relevant in >= 2/3 builds"] = sum(
            sum(rel(q, top1(q, (ours, s), ce)) for s in SEEDS) >= 2 for q in d["qids"])
out["each baseline +CE top1 relevant in >= 2/3 seeds"] = {b: sum(sum(rel(q, top1(q, (b, s), True)) for s in SEEDS) >= 2 for q in d["qids"]) for b in THEIRS}
print(json.dumps(out, indent=1))
