"""Condensed nDCG@10 (Sakai 2007, nDCG'): drop the images NIST never judged from each ranked list, then nDCG@10 on what
is left. Same lists, CE cache and grades as score_atomic.py metrics. Every list is cut to its top 32 (the depth of the
exhaustive list and of the CE rerank), so each system condenses from the same depth.
usage: condensed.py [name=rankings.txt ...]  ->  results/CONDENSED.md"""
import math, sys
import numpy as np
from common import SEEDS, save
from score_atomic import CE_P, RES, cached, courier, mean, ranking_arms


def ndcg10(ranked, judged):
    positive = {doc: float(g) for doc, g in judged.items() if g > 0}
    gains = [positive.get(doc, 0.0) for doc in [x for x in ranked if x in judged][:10]]
    ideal = sorted(positive.values(), reverse=True)[:10]
    return sum(g / math.log2(i + 2) for i, g in enumerate(gains)) / sum(g / math.log2(i + 2) for i, g in enumerate(ideal))


def main(args):
    d = courier()
    arms = ranking_arms(args, d["qids"])
    scores = cached()
    qids, rels = d["scored_qids"], d["rels"]

    def rerank(q, lst):
        return sorted(lst[:32], key=lambda doc: (-scores[f"{q}|{doc}"], doc))

    def arm(lists):
        return dict(own=mean([dict(c=ndcg10(lists[q][:32], rels[q]), judged=sum(x in rels[q] for x in lists[q][:32])) for q in qids]),
                    ce=mean([dict(c=ndcg10(rerank(q, lists[q]), rels[q])) for q in qids]))
    groups = {"exhaustive": [arm(d["exact32"])]}
    for p in CE_P:
        groups[f"courier_saq2_p{p}"] = [arm(d["saq"][s][p]) for s in SEEDS]
        groups[f"ivf_fp32_p{p}"] = [arm(d["fp32"][s][p]) for s in SEEDS]
        if d["saq1"]:
            groups[f"courier_saq1_p{p}"] = [arm(d["saq1"][s][p]) for s in SEEDS]
    for name, lists in arms.items():
        groups.setdefault(name.rsplit("_s", 1)[0], []).append(arm(lists))
    summary = {g: {part: mean([r[part] for r in rs]) for part in ("own", "ce")} | dict(runs=len(rs)) for g, rs in groups.items()}
    save(RES / "CONDENSED.json", summary)
    lines = ["| system | runs | judged in top 32 | condensed nDCG@10 | + CE condensed nDCG@10 |", "|---|---|---|---|---|"]
    for g, s in summary.items():
        lines.append(f"| {g} | {s['runs']} | {s['own']['judged']:.1f} | {100 * s['own']['c']:.2f} | {100 * s['ce']['c']:.2f} |")
    (RES / "CONDENSED.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
