#!/usr/bin/env python3
"""Redo the selection of the AToMiC example queries, and the counts stated with it, from the released ranking files.

Written for the artifact release; it is not part of any measured pipeline.

The examples of Fig. 1 and of the supplementary figure were picked by experiments/atomic/src/pick_examples.py on the
rankings of the main AToMiC run, in which PACMANN ran with its Piano client. The PACMANN rows of the paper were later
replaced by runs in which every requested record is delivered (experiments/atomic/results/pacmann_exact). This tool
applies the selection rule again, once with each set of PACMANN rankings, and compares the outcome with the selection
record figure/candidates.json; it also recomputes the counts that src/count_examples.py printed (its output was not
saved by the run).

Rule (pick_examples.py): top 1 after jina-reranker-m0 reranks each system's top 32, ENCORE with SAQ2 at p = 128.
A query qualifies when ENCORE's top image is judged relevant and the top image of PILLAR, PACMANN and Tiptoe is not,
in at least one run of every system; "consistency" counts the runs, out of 12, in which that holds; each system is
shown in its first run in which it holds.

usage:  python tools/figures/atomic_examples_check.py
writes: experiments/atomic/figure/RECHECK.json

Needs Python 3.9+ and the standard library only.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "tables"))
import _atomic_metrics as am  # noqa: E402

FIG = ROOT / "experiments" / "atomic" / "figure"
SEEDS = am.SEEDS
SYSTEMS = ["courier", "pillar_c3", "pacmann192", "tiptoe"]   # keys of the selection record


def select(d, pacmann_arm):
    arms = dict(courier="courier_saq2_p128", pillar_c3="pillar_c3", pacmann192=pacmann_arm, tiptoe="tiptoe")
    chosen = {}
    for q in d["qids"]:
        ok = {(b, s): am.relevant(d, q, am.top1(d, arms[b], s, q)) == (b == "courier") for b in SYSTEMS for s in SEEDS}
        hold = {b: sum(ok[(b, s)] for s in SEEDS) for b in SYSTEMS}
        if min(hold.values()) < 1:
            continue
        top = {}
        for b in SYSTEMS:
            run = next(s for s in SEEDS if ok[(b, s)])
            image = am.top1(d, arms[b], run, q)
            top[b] = dict(run=run, holds=hold[b], id=image, grade=d["rels"][q].get(image))
        chosen[q] = dict(top1=top, consistency=sum(hold.values()))
    return chosen


def compare(record, chosen):
    """Queries whose outcome differs from the selection record (empty when everything is the same)."""
    differ = {}
    for q in sorted(set(record) | set(chosen)):
        if q not in record or q not in chosen:
            differ[q] = "only in the record" if q in record else "only in the recomputation"
            continue
        a, b = record[q], chosen[q]
        fields = [s for s in SYSTEMS if any(a["top1"][s][k] != b["top1"][s][k] for k in ("run", "holds", "id", "grade"))]
        if fields or a["consistency"] != b["consistency"]:
            differ[q] = dict(systems=fields, consistency=[a["consistency"], b["consistency"]])
    return differ


def count_relevant_first(d, arm, need=2):
    """Queries on which the top image after reranking is judged relevant in at least `need` of the three runs."""
    return [q for q in d["qids"] if sum(am.relevant(d, q, am.top1(d, arm, s, q)) for s in SEEDS) >= need]


def main():
    d = am.load(ROOT)
    record = {c["qid"]: c for c in json.loads((FIG / "candidates.json").read_text(encoding="utf-8"))}
    displayed = json.loads((FIG / "DISPLAYED_IMAGES.json").read_text(encoding="utf-8"))["images"]
    out = dict(note="Written for the artifact release by tools/figures/atomic_examples_check.py from the released ranking files.",
               queries=len(d["qids"]), candidates_in_selection_record=len(record), selection={})
    for label, arm in (("pacmann_piano_client", "pacmann192"), ("pacmann_every_record_delivered", "exact")):
        chosen = select(d, arm)
        shown = []
        for i in displayed:
            key = next(k for k in SYSTEMS if i["manuscript_file"].endswith({"courier": "_encore.jpg", "pillar_c3": "_pillar.jpg",
                                                                              "pacmann192": "_pacmann.jpg", "tiptoe": "_tiptoe.jpg"}[k]))
            t = chosen.get(i["query_id"], {}).get("top1", {}).get(key)
            shown.append(bool(t) and (t["id"], t["grade"], t["run"]) == (i["image_id"], i["nist_grade"], i["run"]))
        out["selection"][label] = dict(
            qualifying_queries=len(chosen),
            differs_from_selection_record=compare(record, chosen),
            holds_in_all_12_runs=sorted(q for q, v in chosen.items() if v["consistency"] == 12),
            displayed_images_confirmed=sum(shown), displayed_images=len(shown),
            consistency={q: v["consistency"] for q, v in sorted(chosen.items())})
    ours, pillar = count_relevant_first(d, "courier_saq2_p128"), count_relevant_first(d, "pillar_c3")
    out["relevant_image_first_in_at_least_2_of_3_runs"] = {
        "ENCORE SAQ2 p=128": len(ours), "ENCORE SAQ2 p=64": len(count_relevant_first(d, "courier_saq2_p64")),
        "PILLAR": len(pillar), "PACMANN, every record delivered": len(count_relevant_first(d, "exact")),
        "PACMANN, Piano client": len(count_relevant_first(d, "pacmann192")), "Tiptoe": len(count_relevant_first(d, "tiptoe")),
        "both ENCORE p=128 and PILLAR": len(set(ours) & set(pillar))}
    target = FIG / "RECHECK.json"
    target.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(target.relative_to(ROOT).as_posix())
    for label, v in out["selection"].items():
        print(f"  {label}: {v['qualifying_queries']} qualifying queries, {len(v['differs_from_selection_record'])} differ from the record, "
              f"{v['displayed_images_confirmed']} of {v['displayed_images']} displayed images confirmed, "
              f"{len(v['holds_in_all_12_runs'])} hold in all 12 runs")
    print("  relevant image first in at least 2 of 3 runs:", out["relevant_image_first_in_at_least_2_of_3_runs"])


if __name__ == "__main__":
    main()
