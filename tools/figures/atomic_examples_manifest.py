#!/usr/bin/env python3
"""Manifest of the twenty AToMiC images displayed in Fig. 1 and in the supplementary example figure.

Written for the artifact release; it is not part of any measured pipeline.

The image files themselves are not in this repository. This tool lists them from the selection record of the run,
experiments/atomic/figure/candidates.json (written by experiments/atomic/src/pick_examples.py): for each displayed
query and each of the four systems, the run whose top image is shown, the image id, its NIST grade and the source
URL that the AToMiC collection records for it.

usage:  python tools/figures/atomic_examples_manifest.py
writes: experiments/atomic/figure/DISPLAYED_IMAGES.json

Needs Python 3.9+ and the standard library only.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FIG = ROOT / "experiments" / "atomic" / "figure"

# The rows of the two figures, in order (fig_atomic_examples.tex and fig_atomic_examples_supp.tex of the manuscript
# name these query ids), with the file stem of the images in the manuscript (photos/atomic/<stem>_<system>.jpg).
DISPLAYED = [("Fig. 1", "projected-20903754-001", "robotics"),
             ("Fig. 1", "projected-00012448-002", "ganges"),
             ("supplementary figure", "projected-00011185-022", "feminism"),
             ("supplementary figure", "projected-19653842-002", "organism"),
             ("supplementary figure", "projected-00028151-002", "state")]
SYSTEMS = [("courier", "ENCORE", "encore"), ("pillar_c3", "PILLAR", "pillar"),
           ("pacmann192", "PACMANN", "pacmann"), ("tiptoe", "Tiptoe", "tiptoe")]   # key in the record, name, file suffix
JUDGMENT = {2: "relevant, grade 2", 1: "relevant, grade 1", 0: "not relevant", None: "not judged"}


def main():
    record = {c["qid"]: c for c in json.loads((FIG / "candidates.json").read_text(encoding="utf-8"))}
    images = []
    for figure, qid, stem in DISPLAYED:
        c = record[qid]
        for key, name, suffix in SYSTEMS:
            t = c["top1"][key]
            path = t["url"].split("/", 3)[3]          # after https://<host>/
            images.append(dict(
                figure=figure, query_id=qid, page_title=c["page_title"], section_title=c["section_title"],
                system=name, run=t["run"], holds_in_runs_of_3=t["holds"], image_id=t["id"],
                nist_grade=t["grade"], judgment=JUDGMENT[t["grade"]], reranker_score=t["ce"],
                source_url=t["url"], wikimedia_commons_file=path.startswith("wikipedia/commons/"),
                manuscript_file=f"photos/atomic/{stem}_{suffix}.jpg"))
    not_commons = [f"{i['manuscript_file']} ({i['image_id']}): {i['source_url']}" for i in images if not i["wikimedia_commons_file"]]
    out = dict(
        note="Written for the artifact release by tools/figures/atomic_examples_manifest.py from figure/candidates.json. "
             "run = the first run of that system in which the outcome of the selection rule holds (pick_examples.py). "
             "The licenses of these images have not been checked.",
        selection_rule="top 1 after jina-reranker-m0 reranks each system's top 32; ENCORE SAQ2 at p = 128; ENCORE's top image "
                       "judged relevant and the top image of PILLAR, PACMANN and Tiptoe not, in at least one run of every system",
        consistency_of_12_runs={qid: record[qid]["consistency"] for _, qid, _ in DISPLAYED},
        images=images, images_not_hosted_on_wikimedia_commons=not_commons)
    target = FIG / "DISPLAYED_IMAGES.json"
    target.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(target.relative_to(ROOT).as_posix(), len(images), "images;", len(not_commons), "not Wikimedia Commons files")
    for line in not_commons:
        print("  ", line)


if __name__ == "__main__":
    main()
