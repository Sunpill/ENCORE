#!/usr/bin/env python3
"""Corpus row -> image id for the rows that occur in the released AToMiC ranking files.

Written for the artifact release; it is not part of any measured pipeline.

The ranking files of the AToMiC run (experiments/atomic/results) hold corpus row numbers, and the row -> id list of
the run (corpus/doc_ids.json, 11,019,202 ids) is too large to release. This tool rebuilds the part that the
released files need. Corpus order is defined by the run's prepare_corpus.py: the 361 parquet shards of the image
collection in sorted file order, the rows of a shard in file order, first occurrence of each image id; the run
dropped no duplicate (results/corpus/prepared.done.json: duplicate_ids_dropped = 0), so corpus row r is the r-th image
of the concatenated shards.

usage:
  python tools/figures/atomic_row_ids.py IDS_DIR
      IDS_DIR holds one JSON list of image ids per shard, named ids_<worker>_<shard>.json, as embed_images.py of the
      run wrote them (the same lists are the image_id column of the parquet shards, in shard order).
  writes experiments/atomic/results/ROW_IMAGE_IDS.json: {"rows": {row: image id}, "shards": 361, "images": N, ...}

Needs Python 3.9+ and the standard library only.
"""
import csv
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "experiments" / "atomic" / "results"


def ranking_files():
    """Every released file that lists corpus rows: one line of rows per query, or a candidates table."""
    lines = sorted(list(RES.glob("tiptoe/s*/rankings.txt")) + list(RES.glob("pacmann/runs/*/rankings.txt"))
                   + list(RES.glob("pacmann_exact/s*/rankings.txt")) + list(RES.glob("pillar/rankings_*.txt")))
    tables = sorted(RES.glob("builds/s*/candidate_files_test/*.candidates.tsv"))
    return lines, tables


def rows_needed():
    need = set()
    lines, tables = ranking_files()
    for f in lines:
        for line in f.read_text().splitlines():
            need.update(int(x) for x in line.split())
    for f in tables:
        with f.open() as fh:
            for row in csv.DictReader(fh, delimiter="\t"):
                need.add(int(row["document_row"]))
    return need, [p.relative_to(ROOT).as_posix() for p in lines + tables]


def main():
    ids_dir = Path(sys.argv[1])
    shards = {}
    for f in ids_dir.glob("ids_*_*.json"):
        m = re.fullmatch(r"ids_(\d+)_(\d+)\.json", f.name)
        if m:
            shards[int(m.group(2))] = f
    assert sorted(shards) == list(range(len(shards))), "a shard list is missing"
    need, sources = rows_needed()
    out, start, digest = {}, 0, hashlib.sha256()
    for si in sorted(shards):
        ids = json.loads(shards[si].read_text())
        digest.update(("\n".join(ids) + "\n").encode())
        for r in range(start, start + len(ids)):
            if r in need:
                out[r] = ids[r - start]
        start += len(ids)
    expected = json.loads((RES / "corpus" / "prepared.done.json").read_text())
    assert start == expected["N"] and expected["duplicate_ids_dropped"] == 0, (start, expected)
    assert set(out) == need, (len(out), len(need))
    record = {
        "note": "Written for the artifact release by tools/figures/atomic_row_ids.py; derived from the per-shard image id lists "
                "of the run, not an output of the measured pipeline.",
        "corpus_order": "sorted parquet shards, rows in file order (prepare_corpus.py); no duplicate ids dropped",
        "shards": len(shards), "images": start, "id_list_sha256": digest.hexdigest(),
        "id_list_sha256_of": "the image ids of all shards in corpus order, one per line",
        "files_covered": sources, "rows": {str(r): out[r] for r in sorted(out)},
    }
    target = RES / "ROW_IMAGE_IDS.json"
    target.write_text(json.dumps(record, indent=0) + "\n", encoding="utf-8", newline="\n")
    print(target.relative_to(ROOT).as_posix(), len(out), "rows of", start, "images in", len(shards), "shards")


if __name__ == "__main__":
    main()
