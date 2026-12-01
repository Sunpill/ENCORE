"""Supplementary table tab:supp_swap: InsPIRe per bucket query on every PIR database of NQ, MS MARCO and MIRACL,
and two scaled-down buckets of PILLAR Bin.

Written for the artifact release; it is not part of any measured pipeline.

Series A (2026-11-19, experiments/pir_cost_same_backend). One bucket per PIR database, ten queries on ten targets
after one warmup, one server preprocessing. Columns:
    Queries          bucket queries per search (plan, src/SHAPES_PLAN.json)
    Records x bytes  the measured bucket (server command line)
    Server, Client   mean over the ten queries of the on-CPU seconds of the server / client process (schedstat)
    Setup            on-CPU seconds of the server process from launch until it reports ready
    Memory           peak resident set (VmHWM) of the server when it is ready, in GiB = kB / 2^20
    Up, Down         request and response bytes / 1024; the request includes the 96 KiB key
Repeats: Server and Client of the PACMANN graph-record rows are means of three runs, Setup and Memory of those rows
come from the first run; every other row is a single run.
The two PILLAR Bin rows are buckets of 2,048 and 4,096 rows of 193,000 B (t = 250 embeddings of 192 dimensions per
row); a bucket of the full database would hold 600,000 such rows and was not run.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _cost_raw as raw  # noqa: E402

PAPER = "table_swap_buckets.tex"
CORPORA = (("NQ", "nq"), ("MS MARCO", "msmarco"), ("MIRACL", "miracl"))
ROWS = (("pacmann192_step", "PACMANN graph records"), ("pillar_c3_level0", "PILLAR tree level 0"),
        ("pillar_c3_level1", "PILLAR tree level 1"), ("pillar_c3_level2", "PILLAR tree level 2"),
        ("pillar_c3_level3", "PILLAR tree leaves"), ("pillar_c3_emb", "PILLAR embedding blocks"),
        ("ours_cluster", "ENCORE clusters"), ("ours_text32", "Documents, R=32"), ("text10", "Documents, K=10"))


def cells(shape, queries):
    return [queries, f"{shape['records']} x {shape['width']}", shape["server"], shape["client"], shape["setup"],
            shape["rss_kb"] / 2 ** 20, shape["request"] / 1024, shape["response"] / 1024]


def corpus_rows(root, corpora, first_row):
    """Rows are addressed by position: the corpus name is printed only in the first row of its group."""
    out, i = [], first_row
    for _, ds in corpora:
        shapes = raw.swap_shapes(root, ds)
        for short, label in ROWS:
            out.append((i, [label] + cells(shapes[short], shapes[short]["queries"])))
            i += 1
    return out


def expected(root):
    rows = corpus_rows(root, CORPORA, 1)        # row 0 is the header
    for i, n in ((28, 2048), (29, 4096)):
        shape = raw.swap_shape(root, f"bin192_t250_rows{n}")
        assert shape["records"] == n and shape["width"] == 250 * (4 + 4 * 192)
        rows.append((i, [f"PILLAR Bin, {n} of 600000 rows"] + cells(shape, None)))    # Queries is printed as --
    return rows
