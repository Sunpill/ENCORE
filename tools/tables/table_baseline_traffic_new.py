"""Supplementary table tab:supp_baseline_traffic: NQ communication per search split into online, per-search
precomputable (Pre.) and amortized epoch traffic, each system as designed (PACMANN on Piano).

Written for the artifact release; it is not part of any measured pipeline.

Series C (2026-11-03, experiments/communication_as_designed); the parts and their sources are described in
table_comm_all.py, whose NQ column is the Total column here. The Tiptoe rows are the adaptation (the released
encoder gives the same message sizes). The line under the table (SAQ2 minus baseline + CE nDCG) holds quality
differences and belongs to the baseline quality tables, not to this module.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import table_comm_all  # noqa: E402

PAPER = "table_baseline_traffic_new.tex"


def expected(root):
    nq = table_comm_all.rows_of(root, "nq")
    out = []
    for label, key in (("Tiptoe", "Tiptoe"), ("Tiptoe + CE", "Tiptoe + CE"), ("PACMANN PCA-192", "PACMANN PCA-192"),
                       ("PACMANN PCA-192 + CE", "PACMANN PCA-192 + CE"), ("PACMANN 768", "PACMANN 768"),
                       ("PACMANN 768 + CE", "PACMANN 768 + CE"), ("ENCORE SAQ1", "Ours SAQ1"), ("ENCORE SAQ2", "Ours SAQ2")):
        r = nq[key]
        epoch = None if key.startswith("Ours") else r["epoch"]        # printed as -- for ENCORE: it has no hint to stream
        out.append((label, [r["online"], r["pre"], epoch, r["total"]]))
    return out
