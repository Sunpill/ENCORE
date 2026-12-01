"""Supplementary table tab:supp_swap_more: InsPIRe per bucket query on every PIR database of HotpotQA, FEVER,
Climate-FEVER and DBpedia.

Written for the artifact release; it is not part of any measured pipeline.

Same measurement and same columns as table_swap_buckets.py (series A, 2026-11-19, experiments/pir_cost_same_backend):
Server and Client of the PACMANN graph-record rows are means of three runs, every other cell is a single run.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import table_swap_buckets as main_table  # noqa: E402

PAPER = "table_swap_buckets_more.tex"
CORPORA = (("HotpotQA", "hotpotqa"), ("FEVER", "fever"), ("Climate-FEVER", "climate-fever"), ("DBpedia", "dbpedia"))


def expected(root):
    return main_table.corpus_rows(root, CORPORA, 1)        # row 0 is the header
