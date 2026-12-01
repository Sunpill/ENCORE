"""Supplementary table tab:eval_warm_pir: warm InsPIRe measurements per representative NQ bucket.

Written for the artifact release; it is not part of any measured pipeline.

Series B (September, experiments/pir_buckets_nq), wall-clock timers inside the driver (see table_cost.py for their
definitions). Two separate runs with different cores and repetitions:
    first group   server cores 24-27, client 28-31, three targets once each after one warmup
                  (results/lowbudget_costs: clusters at p = 64 and p = 128, documents at R = 32; results/docround: K = 10)
    other groups  server cores 0-59, client 60-63, 30 targets x 3 after one warmup (results/client_cost_warm_v3)
Each row is a single run with one server preprocessing.

Two rows of the printed table are written with \\shortstack, which tools/_tex.py splits at the line break inside the
cell, so that the row arrives as one cell ("documents R=32 & 164995 & ..."). For those two rows this module formats
the expected cell text itself and passes it as the row label: the row is "found" only if every number agrees. If
tools/_tex.py is changed to read such rows, the ordinary comparison is used.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import _cost_raw as raw  # noqa: E402
import _tex  # noqa: E402

PAPER = "table_warm_pir.tex"


def cells(b):
    return [b["records"], b["width"], b["offline"], b["server"], b["wall"], [b["request"] / 1024, b["response"] / 1024]]


def expected(root):
    printed = [r[0] for r in _tex.rows(root / "paper" / "tables" / PAPER)]
    rows = [("Clusters p=64", cells(raw.four_core_bucket(root, "cluster_64"))),
            ("Clusters p=128", cells(raw.four_core_bucket(root, "cluster_128")))]
    for label, tail, name in (("Candidate documents R=32", "documents R=32", "text_32"), ("Final documents K=10", "documents K=10", "text_10")):
        b = raw.four_core_bucket(root, name)
        if label in printed:
            rows.append((label, cells(b)))
        else:       # the row is one cell: compare it as text, with the decimals the table prints
            rows.append((f"{tail} & {b['records']} & {b['width']} & {b['offline']:.2f} & {b['server']:.3f} & {b['wall']:.3f} & "
                         f"{b['request'] / 1024:.0f}/{b['response'] / 1024:.0f}", []))
    for label, case in (("Cluster", "saq_b1_p256_R256_cluster"), ("Text", "saq_b1_p256_R256_text"),          # SAQ1, p = R = 256
                        ("Cluster#2", "saq_b2_p256_R256_cluster"),                                           # SAQ2, p = R = 256
                        ("Cluster#3", "native_b1_p2_R8192_cluster"), ("Tokens", "native_b1_p2_R8192_document"),
                        ("Text#2", "native_b1_p2_R8192_text"),                                               # ColBERTv2 1-bit
                        ("Cluster#4", "native_b2_p2_R8192_cluster"), ("Tokens#2", "native_b2_p2_R8192_document")):  # ColBERTv2 2-bit
        rows.append((label, cells(raw.sixty_core_bucket(root, case))))
    return rows
