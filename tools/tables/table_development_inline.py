"""Supplementary Table S9 (tab:eval_development, inline in the supplement): the separate development/test selection study.

Written for the artifact release; it is not part of any measured pipeline.

For NQ, HotpotQA and Climate-FEVER, 400 further queries (disjoint from the 400 selection queries of the main
evaluation) were split into 200 development and 200 test queries. (p, R) and the bit budget b were chosen on the
development queries and frozen; the table reports the frozen configuration on the 200 test queries.

Source, per corpus, under experiments/dev_test_selection/results/<corpus>/:
    FROZEN_DECISION.json   p, R, bit (bit = 32 means the FP32 first stage was kept)
    TEST/results.json      per-query metrics of every scored configuration on the test queries
MRR, nDCG and Crecall@R are the means over the 200 test queries of mrr_at10, ndcg_at10 and qrels_candidate_recall
of the frozen configuration, times 100. One build (the published one), one run.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _quality_raw as raw  # noqa: E402

PAPER = "table_development_inline.tex"
BASE = "experiments/dev_test_selection/results"


def test_row(root, corpus, selector, p, R):
    """Result row of one configuration on the 200 test queries (every row of the file is in cross-encoder order)."""
    results = raw.load(Path(root) / BASE / corpus / "TEST/results.json")
    row, = [r for r in results["results"] if (r["selector"], r["p"], r["R"]) == (selector, p, R)]
    assert len(row["per_query"]) == 200
    return row


def frozen(root, corpus):
    d = raw.load(Path(root) / BASE / corpus / "FROZEN_DECISION.json")
    return d["p"], d["R"], d["bit"]


def selector_of(bit):
    return "exact_fp32" if bit == 32 else f"saq_b{bit}"


def expected(root):
    rows = []
    for corpus in ("nq", "hotpotqa", "climate-fever"):
        p, R, bit = frozen(root, corpus)
        row = test_row(root, corpus, selector_of(bit), p, R)
        rows.append((raw.LABEL[corpus], [p, R, bit] + [raw.query_mean(row, m) for m in ("mrr_at10", "ndcg_at10", "qrels_candidate_recall")]))
    return rows
