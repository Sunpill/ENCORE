"""Supplementary Table S3 (tab:supp_r_full): SAQ2 with the cross-encoder at p = 64 and 128 and R = 32, 64, 128, 256.

Written for the artifact release; it is not part of any measured pipeline.

Each cell is MRR@10 / nDCG@10 on 400 queries, mean of the three builds.
Source, per build: experiments/quality_three_seeds/results/cells/<corpus>/<corpus>__<tag>__extended.json.gz, row
(strict_cap1.5, saq_b2, p, R, ce17m), 100 x the mean over the 400 queries. Each per-build value is asserted equal to
the mean the run stored in results/TABLES_extended.json (r_sweep["saq_b2__p<p>__R<R>"][metric]["per_seed"]). At the
selected p and R = 32 the cell is also in the per-query files of the core scope, and the two are asserted equal here.

Rows are addressed by position: the table prints the corpus name only on its p = 64 row.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _quality_raw as raw  # noqa: E402

PAPER = "table_r_full.tex"
BUDGETS = (32, 64, 128, 256)


def cell(root, corpus, p, R):
    per_seed = [raw.sweep3(root, corpus, "saq_b2", p, R, m) for m in ("mrr_at10", "ndcg_at10")]
    if p == raw.selected_p(root, corpus) and R == 32:
        for m, values in zip(("mrr_at10", "ndcg_at10"), per_seed):
            assert all(abs(a - b) < 1e-9 for a, b in zip(values, raw.core3(root, corpus, "saq_b2", "ce17m", m))), (corpus, m)
    return [raw.mean(v) for v in per_seed]


def expected(root):
    rows = [(0, ["p", "R=32", "R=64", "R=128", "R=256"])]                    # header: the column order assumed below
    for i, corpus in enumerate(raw.CORPORA):
        for j, p in enumerate((64, 128)):
            rows.append((1 + 2 * i + j, [p] + [cell(root, corpus, p, R) for R in BUDGETS]))
    return rows
