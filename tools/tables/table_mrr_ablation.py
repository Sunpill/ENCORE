"""Supplementary Table S6 (tab:supp_mrr_ablation): MRR@10 with FP32, SAQ1 and SAQ2 first stages, and what the cross-encoder adds.

Written for the artifact release; it is not part of any measured pipeline.

Selected p, R = 32, 400 queries, mean of the three builds, from the per-query files
experiments/quality_three_seeds/results/cells/<corpus>/<corpus>__<tag>__core.json.

Columns FP32 / SAQ1 / SAQ2: MRR@10 after the cross-encoder.
Column Delta_CE: nDCG@10 of SAQ2 after the cross-encoder minus nDCG@10 of the same 32 candidates in the first-stage
(estimator) order. Convention: the paper prints the difference of the two printed (two-decimal) cells of Table 2,
    Delta_CE = round(SAQ2 with CE, 2) - round(Estimator, 2).
The unrounded difference of the three-build means rounds to a different second decimal on FEVER only (+1.79 against
the printed +1.78). unrounded_delta() returns it.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _quality_raw as raw  # noqa: E402

PAPER = "table_mrr_ablation.tex"


def ndcg(root, corpus, scorer):
    return raw.mean(raw.core3(root, corpus, "saq_b2", scorer, "ndcg_at10"))


def unrounded_delta(root, corpus):
    return ndcg(root, corpus, "ce17m") - ndcg(root, corpus, "estimator_only")


def expected(root):
    rows = [("Corpus", ["FP32", "SAQ1", "SAQ2", "Delta_CE"])]                 # header: the column order assumed below
    for corpus in raw.CORPORA:
        mrr = [raw.mean(raw.core3(root, corpus, s, "ce17m", "mrr_at10")) for s in ("exact_fp32", "saq_b1", "saq_b2")]
        delta = raw.r2(raw.r2(ndcg(root, corpus, "ce17m")) - raw.r2(ndcg(root, corpus, "estimator_only")))
        rows.append((raw.LABEL[corpus], mrr + [delta]))
    return rows
