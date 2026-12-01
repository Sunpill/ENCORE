"""Supplementary Table S7 (tab:supp_precision_intervals): nDCG@10 differences between first-stage precisions.

Written for the artifact release; it is not part of any measured pipeline.

Selected p, R = 32, with the cross-encoder, 400 queries, mean of the three builds, from the per-query files:
    FP32, SAQ1, SAQ2   experiments/quality_three_seeds/results/cells/<corpus>/<corpus>__<tag>__core.json
    SAQ4 (4 bits)      experiments/bit_sweep_full_split/results/bits/<corpus>/<corpus>__<tag>__bits.json

Convention: every cell is the difference of two printed (two-decimal) three-build means,
    SAQ1-FP32 = round(SAQ1, 2) - round(FP32, 2),   SAQ2-SAQ1 = round(SAQ2, 2) - round(SAQ1, 2),
    SAQ4-SAQ1 = round(SAQ4, 2) - round(SAQ1, 2).
The unrounded differences round to a different second decimal in three cells (printed / unrounded):
    FEVER SAQ2-SAQ1  0.00 / +0.01;   Climate-FEVER SAQ2-SAQ1  -0.06 / -0.07;   DBpedia SAQ4-SAQ1  -0.03 / -0.04.
unrounded() returns the three unrounded differences of a corpus. The file name is historical: the table prints no
intervals.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _quality_raw as raw  # noqa: E402

PAPER = "table_precision_intervals.tex"


def means(root, corpus):
    m = {name: raw.mean(raw.core3(root, corpus, selector, "ce17m", "ndcg_at10"))
         for name, selector in (("fp32", "exact_fp32"), ("saq1", "saq_b1"), ("saq2", "saq_b2"))}
    m["saq4"] = raw.mean(raw.bits3(root, corpus, "4", "ndcg_at10"))
    return m


def unrounded(root, corpus):
    m = means(root, corpus)
    return [m["saq1"] - m["fp32"], m["saq2"] - m["saq1"], m["saq4"] - m["saq1"]]


def expected(root):
    rows = [("Corpus", ["SAQ1-FP32", "SAQ2-SAQ1", "SAQ4-SAQ1"])]              # header: the column order assumed below
    for corpus in raw.CORPORA:
        m = {k: raw.r2(v) for k, v in means(root, corpus).items()}
        rows.append((raw.LABEL[corpus], [raw.r2(m["saq1"] - m["fp32"]), raw.r2(m["saq2"] - m["saq1"]), raw.r2(m["saq4"] - m["saq1"])]))
    return rows
