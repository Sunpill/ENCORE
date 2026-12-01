"""Supplementary Table S4 (tab:eval_followup_quality): SAQ2 nDCG@10 at p = 128 with R = 256 and R = 32, and their difference.

Written for the artifact release; it is not part of any measured pipeline.

Source, per build: experiments/quality_three_seeds/results/cells/<corpus>/<corpus>__<tag>__extended.json.gz, row
(strict_cap1.5, saq_b2, p = 128, R, ce17m), 100 x the mean over the 400 queries, each asserted equal to the per-build
mean in results/TABLES_extended.json (r_sweep["saq_b2__p128__R<R>"]["ndcg_at10"]["per_seed"]); cell = mean of the
three builds. p = 128 is not the selected p on MS MARCO and Climate-FEVER, so their R = 32 cells differ from Table 2
(which is at p = 64 there).

Convention of the Delta column: the paper prints the difference of the two printed (two-decimal) cells,
    Delta = round(nDCG at R = 32, 2) - round(nDCG at R = 256, 2).
The unrounded difference of the three-build means, unrounded_delta() (the run stored it in TABLES_extended.json under
contrasts["saq_b2__p128__R32_minus_R256__ndcg_at10"]["delta_pp"]), rounds to a different second decimal on NQ
(+0.64 against the printed +0.65) and on DBpedia (+1.49 against +1.48).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _quality_raw as raw  # noqa: E402

PAPER = "table_r_budget.tex"


def ndcg(root, corpus, R):
    return raw.mean(raw.sweep3(root, corpus, "saq_b2", 128, R, "ndcg_at10"))


def unrounded_delta(root, corpus):
    return ndcg(root, corpus, 32) - ndcg(root, corpus, 256)


def expected(root):
    rows = [("Corpus", ["R=256", "R=32", "Delta"])]                           # header: the column order assumed below
    for corpus in raw.CORPORA:
        r256, r32 = ndcg(root, corpus, 256), ndcg(root, corpus, 32)
        rows.append((raw.LABEL[corpus], [r256, r32, raw.r2(raw.r2(r32) - raw.r2(r256))]))
    return rows
