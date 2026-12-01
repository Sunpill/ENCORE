"""Supplementary Table S1 (tab:supp_sweeps_all): FP32 first stage followed by the cross-encoder, for every tested p at R = 32.

Written for the artifact release; it is not part of any measured pipeline.

Each cell is MRR@10 / nDCG@10 / ANN Recall@10 on 400 queries, mean of the three builds. "ANN Recall@10" is the field
ann_top10_agreement of the scoring script: |first 10 candidates AND exhaustive FP32 top-10| / 10.

Source, per build (pub_s1, leg_s2, leg_s3): experiments/quality_three_seeds/results/cells/<corpus>/<corpus>__<tag>__extended.json.gz,
row (strict_cap1.5, exact_fp32, p, R = 32, ce17m); cell = mean over the three builds of 100 x the mean over the 400
queries. Each per-build value is asserted equal to the mean the run stored in results/TABLES_extended.json
(p_sweep["exact_fp32__p<p>__R32"][metric]["per_seed"], written by aggregate_extended.py). At the selected p the same
cell is also in the per-query files of the core scope, and the two are asserted equal here.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _quality_raw as raw  # noqa: E402

PAPER = "table_sweeps_all.tex"
METRICS = ("mrr_at10", "ndcg_at10", "ann_top10_agreement")


def cell(root, corpus, p):
    per_seed = [raw.sweep3(root, corpus, "exact_fp32", p, 32, m) for m in METRICS]
    if p == raw.selected_p(root, corpus):
        for m, values in zip(METRICS, per_seed):
            per_query = raw.core3(root, corpus, "exact_fp32", "ce17m", m)
            assert all(abs(a - b) < 1e-9 for a, b in zip(values, per_query)), (corpus, p, m)
    return [raw.mean(v) for v in per_seed]


def expected(root):
    return [(str(p), [cell(root, c, p) for c in raw.CORPORA]) for p in raw.GRID]
