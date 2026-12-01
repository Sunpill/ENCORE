"""Supplementary Table S2 (tab:supp_bits_full): SAQ at 0.5 to 4 bits per dimension, selected p, R = 32, with the cross-encoder.

Written for the artifact release; it is not part of any measured pipeline.

Each cell is MRR@10 / nDCG@10 / ANN Recall@10 on 400 queries, mean of the three builds, computed here from the
per-query files of each build:
    1 and 2 bits          experiments/quality_three_seeds/results/cells/<corpus>/<corpus>__<tag>__core.json
                          (selectors saq_b1, saq_b2, scorer ce17m)
    0.5, 1.5, 3, 4 bits   experiments/bit_sweep_full_split/results/bits/<corpus>/<corpus>__<tag>__bits.json
"ANN Recall@10" (the paper writes it in lower case) is the field ann_top10_agreement: |first 10 candidates AND exhaustive FP32 top-10| / 10.

The run of 2026-10-29 left its own three-build means in experiments/bit_sweep_full_split/results/MEANS3.json; the
script that wrote that file was not saved, and this module does not read it.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _quality_raw as raw  # noqa: E402

PAPER = "table_bits_full.tex"
METRICS = ("mrr_at10", "ndcg_at10", "ann_top10_agreement")
BITS = ("0.5", "1", "1.5", "2", "3", "4")


def per_seed(root, corpus, b, metric):
    if b in ("1", "2"):
        return raw.core3(root, corpus, "saq_b" + b, "ce17m", metric)
    return raw.bits3(root, corpus, b, metric)


def expected(root):
    return [(b, [[raw.mean(per_seed(root, c, b, m)) for m in METRICS] for c in raw.CORPORA]) for b in BITS]
