"""Table 2 (tab:eval_quality): nDCG@10 of ENCORE on seven text corpora at the selected p and R = 32.

Written for the artifact release; it is not part of any measured pipeline.

Columns: N, p, Exhaustive (FP32 bi-encoder top-10 over the whole corpus, no cross-encoder), Estimator (the SAQ2
first-stage order, no cross-encoder), and FP32 / SAQ1 / SAQ2 first stage followed by the cross-encoder.

Six BEIR rows: per-query nDCG@10 of the three builds in
    experiments/quality_three_seeds/results/cells/<corpus>/<corpus>__{pub_s1,leg_s2,leg_s3}__core.json
cell = mean over the three builds of (mean over the 400 queries), times 100. N is the corpus size recorded with the
assignment. Exhaustive does not depend on the build (the three per-build values are equal).

MIRACL row: experiments/miracl/results/L16384.json, per_seed.dev (799 development queries, three builds):
    Exhaustive = exhaustive_fp32 (one run, key "0"), own_ndcg10;  Estimator = saq_b2_p128, own_ndcg10;
    FP32 / SAQ1 / SAQ2 = exact_fp32_p128 / saq_b1_p128 / saq_b2_p128, ce_ndcg10.
    N = assignment.N of experiments/miracl/results/builds/L16384/s{1,2,3}/BUILD.json (equal in the three builds).
The MIRACL folder belongs to another experiment of this repository; this module only reads it.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _quality_raw as raw  # noqa: E402

PAPER = "table_quality.tex"

ARMS = (("exhaustive", "bi_encoder"), ("saq_b2", "estimator_only"), ("exact_fp32", "ce17m"), ("saq_b1", "ce17m"), ("saq_b2", "ce17m"))


def beir_row(root, corpus):
    n = raw.core(root, corpus, 1)[0]["assignment"][raw.CAP]["N"]
    cells = [raw.mean(raw.core3(root, corpus, selector, scorer, "ndcg_at10")) for selector, scorer in ARMS]
    return [f"{n / 1e6:.2f}M", raw.selected_p(root, corpus)] + cells


def miracl_row(root):
    m = raw.load(Path(root) / "experiments/miracl/results/L16384.json")
    dev, p = m["per_seed"]["dev"], m["selected_p"]

    def mean3(arm, field):
        return 100 * raw.mean(dev[arm][s][field] for s in ("1", "2", "3"))

    n, = {raw.load(Path(root) / f"experiments/miracl/results/builds/L{m['L']}/s{s}/BUILD.json")["assignment"]["N"] for s in m["seeds"]}
    return [f"{n / 1e6:.2f}M", p, 100 * dev["exhaustive_fp32"]["0"]["own_ndcg10"], mean3(f"saq_b2_p{p}", "own_ndcg10"),
            mean3(f"exact_fp32_p{p}", "ce_ndcg10"), mean3(f"saq_b1_p{p}", "ce_ndcg10"), mean3(f"saq_b2_p{p}", "ce_ndcg10")]


def expected(root):
    rows = [("Corpus", ["N", "p", "Exhaustive", "Estimator", "FP32", "SAQ1", "SAQ2"])]   # the column order assumed below
    rows += [(raw.LABEL[c], beir_row(root, c)) for c in raw.CORPORA]
    rows.append(("MIRACL", miracl_row(root)))
    return rows
