"""Supplementary Table S8 (tab:eval_fullsplit): nDCG@10 on the full evaluation splits (26,438 queries), three builds.

Written for the artifact release; it is not part of any measured pipeline.

Columns: Queries, FP32 with CE, SAQ2 with CE, Delta_CE (SAQ2 with CE minus the same candidates in estimator order),
and SAQ2 with CE on the split without the 400 queries used for selection. Selected p, R = 32.

Five corpora with a split larger than 400 queries. Per build (pub_s1, leg_s2, leg_s3):
    experiments/bit_sweep_full_split/results/work/full/<corpus>/<tag>/prepared/prepared.done.json   NQ = number of queries
    experiments/bit_sweep_full_split/results/work/full/<corpus>/<tag>/scores/results.json.gz        per-query metrics
cell = mean over the three builds of (mean over the queries), times 100. The last column takes the mean over the
queries that are not among the 400 selection queries (data/queries/beir_<corpus>_selected400.json).

DBpedia: its evaluation split is the 400 selection queries, so its row repeats the 400-query three-build means of
experiments/quality_three_seeds and has no last column.

Convention of the Delta_CE column: the paper prints the difference of the two printed (two-decimal) means,
    Delta_CE = round(SAQ2 with CE, 2) - round(estimator order, 2).

The run also left two summaries written by a step whose script was not saved (results/SUMMARY_raw.json, per build,
rounded; results/MEANS3.json, three-build means, rounded). This module does not read them.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _quality_raw as raw  # noqa: E402

PAPER = "table_fullsplit.tex"
FULL = ("nq", "hotpotqa", "msmarco", "fever", "climate-fever")


def queries(root, corpus):
    counts = {raw.load(Path(root) / raw.BITS_FULL / "work/full" / corpus / tag / "prepared/prepared.done.json")["NQ"] for tag in raw.TAGS}
    n, = counts                                                              # the three builds score the same queries
    return n


def per_seed(root, corpus, arm, without_selection=False):
    """nDCG@10 x 100 of one arm per build, from the per-query files."""
    drop = set(raw.selection_queries(root, corpus)) if without_selection else set()
    out = []
    for seed in (1, 2, 3):
        qids, arms = raw.full(root, corpus, seed)
        assert len(qids) == queries(root, corpus) and set(raw.selection_queries(root, corpus)) <= set(qids)
        out.append(100 * raw.mean(arms[raw.FULL_ARMS[arm]][q]["ndcg_at10"] for q in qids if q not in drop))
    return out


def expected(root):
    rows = [("Corpus", ["Queries", "FP32 CE", "SAQ2 CE", "Delta_CE", "SAQ2 CE+"])]   # header: the column order assumed below
    for corpus in FULL:
        fp32, saq2, esti = (raw.mean(per_seed(root, corpus, arm)) for arm in ("fp32", "saq2", "estimator"))
        held_out = raw.mean(per_seed(root, corpus, "saq2", without_selection=True))
        rows.append((raw.LABEL[corpus], [queries(root, corpus), fp32, saq2, raw.r2(raw.r2(saq2) - raw.r2(esti)), held_out]))
    fp32, saq2, esti = (raw.mean(raw.core3(root, "dbpedia", selector, scorer, "ndcg_at10"))
                        for selector, scorer in (("exact_fp32", "ce17m"), ("saq_b2", "ce17m"), ("saq_b2", "estimator_only")))
    rows.append(("DBpedia", [len(raw.selection_queries(root, "dbpedia")), fp32, saq2, raw.r2(raw.r2(saq2) - raw.r2(esti)), None]))
    return rows
