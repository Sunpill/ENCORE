"""Readers for the raw result files of ENCORE's own quality experiments.

Written for the artifact release; it is not part of any measured pipeline.

Shared by the quality table modules (table_quality, table_sweeps_all, table_bits_full, table_r_full, table_r_budget,
table_mrr_ablation, table_precision_intervals, table_fullsplit), by tools/claims/quality.py and by
tools/figures/fig4_quality_tradeoffs.py. Only file reading and the two means (over the queries of one build, over the
three builds) live here; every difference and ratio is written out in the module that prints the number.

Three builds ("seeds") per corpus, experiments/quality_three_seeds/results/work/mappings/primary.json:
    seed 1 = pub_s1   the published centroids (k-means seed 1), assignment order seed 0, SAQ rotation seed 20260915
    seed 2 = leg_s2   k-means seed 2, assignment order seed 1, SAQ rotation seed 20260916
    seed 3 = leg_s3   k-means seed 3, assignment order seed 2, SAQ rotation seed 20260917
A number of the paper is  mean over the three builds of (mean over the queries of one build), times 100.

Raw files and what they hold:
    quality_three_seeds/results/cells/<corpus>/<corpus>__<tag>__core.json    per query, selected p, R = 32: FP32, SAQ1, SAQ2
        (capacity-constrained and unconstrained assignment), estimator-only order, exhaustive FP32 top-10
    quality_three_seeds/results/cells/<corpus>/<corpus>__<tag>__extended.json.gz   per query: the cells above, the p sweep
        (FP32, SAQ1, SAQ2 at R = 32) and the R sweep (R = 32 to 256)
    quality_three_seeds/results/TABLES_extended.json                         the run's per-build means of the extended
        cells (aggregate_extended.py); every per-build value read from the per-query files is checked against it
    bit_sweep_full_split/results/bits/<corpus>/<corpus>__<tag>__bits.json    per query: 0.5, 1.5, 3, 4 bits
    bit_sweep_full_split/results/work/full/<corpus>/<tag>/scores/results.json.gz   per query, full evaluation split
The .gz files are the as-run JSON with server paths replaced by /encore placeholders, then compressed.
"""
import functools
import gzip
import json
import math
from pathlib import Path

SEEDS3 = "experiments/quality_three_seeds/results"
BITS_FULL = "experiments/bit_sweep_full_split/results"
CORPORA = ("nq", "hotpotqa", "msmarco", "fever", "climate-fever", "dbpedia")
LABEL = {"nq": "NQ", "hotpotqa": "HotpotQA", "msmarco": "MS MARCO", "fever": "FEVER", "climate-fever": "Climate-FEVER",
         "dbpedia": "DBpedia"}
TAGS = ("pub_s1", "leg_s2", "leg_s3")                                        # seeds 1, 2, 3
GRID = (1, 4, 16, 32, 64, 100, 128, 256, 512)                                # tested numbers of clusters p
CAP = "strict_cap1.5"                                                        # capacity-constrained assignment, c = ceil(1.5 N / L)


def load(path):
    path = Path(path)
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as f:
            return json.load(f)
    return json.loads(path.read_text(encoding="utf-8"))


def mean(values):
    values = list(values)
    return math.fsum(values) / len(values)


def r2(x):
    """Round to the two decimals the paper prints; used where the paper prints a difference of two printed numbers."""
    return round(x, 2)


@functools.lru_cache(maxsize=None)
def _cells(path):
    obj = load(path)
    return obj, {(r["policy"], r["selector"], r["p"], r["R"], r["scorer"]): r for r in obj["results"]}


def core(root, corpus, seed):
    """(file header, {(policy, selector, p, R, scorer): result row}) of one build; seed is 1, 2 or 3."""
    return _cells(Path(root) / SEEDS3 / "cells" / corpus / f"{corpus}__{TAGS[seed - 1]}__core.json")


def bits(root, corpus, seed):
    return _cells(Path(root) / BITS_FULL / "bits" / corpus / f"{corpus}__{TAGS[seed - 1]}__bits.json")


def selected_p(root, corpus):
    return core(root, corpus, 1)[0]["selected_p"]


def query_mean(row, metric):
    """Mean of one per-query metric over the queries of one build, times 100."""
    return 100 * mean(v[metric] for v in row["per_query"].values())


def core3(root, corpus, selector, scorer, metric, policy=CAP):
    """Per-seed values of a cell at the selected p and R = 32, from the per-query files."""
    p = selected_p(root, corpus)
    key = ("none", "exhaustive", 0, 10, "bi_encoder") if selector == "exhaustive" else (policy, selector, p, 32, scorer)
    return [query_mean(core(root, corpus, s)[1][key], metric) for s in (1, 2, 3)]


def bits3(root, corpus, b, metric):
    """Per-seed values of SAQ at b bits (b in "0.5", "1.5", "3", "4"), selected p, R = 32, cross-encoder order."""
    key = (CAP, "saq_b" + b, selected_p(root, corpus), 32, "ce17m")
    return [query_mean(bits(root, corpus, s)[1][key], metric) for s in (1, 2, 3)]


@functools.lru_cache(maxsize=None)
def extended(root):
    return load(Path(root) / SEEDS3 / "TABLES_extended.json")["corpora"]


@functools.lru_cache(maxsize=None)
def _row_means(path):
    """{(policy, selector, p, R, scorer): {metric: 100 x mean over the queries}} of a cell file (the per-query records
    themselves are not kept)."""
    rows = load(path)["results"]
    return {(r["policy"], r["selector"], r["p"], r["R"], r["scorer"]):
            {k: 100 * mean(v[k] for v in r["per_query"].values()) for k in next(iter(r["per_query"].values()))}
            for r in rows}


def sweep3(root, corpus, selector, p, R, metric):
    """Per-seed values of an extended-scope cell (cross-encoder order), as 100 x the mean over the 400 queries of each
    build's per-query file; each is checked against the per-build mean that the run stored in TABLES_extended.json."""
    block = extended(root)[corpus]
    group = "p_sweep" if f"{selector}__p{p}__R{R}" in block["p_sweep"] else "r_sweep"
    stored = block[group][f"{selector}__p{p}__R{R}"][metric]["per_seed"]
    files = [Path(root) / SEEDS3 / "cells" / corpus / f"{corpus}__{tag}__extended.json.gz" for tag in TAGS]
    values = [_row_means(f)[(CAP, selector, p, R, "ce17m")][metric] for f in files]
    assert all(abs(a - b) < 1e-9 for a, b in zip(values, stored)), (corpus, selector, p, R, metric, values, stored)
    return values


# ------------------------------------------------------------------------------------------------ full evaluation split
FULL_ARMS = {"fp32": "exact_fp32", "saq2": "saq_b2", "estimator": "saq_b2_estimator_only", "exhaustive": "exhaustive"}
FULL_METRICS = ("ndcg_at10", "mrr_at10")


def full_path(root, corpus, seed):
    return Path(root) / BITS_FULL / "work" / "full" / corpus / TAGS[seed - 1] / "scores" / "results.json.gz"


@functools.lru_cache(maxsize=None)
def _full(path):
    obj = load(path)
    qids, arms = obj["qids"], {}
    for r in obj["results"]:
        pq = r["per_query"]
        arms[r["selector"]] = {q: {k: pq[q][k] for k in FULL_METRICS} for q in qids}
        for k in FULL_METRICS:                       # the run's own means over all queries agree with its per-query records
            assert abs(mean(pq[q][k] for q in qids) - r["means"][k]) < 1e-9, (path, r["selector"], k)
    return qids, arms


def full(root, corpus, seed):
    """(query ids, {selector: {query id: {ndcg_at10, mrr_at10}}}) of one build on the full split."""
    return _full(full_path(root, corpus, seed))


def selection_queries(root, corpus):
    """The 400 queries used for parameter selection (the queries of the 400-query runs)."""
    return core(root, corpus, 1)[0]["qids"]
