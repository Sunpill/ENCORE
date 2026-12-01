#!/usr/bin/env python3
"""Full-split summary of the three builds: query counts, nDCG@10 and MRR@10 of every arm, with and without the 400
selection queries.

Written for the artifact release; it is not part of any measured pipeline.

The supplement (Section C.3) says that full-split query counts, MRR, exhaustive FP32 and estimator-only scores, and
results excluding the 400-query subsets used for selection are preserved in an accompanying summary. The run of
2026-10-29 left only rounded nDCG@10 summaries of three arms (results/SUMMARY_raw.json, results/MEANS3.json), so this
tool derives the summary from its per-query result files:

    experiments/bit_sweep_full_split/results/work/full/<corpus>/<tag>/scores/results.json.gz
        qids                 the queries of the split, in order
        results[].selector   exact_fp32             FP32 first stage + cross-encoder
                             saq_b2                 SAQ2 first stage + cross-encoder
                             saq_b2_estimator_only  the same SAQ2 candidates in first-stage (estimator) order
                             exhaustive             FP32 bi-encoder top-10 over the whole corpus
        results[].per_query  {query id: {ndcg_at10, mrr_at10, ...}}
        results[].means      the run's own means over all queries (checked against the per-query records)
    data/queries/beir_<corpus>_full.json            the query ids of the split (checked against qids)
    data/queries/beir_<corpus>_selected400.json     the 400 queries used for selection

<tag> = pub_s1, leg_s2, leg_s3 are seeds 1, 2, 3. Every number is 100 x the mean over the queries of one build; "mean"
is the mean of the three builds. DBpedia's evaluation split is the 400 selection queries themselves, so its block is
computed from the 400-query files of experiments/quality_three_seeds and has no "without selection" part.

Each results.json.gz is the as-run file with server paths replaced by /encore placeholders, then compressed, so its
bytes do not have the result_sha256 recorded in scores.done.json next to it; PROVENANCE.tsv gives the checksum of the
file as it ran.

Output: experiments/bit_sweep_full_split/derived/FULLSPLIT_SUMMARY.json and FULLSPLIT_SUMMARY.md.

usage: python tools/derive_fullsplit_summary.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools" / "tables"))
import _quality_raw as raw  # noqa: E402

OUT = ROOT / "experiments/bit_sweep_full_split/derived"
FULL = ("nq", "hotpotqa", "msmarco", "fever", "climate-fever")
ARMS = (("fp32_ce", "exact_fp32"), ("saq2_ce", "saq_b2"), ("estimator_only", "saq_b2_estimator_only"), ("exhaustive_fp32", "exhaustive"))
METRICS = (("ndcg10", "ndcg_at10"), ("mrr10", "mrr_at10"))


def spread(per_seed):
    return dict(per_seed=per_seed, mean=raw.mean(per_seed))


def full_block(corpus):
    split = raw.load(ROOT / "data/queries" / f"beir_{corpus}_full.json")
    selection = set(raw.load(ROOT / "data/queries" / f"beir_{corpus}_selected400.json"))
    builds = [raw.full(ROOT, corpus, s) for s in (1, 2, 3)]
    qids = builds[0][0]
    assert all(b[0] == split for b in builds) and selection <= set(qids) and len(selection) == 400
    rest = [q for q in qids if q not in selection]
    arms = {}
    for name, selector in ARMS:
        arms[name] = {}
        for short, metric in METRICS:
            arms[name][short] = spread([100 * raw.mean(b[1][selector][q][metric] for q in qids) for b in builds])
            arms[name][short + "_without_selection"] = spread([100 * raw.mean(b[1][selector][q][metric] for q in rest) for b in builds])
    return dict(p=raw.selected_p(ROOT, corpus), queries=len(qids), selection_queries=400, queries_without_selection=len(rest), arms=arms)


def dbpedia_block():
    assert raw.load(ROOT / "data/queries/beir_dbpedia_full.json") == raw.selection_queries(ROOT, "dbpedia")
    cells = (("fp32_ce", "exact_fp32", "ce17m"), ("saq2_ce", "saq_b2", "ce17m"), ("estimator_only", "saq_b2", "estimator_only"),
             ("exhaustive_fp32", "exhaustive", "bi_encoder"))
    arms = {name: {short: spread(raw.core3(ROOT, "dbpedia", selector, scorer, metric)) for short, metric in METRICS}
            for name, selector, scorer in cells}
    return dict(p=raw.selected_p(ROOT, "dbpedia"), queries=len(raw.selection_queries(ROOT, "dbpedia")), selection_queries=400,
                queries_without_selection=0, arms=arms,
                note="the evaluation split is the 400 selection queries; values are those of the 400-query runs")


def markdown(summary):
    lines = ["# Full evaluation splits, three builds", "",
             "Derived by `tools/derive_fullsplit_summary.py` from the per-query result files; not written by any measured pipeline.",
             "Values are 100 x mean over queries; s1, s2, s3 are the three builds, mean is their mean.", "",
             f"Queries over the six corpora: {summary['total_queries']}.", ""]
    for corpus, block in summary["corpora"].items():
        lines += [f"## {corpus}", "",
                  f"p = {block['p']}, R = 32. Queries: {block['queries']}; selection queries among them: {block['selection_queries']}; "
                  f"queries without selection: {block['queries_without_selection']}.", "",
                  "| arm | metric | s1 | s2 | s3 | mean |", "|---|---|---|---|---|---|"]
        for arm, metrics in block["arms"].items():
            for name, v in metrics.items():
                lines.append(f"| {arm} | {name} | " + " | ".join(f"{x:.2f}" for x in v["per_seed"]) + f" | {v['mean']:.2f} |")
        lines.append("")
    return "\n".join(lines) + "\n"


def main():
    corpora = {c: full_block(c) for c in FULL}
    corpora["dbpedia"] = dbpedia_block()
    summary = dict(derived_by="tools/derive_fullsplit_summary.py",
                   note="Derived for the artifact release from the per-query result files; not written by any measured pipeline.",
                   seeds={"1": "pub_s1", "2": "leg_s2", "3": "leg_s3"}, R=32,
                   total_queries=sum(b["queries"] for b in corpora.values()), corpora=corpora)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "FULLSPLIT_SUMMARY.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8", newline="\n")
    (OUT / "FULLSPLIT_SUMMARY.md").write_text(markdown(summary), encoding="utf-8", newline="\n")
    print("queries over the six corpora:", summary["total_queries"])
    print("wrote", OUT / "FULLSPLIT_SUMMARY.json", "and .md")


if __name__ == "__main__":
    main()
