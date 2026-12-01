"""Readers for the per-run metric files of the Wiki6M / InfoSeek workload (image queries over Wikipedia text).

Written for the artifact release; it is not part of any measured pipeline.

Shared by table_baselines_new_crossmodal.py, table_baselines_768_crossmodal.py and the claim module. All files are under
experiments/wiki6m_infoseek/results and hold, per run, the mean of a metric over the 400 test queries (as a fraction);
per-query values of this workload are not in the repository (see the README of the experiment). A number of the paper
is the mean over three runs, times 100.

  ENCORE SAQ2      imgquery/results/RESULTS.json          per_cell.test["s<s>_p<p>_saq2_ce"], builds s = 1, 2, 3;
                                                          p = summary.p_selected_on_dev (selected on the development images)
  ENCORE SAQ1      saq1/imgsaq1/RESULTS.json              per_seed["s<s>_saq1_ce"], at the same p
  Tiptoe           baselines_seeds/imgquery/quality/RESULTS.json   arms["tiptoe_s<s>"], k-means seeds 1234, 1235, 1236
  PACMANN 192      pacmann_exact/quality/RESULTS.json     arms["exact_s<s>"], walk seeds 1, 2, 3, every requested record delivered
  PACMANN 192/768  baselines_seeds/imgquery/quality/RESULTS.json   arms["pac192_s<s>"], arms["pac768_s<s>"], Piano client
Each arm holds "own" (the system's ranking) and "ce" (its top 32 reranked by jina-reranker-m0) with ndcg10, mrr10,
hit10 and crecall32.
"""
import json
from pathlib import Path

SEEDS = (1, 2, 3)


def _json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _res(root):
    return Path(root) / "experiments" / "wiki6m_infoseek" / "results"


def mean3(values):
    values = list(values)
    assert len(values) == 3
    return sum(values) / 3


def selected_p(root):
    return _json(_res(root) / "imgquery/results/RESULTS.json")["summary"]["p_selected_on_dev"]


def encore_saq2(root, metric, p=None):
    """Per-build values (x 100) of ENCORE SAQ2 + reranker on the test images."""
    d = _json(_res(root) / "imgquery/results/RESULTS.json")
    p = d["summary"]["p_selected_on_dev"] if p is None else p
    return [100 * d["per_cell"]["test"][f"s{s}_p{p}_saq2_ce"][metric] for s in SEEDS]


def encore_saq1(root, metric):
    d = _json(_res(root) / "saq1/imgsaq1/RESULTS.json")
    return [100 * d["per_seed"][f"s{s}_saq1_ce"][metric] for s in SEEDS]


def baseline(root, arm, part, metric):
    """arm: 'tiptoe', 'pac192', 'pac768' (Piano client) or 'exact' (PACMANN 192, every record delivered); part: 'own' or 'ce'."""
    name = "pacmann_exact/quality/RESULTS.json" if arm == "exact" else "baselines_seeds/imgquery/quality/RESULTS.json"
    arms = _json(_res(root) / name)["arms"]
    return [100 * arms[f"{arm}_s{s}"][part][metric] for s in SEEDS]


def corpus_size(root):
    return _json(_res(root) / "imgquery/corpus/prepared.done.json")["N"]
