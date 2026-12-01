"""table_atomic.tex (text-to-image retrieval on AToMiC): where the numbers come from.

Written for the artifact release; it is not part of any measured pipeline.

Every cell is recomputed from the ranking files of experiments/atomic/results (see _atomic_metrics.py for the list):
per query, per run, then the mean over the 74 queries and over the three runs (Exhaustive has one run), times 100.
  Exhaustive      builds/s1/prepared_test/exact_top10.json (own ranking), exact_top32.json (candidates, rerank)
  Tiptoe          tiptoe/s<s>/rankings.txt                    k-means seeds 1234, 1235, 1236
  PACMANN         pacmann_exact/s<s>/rankings.txt             walk seeds 1, 2, 3, every requested record delivered
  PILLAR          pillar/rankings_c3_qstar_s<s>.txt           Tree C3 on the cluster order of ENCORE builds 1, 2, 3
  ENCORE, p       builds/s<s>/candidate_files_test/strict_cap1.5__saq_b2__p<p>.candidates.tsv   builds 1, 2, 3
"+ CE" reranks a list's top 32 with the stored jina-reranker-m0 scores (ce/ce_0*.json).

The module also checks that these recomputed values equal, to 1e-9, the metric files that the run itself wrote:
RESULTS.json (per_run) and CONDENSED.json of the main run, and pacmann_exact/quality/{RESULTS,CONDENSED}.json for PACMANN.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _atomic_metrics as am  # noqa: E402

PAPER = "table_atomic.tex"
ROWS = [("Exhaustive", "exhaustive"), ("Tiptoe", "tiptoe"), ("PACMANN", "exact"), ("PILLAR", "pillar_c3"),
        ("ENCORE, p=64", "courier_saq2_p64"), ("ENCORE, p=128", "courier_saq2_p128")]
COLUMNS = ["own_ndcg10", "ce_ndcg10", "own_condensed", "ce_condensed", "own_judged10", "ce_judged10", "crecall32"]


def _stored(root, arm):
    """(per-run metric dicts, condensed means) as the run's own scorers saved them."""
    res = Path(root) / "experiments" / "atomic" / "results"
    sub = res / "pacmann_exact" / "quality" if arm == "exact" else res
    per_run = json.loads((sub / "RESULTS.json").read_text())["per_run"]
    runs = [per_run["exhaustive"]] if arm == "exhaustive" else [per_run[f"{arm}_s{s}"] for s in am.SEEDS]
    return runs, json.loads((sub / "CONDENSED.json").read_text())[arm]


def _check_against_run_files(root, arm, means, runs):
    stored_runs, stored_condensed = _stored(root, arm)
    for mine, theirs in zip(runs, stored_runs):
        pairs = [(mine["own_ndcg10"], theirs["own"]["ndcg10"]), (mine["ce_ndcg10"], theirs["ce"]["ndcg10"]),
                 (mine["own_judged10"], theirs["own"]["judged10"]), (mine["ce_judged10"], theirs["ce"]["judged10"]),
                 (mine["crecall32"], theirs["own"]["crecall32"])]
        assert all(abs(a - b) < 1e-9 for a, b in pairs), (arm, pairs)
    assert abs(means["own_condensed"] - stored_condensed["own"]["c"]) < 1e-9, arm
    assert abs(means["ce_condensed"] - stored_condensed["ce"]["c"]) < 1e-9, arm


def expected(root):
    d = am.load(root)
    # the two header rows (selected by position): column titles that contain digits, no results
    out = [(0, ["nDCG@10", None, "nDCG'@10", None, "Judged@10", None, None]), (1, [None] * 6 + ["Crec.@32"])]
    for label, arm in ROWS:
        means, runs = am.system_means(d, arm)        # mean over the runs of the query means
        _check_against_run_files(root, arm, means, runs)
        out.append((label, [100 * means[c] for c in COLUMNS]))
    return out
