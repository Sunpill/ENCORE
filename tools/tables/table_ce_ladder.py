"""Supplementary Table S5 (tab:eval_ce_ladder): three sizes of the cross-encoder on the same SAQ2, R = 32 candidates.

Written for the artifact release; it is not part of any measured pipeline.

Each cell is nDCG@10 / CPU seconds / GPU milliseconds for one search (32 query-document pairs).
    nDCG@10   experiments/reranker_ladder/results/<corpus>/ladder.json, models[size].per_query: mean over 400 queries
    CPU s     same file, models[size].cpu_seconds_per_query_R32.values: mean of 5 queries after one warmup, four threads
    GPU ms    experiments/reranker_ladder/results/<corpus>/gpu_timing.json, models[size].values: mean of 5 queries
              after one warmup, one GPU, times 1000

One build only: the candidates are those of the first seed (the run of 2026-09-22), so the 17M column equals the
seed-1 SAQ2 value of the three-seed run, not the three-seed mean of Table 2. The times were measured once.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _quality_raw as raw  # noqa: E402

PAPER = "table_ce_ladder.tex"
SIZES = ("17m", "150m", "400m")


def cell(root, corpus, size):
    base = Path(root) / "experiments/reranker_ladder/results" / corpus
    model = raw.load(base / "ladder.json")["models"][size]
    gpu = raw.load(base / "gpu_timing.json")["models"][size]
    return [100 * raw.mean(q["ndcg_at10"] for q in model["per_query"]),
            raw.mean(model["cpu_seconds_per_query_R32"]["values"]),
            1000 * raw.mean(gpu["values"])]


def expected(root):
    rows = [("Corpus", ["17M", "150M", "400M"])]                              # header: the column order assumed below
    rows += [(raw.LABEL[c], [cell(root, c, s) for s in SIZES]) for c in raw.CORPORA]
    return rows
