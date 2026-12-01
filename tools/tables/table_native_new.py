"""table_native_new.tex (pipeline nDCG@10: ColBERTv2 as published, our private instantiation, ENCORE): where the numbers come from.

Written for the artifact release; it is not part of any measured pipeline.

Columns:
  Reported   CITED from the ColBERTv2 paper, not measured by us: experiments/colbertv2_private/cited/colbertv2_published_beir.json
  CB1, CB2 at R = 8,192 and at R = 256
             experiments/colbertv2_private/results/x3/per_query/<corpus>__colbert_b<bits>_p2_r<R>__run<r>.json
             per-query nDCG@10 of one index build (codebook seeds 20260915, 20260916, 20260917 = runs 1, 2, 3), 400 queries,
             two cluster probes per query token; cell = mean over the three builds of (mean over the queries), times 100
  ENCORE     experiments/quality_three_seeds/results/per_query/<corpus>__saq2ce__seed<s>.json
             per-query nDCG@10 of ENCORE with SAQ2 and the cross-encoder at the selected p, R = 32, for its three builds;
             cell = mean over the three builds of (mean over the queries), times 100
"""
import json
from pathlib import Path

PAPER = "table_native_new.tex"
CORPORA = [("NQ", "nq"), ("HotpotQA", "hotpotqa"), ("MS MARCO", "msmarco"), ("FEVER", "fever"),
           ("Climate-FEVER", "climate-fever"), ("DBpedia", "dbpedia")]
CONFIGS = ["b1_p2_r8192", "b2_p2_r8192", "b1_p2_r256", "b2_p2_r256"]      # CB1, CB2 released budget; CB1, CB2 at 256
SEEDS = {1: 20260915, 2: 20260916, 3: 20260917}


def _json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _mean(values):
    values = list(values)
    return sum(values) / len(values)


def colbert_runs(root, corpus, config):
    """nDCG@10 x 100 of the three builds (mean over the 400 queries of each)."""
    out = []
    for run, seed in SEEDS.items():
        d = _json(Path(root) / "experiments/colbertv2_private/results/x3/per_query" / f"{corpus}__colbert_{config}__run{run}.json")
        assert d["seed"] == seed and d["config"] == config and len(d["ndcg10"]) == 400
        out.append(100 * _mean(d["ndcg10"]))
    return out


def encore_runs(root, corpus):
    out = []
    for s in (1, 2, 3):
        d = _json(Path(root) / "experiments/quality_three_seeds/results/per_query" / f"{corpus}__saq2ce__seed{s}.json")
        assert len(d["ndcg10"]) == 400
        out.append(100 * _mean(d["ndcg10"]))
    return out


def reported(root):
    return _json(Path(root) / "experiments/colbertv2_private/cited/colbertv2_published_beir.json")["values"]


def expected(root):
    cited = reported(root)
    rows = [(1, [None, "R=8192", None, "R=256", None, None]),          # header row with the two candidate budgets
            ("Corpus", ["Reported", "CB1", "CB2", "CB1", "CB2", "ENCORE"])]   # the column order assumed below
    for label, corpus in CORPORA:
        cells = [cited.get(corpus)]                                      # None for MS MARCO: no published value is printed
        cells += [_mean(colbert_runs(root, corpus, c)) for c in CONFIGS]
        cells.append(_mean(encore_runs(root, corpus)))
        rows.append((label, cells))
    return rows
