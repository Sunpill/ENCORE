"""AToMiC metrics recomputed from the released ranking files (shared by table_atomic.py, the cross-modal column
modules, the claim module and tools/figures/atomic_examples_check.py).

Written for the artifact release; it is not part of any measured pipeline.

The definitions repeat those of the as-run scorers experiments/atomic/src/score_atomic.py (nDCG@10 with the NIST grade
as gain, Judged@10, Crecall@32, the rerank of a list's top 32 by the stored jina-reranker-m0 scores) and
experiments/atomic/src/condensed.py (nDCG'@10: drop the images NIST never judged from a list cut to its top 32, then
nDCG@10). Inputs, all under experiments/atomic/results:
  qsets/test/query_ids.json, qsets/test/qrels.json      74 queries, every judged grade (0, 1, 2)
  ce/ce_0*.json                                         reranker score of every (query, image) pair in a top 32
  ROW_IMAGE_IDS.json                                    corpus row -> image id for the rows of the ranking files
  builds/s1/prepared_test/exact_top{10,32}.json         exhaustive search (image ids)
  builds/s<s>/candidate_files_test/*.candidates.tsv     ENCORE first-stage candidates (corpus rows, best first)
  tiptoe/s<s>/rankings.txt, pillar/rankings_c3_qstar_s<s>.txt,
  pacmann/runs/pac192_s<s>/rankings.txt, pacmann_exact/s<s>/rankings.txt     one line of corpus rows per query
"""
import csv
import json
import math
from pathlib import Path

SEEDS = (1, 2, 3)


def _json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load(root):
    res = Path(root) / "experiments" / "atomic" / "results"
    qids = _json(res / "qsets/test/query_ids.json")
    rels = _json(res / "qsets/test/qrels.json")
    rowmap = _json(res / "ROW_IMAGE_IDS.json")["rows"]
    scores = {}
    for f in sorted((res / "ce").glob("ce_*.json")):
        scores.update(_json(f))

    def from_lines(path):
        lines = Path(path).read_text().splitlines()
        assert len(lines) == len(qids), (path, len(lines))
        return {q: [rowmap[x] for x in line.split()][:100] for q, line in zip(qids, lines)}

    def from_table(path):
        out = {q: [] for q in qids}
        with Path(path).open() as fh:
            for row in csv.DictReader(fh, delimiter="\t"):
                out[qids[int(row["query_row"])]].append(rowmap[row["document_row"]])
        return out

    lists = {}
    for s in SEEDS:
        for bits in (1, 2):
            for p in (64, 128):
                lists[f"courier_saq{bits}_p{p}_s{s}"] = from_table(
                    res / f"builds/s{s}/candidate_files_test/strict_cap1.5__saq_b{bits}__p{p}.candidates.tsv")
        lists[f"tiptoe_s{s}"] = from_lines(res / f"tiptoe/s{s}/rankings.txt")
        lists[f"pillar_c3_s{s}"] = from_lines(res / f"pillar/rankings_c3_qstar_s{s}.txt")
        lists[f"pacmann192_s{s}"] = from_lines(res / f"pacmann/runs/pac192_s{s}/rankings.txt")   # Piano client
        lists[f"exact_s{s}"] = from_lines(res / f"pacmann_exact/s{s}/rankings.txt")              # every record delivered
    return dict(qids=qids, rels=rels, scores=scores, lists=lists,
                exact10=_json(res / "builds/s1/prepared_test/exact_top10.json"),
                exact32=_json(res / "builds/s1/prepared_test/exact_top32.json"))


def rerank(d, q, lst):
    """Top 32 of a list in the order of the stored reranker scores (ties by image id), as score_atomic.py."""
    return sorted(lst[:32], key=lambda doc: (-d["scores"][f"{q}|{doc}"], doc))


def _dcg(gains):
    return sum(g / math.log2(i + 2) for i, g in enumerate(gains))


def metric(ranked, judged, candidates):
    """nDCG@10 (gain = grade, unjudged = 0), Judged@10 and Crecall@32 of one query."""
    positive = {doc: float(g) for doc, g in judged.items() if g > 0}
    gains = [positive.get(doc, 0.0) for doc in ranked[:10]]
    ideal = sorted(positive.values(), reverse=True)[:10]
    return dict(ndcg10=_dcg(gains) / _dcg(ideal),
                judged10=sum(doc in judged for doc in ranked[:10]) / 10,
                crecall32=len(set(candidates[:32]) & set(positive)) / len(positive))


def condensed(ranked, judged):
    """nDCG'@10: nDCG@10 of the list after the unjudged images are removed."""
    positive = {doc: float(g) for doc, g in judged.items() if g > 0}
    gains = [positive.get(doc, 0.0) for doc in [x for x in ranked if x in judged][:10]]
    return _dcg(gains) / _dcg(sorted(positive.values(), reverse=True)[:10])


def _mean(values):
    values = list(values)
    return sum(values) / len(values)


def run_metrics(d, lists, own_top=None):
    """Query means of one run. lists: {query id: ranked image ids}. own_top: the list scored as the system's own
    ranking when it differs from `lists` (exhaustive search: its top 10 file)."""
    q_all, rels = d["qids"], d["rels"]
    own = [metric((own_top or lists)[q], rels[q], lists[q]) for q in q_all]
    ce = [metric(rerank(d, q, lists[q]), rels[q], lists[q]) for q in q_all]
    return dict(
        own_ndcg10=_mean(m["ndcg10"] for m in own), ce_ndcg10=_mean(m["ndcg10"] for m in ce),
        own_judged10=_mean(m["judged10"] for m in own), ce_judged10=_mean(m["judged10"] for m in ce),
        crecall32=_mean(m["crecall32"] for m in own),
        own_condensed=_mean(condensed(lists[q][:32], rels[q]) for q in q_all),
        ce_condensed=_mean(condensed(rerank(d, q, lists[q]), rels[q]) for q in q_all))


def system_means(d, arm):
    """Mean over the three runs of an arm ('tiptoe', 'exact', 'pillar_c3', 'courier_saq2_p128', ...); 'exhaustive' has one run."""
    if arm == "exhaustive":
        runs = [run_metrics(d, d["exact32"], d["exact10"])]
    else:
        runs = [run_metrics(d, d["lists"][f"{arm}_s{s}"]) for s in SEEDS]
    return {k: _mean(r[k] for r in runs) for k in runs[0]}, runs


def top1(d, arm, s, q, reranked=True):
    lst = d["lists"][f"{arm}_s{s}"][q]
    return rerank(d, q, lst)[0] if reranked else lst[0]


def relevant(d, q, doc):
    return (d["rels"][q].get(doc) or 0) > 0
