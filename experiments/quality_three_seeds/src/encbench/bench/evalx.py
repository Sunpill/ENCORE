"""nDCG via the standard BEIR evaluation code, plus persistent top-100 runfiles."""
import gzip
import json
import os

from .util import BASE

RUNS = os.path.join(BASE, "runs")


def evaluate(qrels: dict, results: dict) -> dict:
    from beir.retrieval.evaluation import EvaluateRetrieval
    for qid in qrels:                       # empty result lists still count
        results.setdefault(qid, {})
    ndcg, _map, recall, precision = EvaluateRetrieval.evaluate(qrels, results, [10, 100])
    return {
        "ndcg@10": round(ndcg["NDCG@10"], 6),
        "recall@10": round(recall["Recall@10"], 6),
        "recall@100": round(recall["Recall@100"], 6),
        "map@100": round(_map["MAP@100"], 6),
    }


def run_path(job_id: str) -> str:
    return os.path.join(RUNS, job_id + ".top100.json.gz")


def save_run(job_id: str, results: dict, k: int = 0) -> None:
    k = k or int(os.environ.get("ENCBENCH_TOPK", "100"))
    os.makedirs(RUNS, exist_ok=True)
    out = {qid: sorted(rd.items(), key=lambda x: -x[1])[:k]
           for qid, rd in results.items()}
    tmp = run_path(job_id) + ".tmp"
    with gzip.open(tmp, "wt") as f:
        json.dump(out, f)
    os.replace(tmp, run_path(job_id))


def load_run(job_id: str) -> dict:
    with gzip.open(run_path(job_id), "rt") as f:
        raw = json.load(f)
    return {qid: {did: s for did, s in lst} for qid, lst in raw.items()}


def top10_sets(job_id: str) -> dict:
    run = load_run(job_id)
    return {qid: set(d for d, _ in sorted(rd.items(), key=lambda x: -x[1])[:10])
            for qid, rd in run.items()}
