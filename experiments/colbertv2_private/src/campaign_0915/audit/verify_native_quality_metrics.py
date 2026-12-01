import argparse
import hashlib
import json
import math
import os
from pathlib import Path

for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[name] = "2"

import numpy as np

from verify_tiny_native_index import metric, read, sha

METRICS = ("ndcg_at10", "mrr_at10", "recall_at10", "candidate_recall", "oracle_ndcg_at10")
OLD_COLUMNS = (0, 1, 2, 5, 3)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--index", type=Path, required=True)
    p.add_argument("--search", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--bootstrap", type=int, default=10000)
    p.add_argument("--seed", type=int, default=20260915)
    p.add_argument("--courier-npz", type=Path)
    p.add_argument("--courier-query-ids", type=Path)
    p.add_argument("--courier-npz-sha256")
    args = p.parse_args()
    results = read(args.search / "RESULTS.json")
    completed = read(args.search / "SEARCH_COMPLETE.json")
    assert sha(args.search / "RESULTS.json") == completed["results_sha256"]
    qids, configs = results["query_ids"], results["configs"]
    assert qids == read(args.index / "query_ids.json")
    qrels = read(args.index / "qrels.json")
    docs = read(args.index / "doc_ids.json")
    assert len(docs) == len(set(docs)) and docs == sorted(docs)
    assert len(qids) == len(set(qids)) == results["query_count"]
    arrays = {name: np.empty((len(qids), len(METRICS)), dtype=np.float64) for name in configs}
    checked_traces, metric_cells = 0, 0
    for qi, qid in enumerate(qids):
        for bits, probe in sorted({(c["bits"], c["nprobe"]) for c in configs.values()}):
            with np.load(args.search / "traces" / f"b{bits}_p{probe}_q{qi:04d}.npz") as trace:
                order, full_pids, full_scores = trace["candidate_order"], trace["full_pids"], trace["full_scores"]
            assert len(order) == len(set(order)) and np.isfinite(full_scores).all()
            assert np.array_equal(np.sort(order), full_pids)
            assert np.all((0 <= full_pids) & (full_pids < len(docs)))
            checked_traces += 1
            for name, config in configs.items():
                if (config["bits"], config["nprobe"]) != (bits, probe):
                    continue
                assert list(config["per_query"]) == qids
                selected = np.sort(order[:config["ncandidate"]])
                scores = full_scores[np.searchsorted(full_pids, selected)]
                rank = selected[np.lexsort((selected, -scores))]
                ranked = [docs[row] for row in rank]
                observed = config["per_query"][qid]
                assert ranked[:10] == observed["top10"], (name, qid, "saved ranking")
                recalculated = metric(qrels[qid], ranked)
                positives = {key for key, value in qrels[qid].items() if value > 0}
                candidates = {docs[row] for row in selected}
                oracle = sorted(candidates, key=lambda key: (-qrels[qid].get(key, 0), key))
                recalculated["candidate_recall"] = len(positives & candidates) / len(positives) if positives else 0.0
                recalculated["candidate_hit"] = float(bool(positives & candidates))
                recalculated["oracle_ndcg_at10"] = metric(qrels[qid], oracle)["ndcg_at10"]
                assert len(candidates) == observed["actual_candidates"]
                for key, value in recalculated.items():
                    assert math.isfinite(observed[key]) and abs(value - observed[key]) <= 1e-12, (name, qid, key)
                    metric_cells += 1
                arrays[name][qi] = [recalculated[key] for key in METRICS]
    for name, values in arrays.items():
        for key, expected in zip(METRICS, values.mean(axis=0)):
            assert abs(configs[name]["means"][key] - expected) <= 1e-12
    contrasts = []
    for name, config in configs.items():
        if config["bits"] == 2:
            reference = f'b1_p{config["nprobe"]}_r{config["ncandidate"]}'
            if reference in arrays:
                contrasts.append((name, reference))
    for bits in sorted({c["bits"] for c in configs.values()}):
        for probe in sorted({c["nprobe"] for c in configs.values()}):
            names = sorted([name for name, c in configs.items() if (c["bits"], c["nprobe"]) == (bits, probe)], key=lambda name: configs[name]["ncandidate"])
            contrasts.extend((after, before) for before, after in zip(names[:-1], names[1:]))
    baseline = None
    if args.courier_npz:
        assert args.courier_query_ids and args.courier_npz_sha256
        assert sha(args.courier_npz) == args.courier_npz_sha256
        assert read(args.courier_query_ids) == qids
        baseline = {"npz": str(args.courier_npz), "sha256": args.courier_npz_sha256,
                    "query_ids": str(args.courier_query_ids), "query_ids_sha256": sha(args.courier_query_ids),
                    "column_order": [0, 1, 2, 5, 3], "direction": "native ColBERTv2 minus COURIER"}
        with np.load(args.courier_npz) as old:
            for key in old.files:
                if key.split("|")[0] != results["dataset"]:
                    continue
                assert old[key].shape == (len(qids), 9)
                values = old[key][:, OLD_COLUMNS]
                assert np.isfinite(values).all()
                baseline_name = "courier::" + key
                arrays[baseline_name] = values
                contrasts.extend((name, baseline_name) for name in configs)
    labels, deltas = [], []
    for after, before in contrasts:
        for column, key in enumerate(METRICS):
            labels.append({"after": after, "before": before, "metric": key})
            deltas.append(arrays[after][:, column] - arrays[before][:, column])
    rng = np.random.default_rng(args.seed)
    weights = np.zeros((args.bootstrap, len(qids)), dtype=np.float64)
    for row in weights:
        row[:] = np.bincount(rng.integers(0, len(qids), size=len(qids)), minlength=len(qids)) / len(qids)
    intervals = []
    for start in range(0, len(deltas), 64):
        delta = np.stack(deltas[start:start + 64], axis=1)
        bootstrap = weights @ delta
        bounds = np.quantile(bootstrap, [.025, .975], axis=0)
        for i in range(delta.shape[1]):
            intervals.append(labels[start + i] | {"mean_delta": float(delta[:, i].mean()),
                                                "lower_95": float(bounds[0, i]), "upper_95": float(bounds[1, i])})
    args.out.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(args.out / "recomputed_per_query.npz", **{name: values for name, values in arrays.items() if not name.startswith("courier::")})
    (args.out / "paired_intervals.json").write_text(json.dumps(intervals, indent=2, allow_nan=False) + "\n")
    report = {"status": "PASS", "scope": "All saved native ranking/raw-score traces, qrels metrics and paired quality intervals. This does not rerun model inference, whole-index scoring or PIR.",
              "dataset": results["dataset"], "query_count": len(qids), "configuration_count": len(configs),
              "checked_traces": checked_traces, "metric_cells": metric_cells, "metric_order": list(METRICS),
              "results_sha256": sha(args.search / "RESULTS.json"), "qrels_sha256": sha(args.index / "qrels.json"),
              "source_sha256": sha(__file__), "courier_baseline": baseline,
              "contrasts": len(contrasts), "intervals": len(intervals), "bootstrap_samples": args.bootstrap,
              "seed": args.seed, "inference_scope": "Nominal pointwise paired percentile intervals; no multiplicity adjustment, no equivalence or universal-superiority claim.",
              "outputs": {name: sha(args.out / name) for name in ("recomputed_per_query.npz", "paired_intervals.json")}}
    (args.out / "VERIFIED.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"status": "PASS", "out": str(args.out), "intervals": len(intervals)}))


if __name__ == "__main__":
    main()
