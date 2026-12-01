import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import time

for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[name] = "2"

import numpy as np

SCORE_ATOL = 1e-4


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for part in iter(lambda: handle.read(4 << 20), b""):
            h.update(part)
    return h.hexdigest()


def metric(qrels, ranked):
    positives = {key for key, value in qrels.items() if value > 0}
    ideal = sum(value / math.log2(i + 2) for i, value in enumerate(sorted(qrels.values(), reverse=True)[:10]))
    observed = sum(qrels.get(key, 0) / math.log2(i + 2) for i, key in enumerate(ranked[:10]))
    hits = [i + 1 for i, key in enumerate(ranked[:10]) if key in positives]
    return {"ndcg_at10": observed / ideal if ideal else 0.0,
            "recall_at10": len(positives.intersection(ranked[:10])) / len(positives) if positives else 0.0,
            "hit_at10": float(bool(hits)), "mrr_at10": 1.0 / hits[0] if hits else 0.0}


def decoded(codes, packed, centroids, weights, bits):
    labels = np.zeros((len(codes), 128), dtype=np.int64)
    # Deliberately index each serialized bit; independent of producer unpackbits/reshape.
    for dimension in range(128):
        for bit in range(bits):
            position = dimension * bits + bit
            labels[:, dimension] |= ((packed[:, position // 8] >> (7 - position % 8)) & 1).astype(np.int64) << bit
    vectors = centroids[codes].astype(np.float32) + weights[labels].astype(np.float32)
    vectors /= np.sqrt((vectors * vectors).sum(axis=1, keepdims=True))
    return vectors


def rank(scores, ids):
    return ids[np.lexsort((ids, -scores))]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--index", required=True, type=Path)
    parser.add_argument("--search", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--max-queries", type=int, default=3)
    parser.add_argument("--max-tokens", type=int, default=2_000_000)
    args = parser.parse_args()
    begun = time.time()
    complete = read(args.index / "ENCODE_COMPLETE.json")
    assert complete["tokens"] <= args.max_tokens, "This direct verifier is for the declared tiny index."
    assert sha(args.index / "chunks_manifest.json") == complete["manifest_sha256"]
    all_codes, all_lengths, doc_ids, packed = [], [], [], {1: [], 2: []}
    checked_files = 0
    for chunk in read(args.index / "chunks_manifest.json"):
        root = args.index / "chunks" / f'{chunk["chunk"]:06d}'
        for name, row in chunk["files"].items():
            assert (root / name).stat().st_size == row["bytes"]
            assert sha(root / name) == row["sha256"]
            checked_files += 1
        codes = np.fromfile(root / "codes.u32", dtype="<u4")
        lengths = np.load(root / "doclens.npy")
        assert len(codes) == chunk["tokens"] == lengths.sum()
        assert len(lengths) == chunk["documents"]
        all_codes.append(codes)
        all_lengths.append(lengths)
        doc_ids.extend(read(root / "doc_ids.json"))
        for bits in (1, 2):
            packed[bits].append(np.fromfile(root / f"residual_b{bits}.u8", dtype=np.uint8).reshape(-1, 16 * bits))
    codes, lengths = np.concatenate(all_codes), np.concatenate(all_lengths)
    assert len(doc_ids) == len(set(doc_ids)) == len(lengths)
    assert doc_ids == sorted(doc_ids)
    assert np.all(lengths > 0)
    offsets = np.concatenate(([0], np.cumsum(lengths, dtype=np.int64)))
    token_pids = np.repeat(np.arange(len(lengths)), lengths.astype(np.int64))
    codec = dict(np.load(args.index / "codec.npz"))
    results = read(args.search / "RESULTS.json")
    assert sha(args.search / "RESULTS.json") == read(args.search / "SEARCH_COMPLETE.json")["results_sha256"]
    query_ids = results["query_ids"]
    all_query_ids = read(args.index / "query_ids.json")
    queries = np.load(args.index / "query_vectors.npy")
    qrels = read(args.index / "qrels.json")
    assert query_ids == all_query_ids[:len(query_ids)]
    cells, discrepancies, maximum_error = [], [], 0.0
    configs = results["configs"]
    raw_metric_cells = 0
    for name, config in configs.items():
        assert list(config["per_query"]) == query_ids
        for qid, row in config["per_query"].items():
            assert len(row["top10"]) == len(set(row["top10"]))
            assert set(row["top10"]) <= set(doc_ids)
            expected = metric(qrels[qid], row["top10"])
            for key, value in expected.items():
                assert math.isfinite(row[key]) and abs(value - row[key]) < 1e-12, (name, qid, key)
                raw_metric_cells += 1
        for key in ("ndcg_at10", "recall_at10", "hit_at10", "mrr_at10"):
            average = sum(row[key] for row in config["per_query"].values()) / len(query_ids)
            assert abs(average - config["means"][key]) < 1e-12
    for bits in sorted({row["bits"] for row in configs.values()}):
        vectors = decoded(codes, np.concatenate(packed[bits]), codec["centroids"], codec[f"weights_b{bits}"], bits)
        assert np.isfinite(vectors).all()
        for qi, qid in enumerate(query_ids[:args.max_queries]):
            query = queries[qi]
            similarities = vectors @ query.T
            full_scores_all = np.maximum.reduceat(similarities, offsets[:-1], axis=0).sum(axis=1)
            centroid_scores = query @ codec["centroids"].T
            for probe in sorted({row["nprobe"] for row in configs.values() if row["bits"] == bits}):
                selected_per_token = np.argsort(-centroid_scores, axis=1, kind="stable")[:, :probe]
                selected_cells = np.unique(selected_per_token)
                tokens = np.flatnonzero(np.isin(codes, selected_cells))
                pids = np.unique(token_pids[tokens])
                partial_max = np.full((len(lengths), len(query)), -np.inf, dtype=np.float32)
                np.maximum.at(partial_max, token_pids[tokens], similarities[tokens])
                partial = partial_max[pids].sum(axis=1)
                candidate_order = rank(partial, pids)
                trace = dict(np.load(args.search / "traces" / f"b{bits}_p{probe}_q{qi:04d}.npz"))
                assert np.array_equal(selected_per_token, trace["per_token_cells"])
                assert np.array_equal(selected_cells, trace["cells"])
                assert np.array_equal(tokens, np.sort(trace["tokens"]))
                assert np.array_equal(pids, trace["pool_pids"])
                error_partial = float(np.max(np.abs(partial - trace["partial_scores"])))
                error_full = float(np.max(np.abs(full_scores_all[trace["full_pids"]] - trace["full_scores"])))
                maximum_error = max(maximum_error, error_partial, error_full)
                assert maximum_error <= SCORE_ATOL, maximum_error
                assert np.all(partial <= full_scores_all[pids] + SCORE_ATOL)
                exact_candidate = np.array_equal(candidate_order[:len(trace["candidate_order"])], trace["candidate_order"])
                if not exact_candidate:
                    discrepancies.append({"query": qid, "bits": bits, "probe": probe, "type": "candidate_order_float_path_difference"})
                for name, config in configs.items():
                    if config["bits"] != bits or config["nprobe"] != probe:
                        continue
                    selected = candidate_order[:config["ncandidate"]]
                    final = rank(full_scores_all[selected], selected)
                    top10 = [doc_ids[value] for value in final[:10]]
                    row = config["per_query"][qid]
                    if top10 != row["top10"]:
                        discrepancies.append({"query": qid, "config": name, "type": "top10_float_path_difference", "expected": top10, "observed": row["top10"]})
                    positives = {key for key, value in qrels[qid].items() if value > 0}
                    selected_ids = {doc_ids[value] for value in selected}
                    coverage = len(positives & selected_ids) / len(positives) if positives else 0.0
                    oracle = sorted(selected_ids, key=lambda key: (-qrels[qid].get(key, 0), key))
                    assert abs(coverage - row["candidate_recall"]) < 1e-12
                    assert abs(metric(qrels[qid], oracle)["ndcg_at10"] - row["oracle_ndcg_at10"]) < 1e-12
                cells.append({"query_id": qid, "bits": bits, "probe": probe, "selected_tokens": len(tokens),
                              "pool_documents": len(pids), "candidate_order_exact": exact_candidate,
                              "partial_max_abs_error": error_partial, "full_max_abs_error": error_full})
    report = {"status": "PASS" if not discrepancies else "NEEDS_FLOAT_RANK_REVIEW", "scope": "All saved top10 metric cells and declared tiny-index query subset direct full-vector/partial-vector replay; not full production index audit.",
              "index": str(args.index), "search": str(args.search), "source_sha256": sha(__file__),
              "checked_chunk_files": checked_files, "tokens": len(codes), "documents": len(doc_ids),
              "raw_metric_cells": raw_metric_cells, "direct_query_limit": args.max_queries,
              "score_atol": SCORE_ATOL, "maximum_score_error": maximum_error,
              "cells": cells, "discrepancies": discrepancies, "elapsed_seconds": time.time() - begun}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"status": report["status"], "out": str(args.out), "direct_cells": len(cells), "raw_metric_cells": raw_metric_cells}))
    assert not discrepancies, "Review and preserve float/ranking discrepancies before accepting the gate."


if __name__ == "__main__":
    main()
