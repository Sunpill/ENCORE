#!/usr/bin/env python3
"""Read-only public PBC geometry and matching audit; no PIR or model inference.

Use --study for fresh-FP32 quality directories (preferred) or --manifest for an
existing official_saq_fixed_clusters_v1 export. Only --out is written. A maximum
matching checks feasibility; it DOES NOT emulate Rust SmallRng/500-kick cuckoo.
"""
import argparse
from collections import Counter, deque
import hashlib
import json
import os
from pathlib import Path
import sys
import time

# Set before importing numpy; this script also pins itself to one allowed core.
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
              "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_name] = "1"
import numpy as np

MASK = (1 << 64) - 1
SEEDS = (0x9E3779B97F4A7C15, 0xC2B2AE3D27D4EB4F, 0x165667B19E3779F9)
SOURCE_NAME = "fresh_backend_1789481491__fetch_stage_fresh_keys.rs"
CHUNK = 131072


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def small_file(path, expected=None):
    path = Path(path)
    got = sha(path)
    require(expected is None or got == expected, f"SHA256 mismatch: {path}")
    return {"path": str(path.resolve()), "bytes": path.stat().st_size,
            "sha256": got, "expected_sha256_checked": expected is not None}


def splitmix64(x):
    x = (x + SEEDS[0]) & MASK
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & MASK
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & MASK
    return x ^ (x >> 31)


def h3(record, buckets):
    return tuple(splitmix64(int(record) ^ seed) % buckets for seed in SEEDS)


def vector_hashes(records, buckets):
    out = []
    for seed in SEEDS:
        x = records ^ np.uint64(seed)
        x = x + np.uint64(SEEDS[0])
        x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        x ^= x >> np.uint64(31)
        out.append((x % np.uint64(buckets)).astype(np.int64))
    return out


def directory_counts(records, buckets):
    """Match Rust build_dirs: each record occurs once per distinct hash bucket."""
    require(0 < records <= (1 << 32) and buckets > 0, "invalid directory dimensions")
    counts = np.zeros(buckets, dtype=np.int64)
    unique_degree_hist = Counter()
    for start in range(0, records, CHUNK):
        ids = np.arange(start, min(records, start + CHUNK), dtype=np.uint64)
        a, b, c = vector_hashes(ids, buckets)
        keep_b, keep_c = b != a, (c != a) & (c != b)
        counts += np.bincount(a, minlength=buckets)
        counts += np.bincount(b[keep_b], minlength=buckets)
        counts += np.bincount(c[keep_c], minlength=buckets)
        degrees = 1 + keep_b.astype(np.int8) + keep_c.astype(np.int8)
        unique_degree_hist.update({int(k): int(v) for k, v in
                                  zip(*np.unique(degrees, return_counts=True))})
    total, maximum = int(counts.sum()), int(counts.max())
    require(total == sum(k * v for k, v in unique_degree_hist.items()),
            "directory replication accounting mismatch")
    return {"records": records, "buckets": buckets,
            "total_unique_record_copies": total,
            "duplicate_hash_edges_removed": 3 * records - total,
            "unique_bucket_degree_histogram": dict(sorted(unique_degree_hist.items())),
            "bucket_record_counts": counts.tolist(), "max_bucket_records": maximum,
            "min_bucket_records": int(counts.min()),
            "fixed_max_padded_record_slots": buckets * maximum,
            "padding_record_slots": buckets * maximum - total,
            "directory_u32_id_payload_B": 4 * total,
            "alternative_flat_u64_offsets_B": 8 * (buckets + 1),
            "rust_vec_headers_B_64bit_estimate": 24 * buckets,
            "directory_scope": "Exact u32 ID payload, not allocator capacity/RSS. "
                "Vec capacity slack and Rust allocator overhead unmeasured. Directory "
                "is corpus-size dependent, computable from public hashes."}


def maximum_matching(adjacency, buckets):
    """Deterministic augmenting-path bipartite matching, no random kicks."""
    owner = [-1] * buckets
    left_bucket = [-1] * len(adjacency)
    for root in range(len(adjacency)):
        queue = deque([root])
        seen_left = {root}
        parent_bucket = {}
        empty = None
        while queue and empty is None:
            left = queue.popleft()
            for bucket in adjacency[left]:
                if bucket in parent_bucket:
                    continue
                parent_bucket[bucket] = left
                if owner[bucket] == -1:
                    empty = bucket
                    break
                other = owner[bucket]
                if other not in seen_left:
                    seen_left.add(other)
                    queue.append(other)
        if empty is not None:
            bucket = empty
            while bucket != -1:
                left = parent_bucket[bucket]
                old_bucket = left_bucket[left]
                owner[bucket] = left
                left_bucket[left] = bucket
                bucket = old_bucket
    matched = sum(b != -1 for b in left_bucket)
    require(sum(v != -1 for v in owner) == matched, "matching cardinality disagreement")
    for left, bucket in enumerate(left_bucket):
        require(bucket == -1 or (bucket in adjacency[left] and owner[bucket] == left),
                "invalid matching edge")
    return left_bucket


def summarize_requests(requests, records, batch):
    buckets = (3 * batch + 1) // 2
    hist = Counter()
    failures, duplicate_edges, matches, genuine, padded, dummy = [], 0, 0, 0, 0, 0
    placement_hash = hashlib.sha256()
    row_stats = []
    for qi, original in requests:
        ids = [int(x) for x in original]
        require(len(ids) <= batch and len(ids) == len(set(ids)),
                f"duplicate/oversize query requests: {qi}")
        require(all(0 <= x < records for x in ids), f"out-of-range record in query {qi}")
        genuine += len(ids)
        fill = 0
        # Match replay_courier_fresh's fixed text batch fillers. Cluster queries
        # already have exactly p real probe IDs.
        used = set(ids)
        while len(ids) < batch:
            require(fill < records, "cannot fill batch with distinct public record IDs")
            if fill not in used:
                ids.append(fill)
                used.add(fill)
                padded += 1
            fill += 1
        triples = [h3(record, buckets) for record in ids]
        adjacency = [tuple(dict.fromkeys(triple)) for triple in triples]
        duplicate_edges += sum(3 - len(row) for row in adjacency)
        chosen = maximum_matching(adjacency, buckets)
        count = sum(x != -1 for x in chosen)
        unplaced = [ids[i] for i, b in enumerate(chosen) if b == -1]
        if unplaced:
            failures.append({"query_index": qi, "unmatched_records": unplaced})
        hist[buckets - count] += 1
        matches += count
        dummy += buckets - count
        record = {"query_index": qi, "requested_ids": ids, "matched_buckets": chosen}
        placement_hash.update(json.dumps(record, sort_keys=True, separators=(",", ":")).encode())
        row_stats.append({"query_index": qi, "matched": count,
                          "dummy_buckets": buckets - count})
    return {"batch": batch, "public_buckets": buckets, "queries": len(requests),
            "physical_queries_total": buckets * len(requests),
            "genuine_requested_records_total": genuine,
            "public_fill_record_reads_total": padded,
            "matched_record_reads_total": matches, "dummy_queries_total": dummy,
            "duplicate_hash_edges_removed_in_queries": duplicate_edges,
            "dummy_bucket_histogram": dict(sorted(hist.items())),
            "infeasible_query_count": len(failures), "infeasible_examples": failures[:10],
            "placement_sha256": placement_hash.hexdigest(),
            "sample_rows": row_stats[:3] + (row_stats[-1:] if len(row_stats) > 3 else []),
            "semantics": "Exactly one query in every public bucket: matched record or dummy. "
                "Legacy dummy targets a random address within cap_items, not a dedicated "
                "dummy record. Input IDs must be unique; hash collisions are deduplicated "
                "only within each record's three candidate buckets."}


def load_candidates(path, nqueries, wanted, limit=256):
    rows = {qi: [] for qi in wanted}
    seen_rows = set()
    with Path(path).open(encoding="utf-8") as stream:
        require(next(stream).rstrip("\r\n") ==
                "query_row\tdocument_row\tcosine_estimate", "unexpected candidate TSV header")
        for line in stream:
            if not line.strip():
                continue
            parts = line.split()
            require(len(parts) == 3, "malformed candidate row")
            qi, record = int(parts[0]), int(parts[1])
            require(0 <= qi < nqueries, "candidate query index outside query population")
            seen_rows.add(qi)
            if qi in rows:
                rows[qi].append(record)
                require(len(rows[qi]) <= limit, "candidate file exceeds fixed R")
    require(all(qi in seen_rows for qi in wanted), "requested query has no candidate rows")
    return [(qi, rows[qi]) for qi in wanted]


def occupancy(path, records, cells):
    require(Path(path).stat().st_size == records * 4, "assignment byte count mismatch")
    a = np.memmap(path, dtype="<u4", mode="r", shape=(records,))
    counts = np.zeros(cells, dtype=np.int64)
    for start in range(0, records, CHUNK):
        part = a[start:start + CHUNK]
        require(int(part.max()) < cells, "invalid/dropped assignment ID")
        counts += np.bincount(part.astype(np.int64), minlength=cells)
    require(int(counts.sum()) == records, "assignment count disagreement")
    return counts


def dataset_from_study(study, budgets):
    study = Path(study).resolve()
    complete = read(study / "COMPLETE.json")
    require(complete["status"] == "PASS" and not complete.get("gate", True)
            and complete["precision"] == "fresh_fp32" and complete["NQ"] == 400,
            "study must be completed full fresh-FP32 400-query evidence")
    prepared = study / "sweep_prepared"
    meta = read(prepared / "prepared.done.json")
    selection = read(study / "SELECTION.json")
    require(selection["p"] == complete["selected_p"], "selected p disagrees")
    require(meta["N"] == complete["N"] == meta["full_N"], "corpus count mismatch")
    provenance = [small_file(study / "COMPLETE.json"), small_file(study / "SELECTION.json"),
                  small_file(prepared / "prepared.done.json"),
                  small_file(study / "A1/results.json", selection["A1_results_sha256"])]
    for phase in ("A1", "A2"):
        proof_path = study / phase / "VERIFIED.json"
        provenance.append(small_file(proof_path, complete[phase + "_verified_sha256"]))
        proof = read(proof_path)
        require(proof["status"] == "PASS", "quality verifier not PASS")
        provenance.append(small_file(study / phase / "results.json", proof["results_sha256"]))
    for name in ("assignment_strict_cap1.5.u32", "probes.u32", "query_ids.json"):
        provenance.append(small_file(prepared / name, meta["artifacts"][name]["sha256"]))
    cells, docs, stride = 4096, int(meta["N"]), int(meta["probe_stride"])
    result = {"dataset": complete["dataset"], "precision": "fresh_fp32", "documents": docs,
              "cells": cells, "selected_p": int(selection["p"]), "probe_stride": stride,
              "query_ids": str(prepared / "query_ids.json"), "probes": str(prepared / "probes.u32"),
              "assignment": str(prepared / "assignment_strict_cap1.5.u32"),
              "provenance": provenance, "codecs": [], "skipped_candidate_schedules": []}
    schedules = sorted(set(budgets or []) | {int(selection["p"])})
    for bits in (1, 2):
        prefix = study / "codecs" / f"strict_cap1.5__saq_b{bits}"
        codec_path = Path(str(prefix) + ".codec.json")
        codec = read(codec_path)
        require(codec["N"] == docs and codec["L"] == cells and codec["D"] == 768,
                "codec does not match full fresh study")
        require(codec["serialized_all_bytes_equal"] and codec["packed_roundtrip_mismatches"] == 0,
                "codec serialization verifier did not pass")
        width = int(codec["packed_record_bytes_with_ID"])
        packed = Path(str(prefix) + ".packed.bin")
        require(packed.stat().st_size == docs * width, "packed fresh SAQ size mismatch")
        files = [small_file(codec_path), small_file(str(prefix) + ".parameters.bin")]
        candidates = {}
        for budget in schedules:
            require(0 < budget <= stride, "probe budget outside stored prefix")
            path = study / "candidate_files" / f"strict_cap1.5__saq_b{bits}__p{budget}.candidates.tsv"
            if not path.exists():
                require(budget != int(selection["p"]), "selected-p candidate evidence missing")
                result["skipped_candidate_schedules"].append({"nbits": bits, "p": budget,
                    "path": str(path), "reason": "No frozen candidate file; no inference performed"})
                continue
            evidence = small_file(path)
            candidates[budget] = {"path": str(path), "evidence": evidence}
        # The selected-p candidate file is authenticated by frozen A2 config.
        configs = read(study / "A2_candidates.json")["configs"]
        config = next(c for c in configs if c["selector"] == f"saq_b{bits}"
                      and c["p"] == int(selection["p"]))
        require(candidates[int(selection["p"])]["evidence"]["sha256"] ==
                config["candidate_file_sha256"], "selected candidate hash mismatch")
        result["codecs"].append({"nbits": bits, "packed_record_bytes": width,
            "packed_file": {"path": str(packed), "bytes": packed.stat().st_size,
                            "content_hash_checked": False},
            "codec_provenance": files, "candidate_schedules": candidates})
    result["probe_budgets"] = schedules
    return result


def dataset_from_manifest(path):
    path = Path(path).resolve()
    manifest = read(path)
    require(manifest["layout"] == "official_saq_fixed_clusters_v1" and
            manifest["policy"] == "strict_cap1.5" and manifest["R"] == 256,
            "unsupported manifest layout/policy/R")
    require(manifest["stores"]["text"]["record_bytes"] == 2048, "unexpected text record")
    provenance = [small_file(path)]
    for name in ("probes.u32", "assignment_strict_cap1.5.u32"):
        item = manifest["validated_inputs"][name]
        provenance.append(small_file(item["path"], item["sha256"]))
    provenance.append(small_file(manifest["query_ids"], manifest["query_ids_sha256"]))
    for store in manifest["stores"].values():
        require(Path(store["path"]).stat().st_size == store["records"] * store["record_bytes"],
                "exported store size mismatch")
    candidate = manifest["recorded_candidates"]
    evidence = small_file(candidate["path"], candidate["recorded_sha256"])
    return {"dataset": manifest["dataset"], "precision": "from_export_manifest_not_inferred",
            "documents": int(manifest["documents"]), "cells": int(manifest["cells"]),
            "selected_p": int(manifest["p"]), "probe_stride": int(manifest["probe_stride"]),
            "query_ids": manifest["query_ids"], "probes": manifest["probes"],
            "assignment": manifest["validated_inputs"]["assignment_strict_cap1.5.u32"]["path"],
            "expected_capacity": int(manifest["capacity"]),
            "actual_stores": manifest["stores"], "provenance": provenance,
            "probe_budgets": [int(manifest["p"])], "skipped_candidate_schedules": [],
            "codecs": [{"nbits": manifest["nbits"],
                "packed_record_bytes": int(manifest["packed_record_bytes"]),
                "candidate_schedules": {int(manifest["p"]):
                    {"path": candidate["path"], "evidence": evidence}}}]}


def audit_dataset(data, indices, directory_cache):
    records, cells = data["documents"], data["cells"]
    qids = read(data["query_ids"])
    require(len(qids) == 400, "expected 400 query IDs")
    wanted = list(range(400)) if indices is None else indices
    require(len(wanted) == len(set(wanted)) and all(0 <= q < 400 for q in wanted),
            "invalid query sample")
    require(Path(data["probes"]).stat().st_size == 400 * data["probe_stride"] * 4,
            "probe prefix byte size mismatch")
    probes = np.memmap(data["probes"], dtype="<u4", mode="r", shape=(400, data["probe_stride"]))
    counts = occupancy(data["assignment"], records, cells)
    capacity = int(counts.max())
    require(capacity == (3 * records + 2 * cells - 1) // (2 * cells),
            "strict assignment max differs from ceil(1.5N/L), inspect rather than reuse stale sizes")
    require("expected_capacity" not in data or capacity == data["expected_capacity"],
            "manifest capacity mismatch")
    output = {k: v for k, v in data.items() if k not in ("codecs", "actual_stores")}
    output["query_indices_scope"] = "all400" if indices is None else wanted
    output["occupancy"] = {"capacity": capacity, "documents": records,
        "min_count": int(counts.min()), "max_count": capacity,
        "sum_count": int(counts.sum()), "capacity_slots": cells * capacity,
        "padding_document_slots": cells * capacity - records}
    output["probe_audits"], output["codec_audits"] = [], []

    def geometry(n, width, batch):
        w = (3 * batch + 1) // 2
        key = (n, w)
        if key not in directory_cache:
            directory_cache[key] = directory_counts(n, w)
        d = directory_cache[key]
        return {"directory_key": f"n{n}_w{w}", "records": n, "record_bytes": width,
            "batch": batch, "buckets": w, "logical_store_B": n * width,
            "replicated_unpadded_B": d["total_unique_record_copies"] * width,
            "all_bucket_fixed_max_B": d["fixed_max_padded_record_slots"] * width,
            "bucket_padding_B": d["padding_record_slots"] * width,
            "max_bucket_records": d["max_bucket_records"],
            "scope": "Logical fixed-record sizes before backend-specific polynomial/dimension "
                     "padding, ciphertext expansion, keys, network framing, or InsPIRe adaptation."}

    for budget in data["probe_budgets"]:
        requests = [(qi, probes[qi, :budget].tolist()) for qi in wanted]
        stage = summarize_requests(requests, cells, budget)
        pools = [int(counts[probes[qi, :budget]].sum()) for qi in wanted]
        stage["p"] = budget
        stage["real_pool_records"] = {"min": min(pools), "max": max(pools),
                                       "mean": sum(pools) / len(pools)}
        output["probe_audits"].append(stage)
    for codec in data["codecs"]:
        width = codec["packed_record_bytes"]
        cluster_bytes = 4 + capacity * width
        record = {k: v for k, v in codec.items() if k != "candidate_schedules"}
        record.update({"cluster_record_B": cluster_bytes, "cluster_length_header_B": 4,
            "cluster_store_B": cells * cluster_bytes,
            "unpadded_saq_records_B": records * width,
            "cluster_padding_B": (cells * capacity - records) * width,
            "text_record_B": 2048, "text_store_B": records * 2048,
            "cluster_geometries": [geometry(cells, cluster_bytes, p)
                                   for p in data["probe_budgets"]],
            "text_geometry": geometry(records, 2048, 256), "candidate_audits": []})
        if "actual_stores" in data:
            require(data["actual_stores"]["cluster"]["record_bytes"] == cluster_bytes,
                    "actual cluster record does not match fresh capacity and codec")
        for budget, item in sorted(codec["candidate_schedules"].items()):
            rows = load_candidates(item["path"], 400, wanted)
            audit = summarize_requests(rows, records, 256)
            audit.update({"p": budget, "candidate_file": item["evidence"]})
            record["candidate_audits"].append(audit)
        output["codec_audits"].append(record)
    return output


def self_test():
    # Known SplitMix64 first output plus scalar/vector edge agreement.
    require(splitmix64(0) == 0xE220A8397B1DCDAF, "SplitMix64 known vector")
    ids = np.array([0, 1, 2, 4095, (1 << 32) - 1, MASK], dtype=np.uint64)
    for w in (1, 2, 3, 96, 384, 768):
        vector = np.stack(vector_hashes(ids, w), axis=1).tolist()
        require(vector == [list(h3(int(x), w)) for x in ids], "vector/scalar hash mismatch")
        stats = directory_counts(31, w)
        expected = [0] * w
        for r in range(31):
            for b in set(h3(r, w)):
                expected[b] += 1
        require(stats["bucket_record_counts"] == expected, "directory dedup mismatch")
    # Exhaustive small-graph matching oracle catches augmenting/reassignment bugs.
    import itertools
    def brute(graph, index=0, used=frozenset()):
        if index == len(graph):
            return 0
        choices = [brute(graph, index + 1, used)]
        choices.extend(1 + brute(graph, index + 1, used | {b}) for b in graph[index] if b not in used)
        return max(choices)
    edges = [(), (0,), (1,), (2,), (0, 1), (0, 2), (1, 2), (0, 1, 2)]
    checked = 0
    for graph in itertools.product(edges, repeat=3):
        answer = maximum_matching(graph, 3)
        require(sum(b != -1 for b in answer) == brute(graph), "maximum matching oracle failure")
        checked += 1
    require(sum(b != -1 for b in maximum_matching([(0, 1), (0,)], 2)) == 2,
            "reassignment fixture failed")
    require(sum(b != -1 for b in maximum_matching([(0,), (0,)], 3)) == 1,
            "Hall deficiency fixture failed")
    one = summarize_requests([(0, [1, 2])], 20, 4)
    require(one["public_fill_record_reads_total"] == 2 and one["physical_queries_total"] == 6,
            "padding/dummy accounting fixture failed")
    return {"status": "PASS", "small_graphs_vs_exhaustive": checked,
            "hash_vectors": 36, "directory_dedup_geometries": 6}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, action="append", default=[])
    parser.add_argument("--manifest", type=Path, action="append", default=[])
    parser.add_argument("--probe-budgets", type=int, nargs="*", default=[64, 256, 512])
    parser.add_argument("--query-indices", type=int, nargs="+", help="default: all 400")
    parser.add_argument("--backend-source", type=Path)
    parser.add_argument("--core", type=int, help="default: first currently permitted core")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    affinity = None
    if hasattr(os, "sched_setaffinity"):
        allowed = os.sched_getaffinity(0)
        chosen = args.core if args.core is not None else min(allowed)
        require(chosen in allowed, "requested CPU core is not in allowed affinity")
        os.sched_setaffinity(0, {chosen})
        affinity = sorted(os.sched_getaffinity(0))
    elif args.core is not None:
        require(False, "--core requires OS affinity support")
    test = self_test()
    if args.self_test and not (args.study or args.manifest):
        print(json.dumps(test, sort_keys=True))
        return
    require(args.out is not None and (args.study or args.manifest), "need input and --out")
    require(not args.out.exists(), "refusing to overwrite existing output")
    start = time.time()
    cache = {}
    result = {"status": "RUNNING", "script_sha256": sha(__file__), "self_test": test,
        "affinity": affinity, "worker_threads": 1, "started_unix": start,
        "hash": {"name": "SplitMix64(x xor seed) mod w",
                 "seeds_hex": [hex(x) for x in SEEDS], "buckets_rule": "ceil(1.5 * public batch)"},
        "algorithm": "deterministic maximum bipartite matching with augmenting paths",
        "limitations": ["Feasibility only: not the legacy randomized 500-kick SmallRng placement.",
            "No empirical outcome establishes a 2^-40 or other cryptographic failure bound.",
            "No PIR execution, CE/encoder inference, remote mutation, or store export.",
            "Public logical geometry only; not measured InsPIRe communication/server time.",
            "Large packed/store contents are size-checked, not hashed or independently decoded."],
        "datasets": []}
    if args.backend_source:
        source = args.backend_source.read_text(encoding="utf-8")
        for constant in ("0x9E3779B97F4A7C15", "0xC2B2AE3D27D4EB4F", "0x165667B19E3779F9",
                         "0xBF58476D1CE4E5B9", "0x94D049BB133111EB"):
            require(constant in source, f"backend hash constant absent: {constant}")
        result["backend_source"] = small_file(args.backend_source)
    else:
        result["backend_source"] = {"basis": SOURCE_NAME,
                                    "remote_source_fingerprint_checked": False}
    for study in args.study:
        result["datasets"].append(audit_dataset(dataset_from_study(study, args.probe_budgets),
                                                args.query_indices, cache))
    for manifest in args.manifest:
        result["datasets"].append(audit_dataset(dataset_from_manifest(manifest),
                                                args.query_indices, cache))
    result["directories"] = {f"n{n}_w{w}": value for (n, w), value in sorted(cache.items())}
    failed = sum(a["infeasible_query_count"] for dataset in result["datasets"]
                 for a in dataset["probe_audits"])
    failed += sum(a["infeasible_query_count"] for dataset in result["datasets"]
                  for codec in dataset["codec_audits"] for a in codec["candidate_audits"])
    result.update({"status": "PASS" if failed == 0 else "INFEASIBLE_REQUESTS_OBSERVED",
                   "infeasible_query_stage_cases": failed, "finished_unix": time.time(),
                   "elapsed_s": time.time() - start})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive create: never replace an existing result, even if another runner won a race.
    with args.out.open("x", encoding="utf-8") as output:
        json.dump(result, output, indent=2, sort_keys=True)
        output.write("\n")
    print(json.dumps({"status": result["status"], "out": str(args.out.resolve()),
                      "datasets": len(result["datasets"]), "elapsed_s": result["elapsed_s"]}))


if __name__ == "__main__":
    main()
