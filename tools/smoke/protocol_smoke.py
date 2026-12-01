#!/usr/bin/env python3
"""Plaintext walk through the ENCORE protocol (Fig. 3 of the paper) on a small synthetic corpus, with the as-run code
of this repository wherever that code needs only Python and numpy.

Written for the artifact release; it is not part of any measured pipeline. Needs Python 3.10+ and numpy, runs in
seconds, and is deterministic: tools/smoke/protocol_smoke_output.txt is the output of our run (the sha256 it prints for
each as-run file is that of the file as checked out, so a checkout that converts line endings prints other hashes).

What runs as it ran. The functions below are taken unchanged from the as-run files named: the file is parsed and only
those definitions are executed, because several of these files import Unix-only modules (fcntl, resource) or GPU
libraries at the top and their main() reads the server's paths.
  capacity-constrained assignment  strict_cap of experiments/miracl/src/build.py, and the loop of main() of
                                   experiments/quality_three_seeds/src/three_seeds/prepare_seed.py that the six BEIR
                                   builds ran; both run on the same input and must give the same assignment
  centroid selection               route of experiments/pir_buckets_nq/src/client_lowbudget.py
  public PBC layout and placement  build_directory, plan_requests, assemble_payload, require of
                                   experiments/inspire_driver/src/run_inspire_nq_batch.py, over h3, vector_hashes and
                                   maximum_matching of experiments/placement_audit/src/pbc_layout_audit.py (imported)
  placement audit                  summarize_requests and self_test of pbc_layout_audit.py
  placement simulation             has_perfect_matching of experiments/placement_audit/src/pbc_delta_sim.py
  record codec                     encode15 of experiments/pir_cost_same_backend/src/warm_minimal.py, the Python twin
                                   of the driver's encode_record_15 that the harness uses to check every response
  bucket shape of InsPIRe          dim0_of of experiments/pir_cost_same_backend/src/shape_cpu.py
  text records, metrics            text_prefix and metrics of experiments/quality_three_seeds/src/three_seeds/score_seed.py
What is a stand-in, written here (marked STAND-IN in the output):
  Embed       synthetic unit vectors with entries +-1/8 in 64 dimensions, so that every inner product is exact
  k-means     4,096 documents taken as the centroids (the runs used FAISS k-means)
  Quant, Esti a 4-byte code of the signs of the first 32 dimensions; the estimate is their agreement (the runs used SAQ)
  PIR         the server returns in plaintext the record that each bucket query names (the runs used InsPIRe)
  Cross       the exact cosine over all 64 dimensions, read from the fetched text record (the runs used a cross-encoder)
  padding     a cluster record is a 4-byte member count, the member entries, and zero bytes up to the capacity: the
              layout of the cluster responses that experiments/pir_buckets_nq/src/client_lowbudget.py builds
So the test exercises the data flow of the protocol and the as-run assignment and placement code; it does not test the
cryptography, the quantizer or the models. It also checks that the as-run directory builder reproduces the public
layouts of the three NQ buckets measured for Tables 7 and S19 (bucket, size, dim0 and the sha256 of the record ids that their
plan files in experiments/pir_buckets_nq/results/lowbudget_costs record), and it exhibits the one path of the
protocol that no program of the repository implements: a batch that cannot be placed.

usage: python tools/smoke/protocol_smoke.py
"""
import ast
import hashlib
import importlib.util
import itertools
import json
import math
import random
import secrets
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
LOADED = []


def as_run(relpath, names, namespace):
    """Execute the top-level function definitions `names` of an as-run file, unchanged, in `namespace`."""
    path = ROOT / relpath
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    assert sorted(n.name for n in nodes) == sorted(names), (relpath, names)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), namespace)
    LOADED.append((relpath, ", ".join(names)))


def as_run_loop(relpath, function, target, namespace):
    """Execute, unchanged, the one loop `for <target> in ...` inside `function` of an as-run file, in `namespace`."""
    path = ROOT / relpath
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == function)
    loops = [n for n in ast.walk(fn) if isinstance(n, ast.For) and isinstance(n.target, ast.Name) and n.target.id == target]
    assert len(loops) == 1, (relpath, function, target, len(loops))
    exec(compile(ast.Module(body=loops, type_ignores=[]), str(path), "exec"), namespace)
    LOADED.append((relpath, f"the loop 'for {target} in ...' of {function}()"))


def import_file(relpath):
    path = ROOT / relpath
    spec = importlib.util.spec_from_file_location(path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    LOADED.append((relpath, "the whole module"))
    return mod


def answer(directory, store, local, width):
    """STAND-IN for BatchPIR.Answer and Recon of one bucket: the record at the queried position of the padded bucket
    (positions beyond the bucket's real records hold zero bytes, as the harness pads every bucket)."""
    return bytes(store[int(directory[local])]) if local < len(directory) else bytes(width)


def decode15(limbs, length):
    """Written here: the inverse of encode15 (15-bit little-endian limbs back to bytes)."""
    value = 0
    for i, limb in enumerate(limbs):
        value |= limb << (15 * i)
    return value.to_bytes((15 * len(limbs) + 7) // 8, "little")[:length]


def main():
    sys.stdout.reconfigure(newline="\n")
    say = print
    N, D, L, TOPICS = 16384, 64, 4096, 512
    P, R, K, NQ = 128, 32, 10, 16
    cap = math.ceil(1.5 * N / L)
    rng = np.random.RandomState(20261119)
    pick = random.Random(20261119)                     # draws the dummy positions (the runs used secrets.randbelow)

    pbc = import_file("experiments/placement_audit/src/pbc_layout_audit.py")
    ns = dict(np=np, math=math, secrets=secrets, h3=pbc.h3, vector_hashes=pbc.vector_hashes,
              maximum_matching=pbc.maximum_matching)
    as_run("experiments/inspire_driver/src/run_inspire_nq_batch.py", ["require", "build_directory", "plan_requests", "assemble_payload"], ns)
    as_run("experiments/miracl/src/build.py", ["strict_cap"], ns)
    as_run("experiments/pir_buckets_nq/src/client_lowbudget.py", ["route"], ns)
    as_run("experiments/pir_cost_same_backend/src/warm_minimal.py", ["encode15"], ns)
    as_run("experiments/pir_cost_same_backend/src/shape_cpu.py", ["dim0_of"], ns)
    as_run("experiments/quality_three_seeds/src/three_seeds/score_seed.py", ["text_prefix", "metrics"], ns)
    as_run("experiments/placement_audit/src/pbc_delta_sim.py", ["has_perfect_matching"], ns)

    say("ENCORE protocol smoke test: plaintext data flow of Fig. 3 on a synthetic corpus")
    say(f"N = {N:,} documents, {D} dimensions, L = {L:,} clusters, capacity c = ceil(1.5 N / L) = {cap}, "
        f"p = {P}, R = {R}, K = {K}, {NQ} queries")
    say("as-run code executed (sha256 of the file in this repository):")
    for relpath, what in LOADED:
        say(f"  {relpath}  [{hashlib.sha256((ROOT / relpath).read_bytes()).hexdigest()[:16]}]  {what}")

    # ------------------------------------------------------------------------------------------------ Setup
    say("SETUP")
    topics = rng.choice([-1.0, 1.0], size=(TOPICS, D))
    topic_of = rng.randint(0, TOPICS, size=N)
    signs = np.where(rng.random_sample((N, D)) < 0.15, -topics[topic_of], topics[topic_of])
    x = (signs / 8).astype(np.float32)
    assert np.array_equal(np.linalg.norm(x, axis=1), np.ones(N, dtype=np.float32))
    say("  Embed      STAND-IN: unit vectors with entries +-1/8 around 512 random topics")
    c_unit = x[np.sort(rng.choice(N, L, replace=False))]
    say(f"  k-means    STAND-IN: {L:,} documents taken as unit centroids")
    near = np.empty((N, 64), dtype=np.int32)
    for start in range(0, N, 2048):              # the 64 nearest centroids by cosine, ties to the lower index
        score = np.rint(x[start:start + 2048] @ c_unit.T * 64).astype(np.int64)
        key = (64 - score) * L + np.arange(L)
        part = np.argpartition(key, 63, axis=1)[:, :64]
        near[start:start + 2048] = np.take_along_axis(part, np.take_along_axis(key, part, 1).argsort(axis=1), 1)
    strict, fallbacks = ns["strict_cap"](x, c_unit, near, cap, perm_seed=0)
    loop = dict(np=np, b={"perm_seed": 0}, count=N, nt=near, occupancy=np.zeros(L, dtype=np.int64), capacity=cap,
                c_unit=c_unit, x=x, strict=np.empty(N, dtype=np.int32), fallbacks=0)
    as_run_loop("experiments/quality_three_seeds/src/three_seeds/prepare_seed.py", "main", "row", loop)
    say(f"  as-run loop of prepare_seed.py main(): {LOADED[-1][0]} "
        f"[{hashlib.sha256((ROOT / LOADED[-1][0]).read_bytes()).hexdigest()[:16]}]")
    same = np.array_equal(loop["strict"], strict) and loop["fallbacks"] == fallbacks
    assert same
    occupancy, nearest = np.bincount(strict, minlength=L), np.bincount(near[:, 0], minlength=L)
    assert occupancy.max() <= cap and occupancy.sum() == N
    say(f"  capacity-constrained assignment (as-run strict_cap and the prepare_seed.py loop, identical: {same}): "
        f"largest cluster {occupancy.max()} <= c = {cap}, {100 * np.mean(strict != near[:, 0]):.2f}% of the documents "
        f"leave their nearest centroid, {fallbacks} fallbacks; nearest-centroid assignment would need clusters of "
        f"{nearest.max()} ({nearest.max() / (N / L):.1f} times the mean)")
    entry = 8                                    # 4-byte document index + 4-byte code
    width1 = 4 + cap * entry
    codes = np.packbits(signs[:, :32] > 0, axis=1, bitorder="little")
    members = [np.flatnonzero(strict == c) for c in range(L)]
    cluster_records = []
    for c in range(L):
        body = b"".join(int(d).to_bytes(4, "little") + codes[d].tobytes() for d in members[c])
        cluster_records.append(len(members[c]).to_bytes(4, "little") + body + bytes(width1 - 4 - len(body)))
    assert {len(r) for r in cluster_records} == {width1}
    say(f"  Quant      STAND-IN: 4-byte sign code per document; padded cluster records of 4 + {cap} x {entry} = {width1} B")
    text_records = []
    for d in range(N):
        text = ns["text_prefix"](f"doc {d:05d} topic {topic_of[d]:03d} " + "".join("+" if v > 0 else "-" for v in signs[d]))
        text_records.append(text.encode("utf-8") + bytes(2048 - len(text.encode("utf-8"))))
    say(f"  documents  {N:,} text records of 2,048 B (as-run text_prefix, zero padded)")
    B1, B2 = (3 * P + 1) // 2, (3 * R + 1) // 2
    dirs1, dirs2 = ns["build_directory"](L, B1), ns["build_directory"](N, B2)
    cap1, cap2 = max(map(len, dirs1)), max(map(len, dirs2))
    for dirs, n, buckets in ((dirs1, L, B1), (dirs2, N, B2)):
        where = [set() for _ in range(n)]
        for bucket, ids in enumerate(dirs):
            for rid in ids:
                where[int(rid)].add(bucket)
        assert all(where[rid] == set(pbc.h3(rid, buckets)) for rid in range(n))
    say(f"  BatchPIR.Setup (as-run build_directory): stage 1 {B1} buckets = ceil(1.5 p), fullest {cap1} records; "
        f"stage 2 {B2} buckets = ceil(1.5 R), fullest {cap2} records; every record sits in each of its distinct hash buckets")
    for name, n, width, buckets in (("stage 1", cap1, width1, B1), ("stage 2", cap2, 2048, B2)):
        dim0, limbs = ns["dim0_of"](n, width), (8 * width + 14) // 15
        request, response = 294912 + 8 * dim0, -(-limbs // 2048) * 12288
        say(f"  InsPIRe shape of a {name} bucket by the driver's size rule (not measured): dim0 {dim0}, request "
            f"{request:,} B, response {response:,} B, {buckets * (request + response) / 2 ** 20:.2f} MiB per stage")
    fullest = max(range(B1), key=lambda bucket: len(dirs1[bucket]))
    sample = [cluster_records[int(rid)] for rid in dirs1[fullest]] + text_records[:64]
    limbs_ok = all(decode15(ns["encode15"](r), len(r)) == r and max(ns["encode15"](r)) < 2 ** 15 and
                   len(ns["encode15"](r)) == (8 * len(r) + 14) // 15 for r in sample)
    assert limbs_ok
    say(f"  record codec (as-run encode15): {len(sample)} records round-trip through 15-bit limbs < 65,535: {limbs_ok}")

    # ------------------------------------------------------------------------------------------------ searches
    say("SEARCHES")
    queries_src = rng.choice(N, NQ, replace=False)
    qsigns = np.where(rng.random_sample((NQ, D)) < 0.10, -signs[queries_src], signs[queries_src])
    queries = (qsigns / 8).astype(np.float32)
    exact = np.rint(queries @ x.T * 64).astype(np.int64)
    rows = {"ndcg": [], "ndcg_esti": [], "mrr": [], "crecall": [], "ann": []}
    requests1, requests2, dummies1, dummies2 = [], [], 0, 0
    for i in range(NQ):
        order = np.lexsort((np.arange(N), -exact[i]))
        dense10 = [int(d) for d in order[:10]]
        rels = {int(queries_src[i]): 2}
        rels.update({int(d): 1 for d in order[:4] if int(d) != int(queries_src[i])})
        # Stage 1: select p clusters, fetch their records by batch PIR, estimate, keep the top R
        req1 = [int(c) for c in ns["route"](c_unit, queries[i], P)]
        plan1 = ns["plan_requests"]([req1], dirs1, cap1, randbelow=pick.randrange)
        targets1 = [plan1["bucket_targets"][bucket][0] for bucket in range(B1)]
        payload1 = ns["assemble_payload"](req1, targets1, [answer(dirs1[bucket], cluster_records, t["local_record_id"], width1)
                                                           for bucket, t in enumerate(targets1)], width1)
        assert payload1 == b"".join(cluster_records[c] for c in req1)
        dummies1 += sum(t["requested_position"] is None for t in targets1)
        positive = qsigns[i, :32] > 0

        def esti(code):                          # STAND-IN for Esti: agreement of the 32 code signs, in [-1, 1]
            bits = np.unpackbits(np.frombuffer(code, np.uint8), bitorder="little").astype(bool)
            return (2 * int(np.sum(bits == positive)) - 32) / 32

        scored = []
        for k in range(P):
            record = payload1[k * width1:(k + 1) * width1]
            for e in range(int.from_bytes(record[:4], "little")):
                item = record[4 + e * entry:4 + (e + 1) * entry]
                scored.append((-esti(item[4:]), int.from_bytes(item[:4], "little")))
        candidates = [d for _, d in sorted(scored)[:R]]
        plain = sorted((-esti(codes[d].tobytes()), int(d)) for c in req1 for d in members[c])
        assert candidates == [d for _, d in plain[:R]]           # what the plaintext pipeline selects
        pool = dict(size=len(scored), qrels_recall=sum(int(strict[d]) in set(req1) for d in rels) / len(rels))
        # Stage 2: fetch the R candidates by batch PIR, score them with the reranker, output the top K
        plan2 = ns["plan_requests"]([candidates], dirs2, cap2, randbelow=pick.randrange)
        targets2 = [plan2["bucket_targets"][bucket][0] for bucket in range(B2)]
        payload2 = ns["assemble_payload"](candidates, targets2, [answer(dirs2[bucket], text_records, t["local_record_id"], 2048)
                                                                 for bucket, t in enumerate(targets2)], 2048)
        assert payload2 == b"".join(text_records[d] for d in candidates)
        dummies2 += sum(t["requested_position"] is None for t in targets2)
        score = {}
        for k, d in enumerate(candidates):
            text = payload2[k * 2048:(k + 1) * 2048].rstrip(b"\0").decode("utf-8")
            assert text.startswith(f"doc {d:05d} ")
            score[d] = int(sum((1 if ch == "+" else -1) * int(s) for ch, s in zip(text.rsplit(" ", 1)[1], qsigns[i])))
        ranked = sorted(candidates, key=lambda d: (-score[d], d))            # the final order of score_seed.py
        assert ranked[:K] == sorted(candidates, key=lambda d: (-int(exact[i, d]), d))[:K]
        m = ns["metrics"](rels, ranked, candidates, dense10, pool)
        rows["ndcg"].append(m["ndcg_at10"])
        rows["mrr"].append(m["mrr_at10"])
        rows["crecall"].append(m["qrels_candidate_recall"])
        rows["ann"].append(m["ann_recall_at10"])
        rows["ndcg_esti"].append(ns["metrics"](rels, candidates, candidates, dense10, pool)["ndcg_at10"])
        requests1.append((i, req1))
        requests2.append((i, candidates))
    say(f"  {NQ} searches: every stage-1 and stage-2 payload assembled from the bucket answers equals the requested "
        f"records in order; stage 1 selected the candidates the plaintext scan of the same clusters selects; the final "
        f"top {K} equals the plaintext reranking")
    say(f"  bucket queries per search: {B1} + {B2}, of which {dummies1 / NQ:.0f} + {dummies2 / NQ:.0f} dummies "
        f"(buckets that received no index)")
    say(f"  metrics (as-run metrics(), mean over the queries): nDCG@10 {100 * np.mean(rows['ndcg']):.2f} after the "
        f"reranker, {100 * np.mean(rows['ndcg_esti']):.2f} in estimator order; MRR@10 {100 * np.mean(rows['mrr']):.2f}; "
        f"Crecall@{R} {100 * np.mean(rows['crecall']):.2f}; ANN recall of the exhaustive top 10 among the {R} candidates "
        f"{100 * np.mean(rows['ann']):.2f}")
    audit1 = pbc.summarize_requests(requests1, L, P)
    audit2 = pbc.summarize_requests(requests2, N, R)
    say(f"  as-run placement audit (summarize_requests): stage 1 {audit1['infeasible_query_count']} infeasible of "
        f"{audit1['queries']}, {audit1['dummy_queries_total']} dummy of {audit1['physical_queries_total']} bucket queries; "
        f"stage 2 {audit2['infeasible_query_count']} infeasible, {audit2['dummy_queries_total']} dummy of "
        f"{audit2['physical_queries_total']}")
    test = pbc.self_test()
    say(f"  as-run self test of pbc_layout_audit.py: {test['status']}, {test['small_graphs_vs_exhaustive']} small graphs "
        f"against an exhaustive matching")

    # ------------------------------------------------------------------------------------------------ measured layouts
    say("THE PUBLIC LAYOUTS OF THE MEASURED NQ BUCKETS (Tables 7 and S19, experiments/pir_buckets_nq/results/lowbudget_costs)")
    for name in ("cluster_64", "cluster_128", "text_32"):
        plan = json.loads((ROOT / f"experiments/pir_buckets_nq/results/lowbudget_costs/{name}_PLAN.json").read_text())
        dirs = ns["build_directory"](4096 if plan["stage"] == "cluster" else 2681468, plan["buckets"])
        fullest = max(range(plan["buckets"]), key=lambda bucket: len(dirs[bucket]))
        ids = dirs[fullest]
        same = (fullest == plan["bucket"] and len(ids) == plan["records"] and ns["dim0_of"](len(ids), plan["width"]) == plan["dim0"]
                and hashlib.sha256(ids.tobytes()).hexdigest() == plan["directory_sha256"])
        assert same, name
        say(f"  {name}: as-run build_directory gives bucket {fullest} of {plan['buckets']} as the fullest, {len(ids):,} "
            f"records, dim0 {plan['dim0']}; bucket, size, dim0 and sha256 of its record ids equal the run's plan: {same}")

    # ------------------------------------------------------------------------------------------------ failed placement
    say("A BATCH THAT CANNOT BE PLACED")
    batch, buckets = 4, (3 * 4 + 1) // 2
    sets = {}
    for rid in range(N):
        sets.setdefault(frozenset(pbc.h3(rid, buckets)), []).append(rid)
    bad = next(sorted(r for s, rs in sets.items() if s <= set(three) for r in rs)[:batch]
               for three in itertools.combinations(range(buckets), 3)
               if sum(len(rs) for s, rs in sets.items() if s <= set(three)) >= batch)
    matched = pbc.maximum_matching([tuple(dict.fromkeys(pbc.h3(r, buckets))) for r in bad], buckets)
    audit = pbc.summarize_requests([(0, bad)], N, batch)
    simulated = ns["has_perfect_matching"]([pbc.h3(r, buckets) for r in bad], buckets)
    placed = sum(b >= 0 for b in matched)
    assert placed < batch and audit["infeasible_query_count"] == 1 and not simulated
    say(f"  records {bad}: their hash choices among {buckets} buckets cover at most three buckets, so maximum_matching "
        f"places {placed} of {batch}; summarize_requests reports {audit['infeasible_query_count']} infeasible query; "
        f"has_perfect_matching agrees (placeable: {simulated})")
    say("  plan_requests would stop here (require: 'PBC matching failed: stop without dropping targets'). The paper's "
        "protocol drops the unplaced index and still queries every bucket with dummies; no program of this repository "
        "implements that path")
    sim = random.Random(20260923)
    agree = failed = 0
    for _ in range(2000):
        choices = [(sim.randrange(15), sim.randrange(15), sim.randrange(15)) for _ in range(10)]
        a = ns["has_perfect_matching"](choices, 15)
        b = all(m >= 0 for m in pbc.maximum_matching([tuple(dict.fromkeys(c)) for c in choices], 15))
        agree, failed = agree + (a == b), failed + (not a)
    assert agree == 2000
    say(f"  2,000 random batches of 10 indices in 15 buckets: the two as-run matchings agree on all of them "
        f"({failed} cannot be placed)")
    say("PASS")


if __name__ == "__main__":
    main()
