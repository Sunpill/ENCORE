"""Supplementary table tab:supp_768 (table_baselines_768.tex): PACMANN and PILLAR at 768 dimensions (our embeddings
without the PCA-192 transform), with and without the cross-encoder, the two ENCORE rows, and the NQ cost columns.

Written for the artifact release; it is not part of any measured pipeline.

Columns covered here: the six text corpora (NQ, HotpotQA, MS MARCO, FEVER, Climate-FEVER, DBpedia; nDCG@10 and Crecall@32)
and the last two columns (NQ MiB per search, client GiB). The Wiki6M column is covered by
table_baselines_768_crossmodal.py and is None here.

Quality cells: mean over three runs of (100 x mean over the 400 queries), as in table_baselines_new.py.
  PACMANN 768        walk seeds 1, 2, 3 through the corrected Piano client (requests issued in full, the Piano client
                     loses 0.07-0.72% of them, see claims/baselines_text.py); these rows were not rerun with every
                     record delivered. NQ: experiments/baselines_pacmann/results/baseline_x3_0927/quality/ARMS.json (arms
                     p768_s1..3); MS MARCO: results/msmarco_baselines_1103/quality/ARMS.json; the other four:
                     results/beir4_baselines_1103/<corpus>/quality/ARMS.json (arms pac768_s1..3).
  PILLAR 768         our re-implementation of Tree C3 over the 768-dimensional DenseOn vectors, the clustered orders of
                     the three ENCORE builds: experiments/baselines_pillar/results/pillar_cmp_1104/results/<corpus>_PILLAR_QUALITY.json.
  Ours SAQ1, SAQ2    repeated from table_baselines_new.tex.

Cost cells (NQ). No cell is a measured search; each is arithmetic over measured parts, "as designed" on Piano:
  PACMANN 768        MiB = sub-queries the corrected client issues per search (diag.json: sum of the err_* counters / 400)
                           x bytes per sub-query (report online KB x 1024 / 1920 = 3,856)
                           + amortized hint streaming (report "Offline Communication Cost Per Q", KB / 1024)
                           + the K = 10 document round (own row) or the R = 32 round (+ CE row) on InsPIRe;
                     GiB = client hint storage of the report ("Storage (MB)" / 1024). Mean of the three runs.
  PILLAR 768         the Piano cost model of experiments/baselines_pillar/src/analysis/pl_batch_whatif.py, mode (C): the
                     lookups of each database of Tree C3 batched with ENCORE's PBC, (3b + 1) // 2 buckets holding every row
                     three times, one Piano instance per bucket, each bucket queried once per search, over the row counts
                     of our re-implementation (COST_COUNTS.json, three builds averaged), embedding rows of 8 x 768 x 4 B;
                     MiB = online + epoch share + document round; GiB = hints + a 4-byte entry per document.
  Ours               cluster round + R = 32 round (measured message shapes); GiB = public metadata (centroids, rotation,
                     document directory), the formula of table_comm_select.py.
The document rounds and the ENCORE shapes come from experiments/communication_as_designed (series C of _cost_raw.py).
"""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _baselines_raw as raw  # noqa: E402
import _cost_raw as cost  # noqa: E402

PAPER = "table_baselines_768.tex"
CORPORA = ("nq", "hotpotqa", "msmarco", "fever", "climate-fever", "dbpedia")     # column order of this table
WIKI = [None, None]                                                              # Wiki6M: other module
MIB, GIB = 2 ** 20, 2 ** 30
C3 = dict(B=16, r=128, qstar=8, W=400, s=8, ks=256)      # PILLAR Tree C3 (its paper, Table 3), as in pl_run.py / pl_costmodel.py
DIM = 768
N_NQ = 2681468


# ---------------------------------------------------------------------------------------------- Piano formulas
def round_up(x, k):
    return (x + k - 1) // k * k


def piano_partition(n, entry, f, rounding):
    """One Piano instance over n rows of `entry` bytes, as pl_costmodel.partition states it from the Piano code that
    PACMANN and PILLAR ship: (hint bytes, bytes per sub-query, queries per epoch)."""
    chunk = 1
    while chunk < int(2 * math.sqrt(n)):
        chunk *= 2
    setsize = round_up(math.ceil(n / chunk), 4)
    primary = round_up(math.ceil(math.log(2) * (f + 1)) * chunk, rounding)
    maxq = int(math.sqrt(n) * math.log(n))
    backup = setsize * round_up(3 * int(maxq / setsize), rounding)
    return primary * (16 + entry) + backup * (16 + 2 * entry), setsize * 4 + entry, maxq


def pacmann_report_check(report):
    """The same formulas with PACMANN's own settings (batch 32 -> 16 partitions with their own sizes, f = 8, rounding 8)
    must give the storage and the amortized offline traffic that PACMANN's cost report of the 768-dimensional NQ run
    prints; this ties the formulas used for PILLAR below to a measured file."""
    n, entry = N_NQ, DIM * 4 + 32 * 4
    size = math.ceil(n / 16)
    sizes = [size] * 15 + [n - 15 * size]
    stats = [piano_partition(s, entry, 8, 8) for s in sizes]
    storage = sum(s[0] for s in stats)
    offline_per_batch = n * entry / (stats[0][2] // 2)
    assert abs(storage / MIB - report["storage_mb"]) < 1e-3, (storage / MIB, report["storage_mb"])
    assert abs(int(offline_per_batch) * 60 / 1024 - report["offline_kb"]) < 1e-3       # 60 batches (20 steps x 3) per search


def pillar_tree_databases(root):
    """(rows, entry bytes, lookups per search) of the PIR databases of PILLAR Tree C3 on NQ at 768 dimensions: one cuckoo
    table (two probes per lookup, load 0.5) per tree level, a row = term id, node id and r one-byte child bounds (leaf
    level: ceil(B / s) sub-block bounds), and the embedding database of ceil(N / s) rows of s vectors of 768 floats."""
    counts = cost.pillar_counts(root, "nq", "denseon")
    builds = [v for v in counts["shapes"].values() if v["B"] == C3["B"] and v["r"] == C3["r"]]
    assert len(builds) == 3 and counts["N"] == N_NQ
    levels = builds[0]["levels"]
    pairs = [sum(b["levels"][i]["pairs"] for b in builds) / 3 for i in range(len(levels))]
    dbs = []
    for i, level in enumerate(levels):
        leaf = i == len(levels) - 1
        dbs.append((math.ceil(pairs[i] / 0.5), 8 + (math.ceil(C3["B"] / C3["s"]) if leaf else C3["r"]),
                    2 * C3["qstar"] * min(C3["W"], level["nodes"])))
    dbs.append((math.ceil(N_NQ / C3["s"]), C3["s"] * DIM * 4, C3["ks"]))
    return dbs


def pillar_768_pbc(root):
    """Mode (C) of pl_batch_whatif.py: (online + epoch bytes per search, hint bytes)."""
    traffic = hints = 0.0
    for rows, entry, lookups in pillar_tree_databases(root):
        entry = round_up(entry, 8)
        buckets = (3 * lookups + 1) // 2
        storage, per_query, maxq = piano_partition(math.ceil(3 * rows / buckets), entry, 20, 30)
        traffic += buckets * per_query + 3 * rows * entry / maxq
        hints += buckets * storage
    return traffic, hints


# ---------------------------------------------------------------------------------------------- the other cost parts
def document_round(root, k):
    r = cost.comm_round(cost.comm_shape(root, f"nq_text_{k}"))
    return r["online"] + r["pre"]


def pacmann_768_cost(root):
    """(MiB own row, MiB + CE row, GiB), means of the three corrected-client runs on NQ."""
    runs = [root / raw.PACMANN / "results/baseline_x3_0927/pacmann/runs" / f"pac768_s{s}_a1" for s in (1, 2, 3)]
    for d in runs:
        pacmann_report_check(raw.cost_report(d / "cost_report.txt"))
    parts = [cost.pacmann_run(d, 400) for d in runs]          # online = issued sub-queries x bytes; epoch = offline KB / 1024
    first = raw.mean3(p["online"] + p["epoch"] for p in parts)
    return first + document_round(root, 10), first + document_round(root, 32), raw.mean3(p["storage_gib"] for p in parts)


def ours_cost(root, bits):
    cl = cost.comm_round(cost.comm_shape(root, f"nq_cluster_saq{bits}_p128"))
    return cl["online"] + cl["pre"] + document_round(root, 32)


def ours_metadata_gib(root):
    """Centroids (L = 4,096 x 768 FP32), the 768 x 768 rotation and the document directory of the R = 32 round, as the
    files of the NQ client measured them (experiments/server_cpu_and_client_time)."""
    rec = cost.load(root / "experiments/server_cpu_and_client_time/results/parallel_setup/step1/records/RECORDS.json")
    b = rec["public_client_state_bytes"]
    return (b["centroids_pca_f32"] + b["pca_basis_f32"] + rec["directory_text"]["bytes_u32"]) / GIB


# ---------------------------------------------------------------------------------------------- rows
def quality(runs_of, keys):
    out = []
    for corpus in CORPORA:
        runs = runs_of(corpus)
        out += [None if k is None else raw.mean3(r[k] for r in runs) for k in keys]
    return out + WIKI


def expected(root):
    own, ce = ("ndcg", "crec"), ("ce", None)
    pac_own, pac_ce, pac_gib = pacmann_768_cost(root)
    pillar_traffic, pillar_hints = pillar_768_pbc(root)
    pillar_gib = (pillar_hints + 4 * N_NQ) / GIB
    meta = ours_metadata_gib(root)
    return [
        ("[zhou2025pacmann] 768", quality(lambda c: raw.pacmann_piano(root, c, 768), own) + [pac_own, pac_gib]),
        ("[zhou2025pacmann] 768 + CE", quality(lambda c: raw.pacmann_piano(root, c, 768), ce) + [pac_ce, None]),
        ("[nguyen2026pillar] 768", quality(lambda c: raw.pillar_runs(root, c, "denseon768"), own)
         + [pillar_traffic / MIB + document_round(root, 10), pillar_gib]),
        ("[nguyen2026pillar] 768 + CE", quality(lambda c: raw.pillar_runs(root, c, "denseon768"), ce)
         + [pillar_traffic / MIB + document_round(root, 32), None]),
        ("Ours SAQ1", quality(lambda c: raw.encore_runs(root, c, 1), ("ce", "crec")) + [ours_cost(root, 1), meta]),
        ("Ours SAQ2", quality(lambda c: raw.encore_runs(root, c, 2), ("ce", "crec")) + [ours_cost(root, 2), meta]),
    ]
