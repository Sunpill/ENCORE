"""Supplementary table tab:eval_comm: communication per search (MiB) and client storage (GiB) of each system as
designed, with PACMANN and PILLAR on Piano; adaptations with the cross-encoder; NQ, MS MARCO and MIRACL.

Written for the artifact release; it is not part of any measured pipeline.

Series C. No cell is a measured search and the PILLAR rows are a cost model, not a run:
    Tiptoe       its own first-stage messages + the K = 10 document round (released) or the R = 32 round (+ CE)
    PACMANN      released: online and amortized offline traffic of its cost report + K = 10 round;
                 + CE: sub-queries issued by the corrected client x bytes per sub-query + amortized offline traffic
                 + R = 32 round; GiB = client storage of the report (hints)
    PILLAR       Piano formulas below over the row counts of our re-implementation of its Tree configuration C3
                 (three builds, averaged): released = MiniLM counts, its batches of 128 lookups, + K = 10 round;
                 + CE = DenseOn PCA-192 counts, the PBC batching of ENCORE with one Piano instance per bucket,
                 + R = 32 round; GiB of both rows = hints + a 4-byte entry per document
    Ours         cluster round + R = 32 round; GiB = public metadata the client holds
The Piano formulas restate the as-run cost model (experiments/baselines_pillar/src/analysis/pl_costmodel.py and
pl_batch_whatif.py), which follows the Piano code PACMANN and PILLAR ship; `piano_check` shows that the same formulas
reproduce the storage and offline traffic that PACMANN's own cost reports print.

Cells that are not measurements of their own corpus:
    MIRACL "Ours SAQ1" MiB   the cluster round follows the size rule (request 294,912 + 8 dim0 bytes, response
                             ceil(limbs / 2048) x 12,288 bytes); no SAQ1 cluster bucket was measured on MIRACL
    Ours GiB                 NQ: file sizes of the centroids, the rotation and the document directory; MS MARCO and
                             MIRACL: the same with the centroid count L and the directory scaled by N / N_NQ
    Tiptoe GiB               printed as < 0.01; its client holds centroids and a projection only (no file size recorded)
"""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _cost_raw as raw  # noqa: E402

PAPER = "table_comm_select.tex"
MIB, GIB = 2 ** 20, 2 ** 30
CORPORA = ("nq", "msmarco", "miracl")
C3 = dict(B=16, r=128, qstar=8, W=400, s=8, ks=256)        # PILLAR Tree configuration C3 of its paper
DIM = 192


# ---------------------------------------------------------------------------------------------- Piano cost model
def round_up(x, k):
    return (x + k - 1) // k * k


def partition(n, entry, f, rounding):
    """One Piano instance over n rows of `entry` bytes: (hint bytes, bytes per sub-query, queries per epoch).
    ChunkSize = the power of two >= 2 sqrt(n); SetSize = ceil(n / ChunkSize) rounded up to 4; primary hints
    ceil(ln 2 (f + 1)) ChunkSize and backup hints SetSize x 3 floor(maxQ / SetSize), both rounded up to `rounding`;
    a primary hint is a 16-byte tag and one entry, a backup hint a tag and two entries; maxQ = floor(sqrt(n) ln n);
    a sub-query uploads SetSize 4-byte offsets and downloads one entry."""
    chunk = 1
    while chunk < int(2 * math.sqrt(n)):
        chunk *= 2
    setsize = round_up(math.ceil(n / chunk), 4)
    primary = round_up(math.ceil(math.log(2) * (f + 1)) * chunk, rounding)
    maxq = int(math.sqrt(n) * math.log(n))
    backup = setsize * round_up(3 * int(maxq / setsize), rounding)
    return primary * (16 + entry) + backup * (16 + 2 * entry), setsize * 4 + entry, maxq


def batch_piano(n, entry, batch, f, rounding, per_partition_sizes):
    """The batch PIR of both code bases: batch // 2 partitions, two sub-queries per partition per batch; the database
    is streamed again after maxQ // 2 batches. Returns (hint bytes, online bytes per batch, epoch bytes per batch)."""
    parts = max(batch // 2, 1)
    size = math.ceil(n / parts)
    parts = math.ceil(n / size)
    sizes = [size] * (parts - 1) + [n - size * (parts - 1)] if per_partition_sizes else [size] * parts
    stats = [partition(s, entry, f, rounding) for s in sizes]
    return sum(s[0] for s in stats), sum(2 * s[1] for s in stats), n * entry / (stats[0][2] // 2)


def piano_check(root):
    """The formulas with PACMANN's settings (f = 8, rounding 8, batch 32, partition sizes as they are) against the
    storage and the amortized offline traffic printed by PACMANN's cost reports: [(corpus, model, report), ...]."""
    out = []
    for ds in CORPORA:
        rep = raw.cost_report(root / raw.COMM / "results/inputs" / (
            "released_nq/pacmann_nq" if ds == "nq" else "miracl/released/pacmann_s1" if ds == "miracl" else f"pacmann_released/{ds}/pacmann_s1") / "cost_report.txt")
        storage, _, offline = batch_piano(raw.N_DOCS[ds], DIM * 4 + 32 * 4, 32, 8, 8, True)
        out.append((ds, (storage / MIB, int(offline) * 60 / 1024), (rep["storage_mb"], rep["offline_kb"])))
    return out


def tree_databases(root, corpus, encoder):
    """(rows, entry bytes, lookups per search) of the PIR databases of PILLAR Tree C3: one cuckoo table (two probes per
    lookup, load 0.5) per tree level, whose rows hold a term id, a node id and r one-byte child bounds (the leaf level:
    ceil(B / s) sub-block bounds), and the embedding database of ceil(N / s) rows of s vectors."""
    counts = raw.pillar_counts(root, corpus, encoder)
    builds = [v for v in counts["shapes"].values() if v["B"] == C3["B"] and v["r"] == C3["r"]]
    assert len(builds) == 3 and counts["N"] == raw.N_DOCS[corpus]
    levels = builds[0]["levels"]
    pairs = [sum(b["levels"][i]["pairs"] for b in builds) / 3 for i in range(len(levels))]       # mean of the three builds
    dbs = []
    for i, level in enumerate(levels):
        leaf = i == len(levels) - 1
        dbs.append((math.ceil(pairs[i] / 0.5), 8 + (math.ceil(C3["B"] / C3["s"]) if leaf else C3["r"]), 2 * C3["qstar"] * min(C3["W"], level["nodes"])))
    dbs.append((math.ceil(raw.N_DOCS[corpus] / C3["s"]), C3["s"] * DIM * 4, C3["ks"]))
    return dbs


def pillar_released(root, corpus):
    """PILLAR as released: every database in batches of 128 lookups (f = 20, rounding 30, equal partition sizes).
    Returns (online + epoch bytes per search, hint bytes)."""
    traffic = hints = 0.0
    for rows, entry, lookups in tree_databases(root, corpus, "minilm"):
        storage, online, epoch = batch_piano(rows, round_up(entry, 8), 128, 20, 30, False)
        batches = math.ceil(lookups / 128)
        traffic += batches * (online + epoch)
        hints += storage
    return traffic, hints


def pillar_pbc(root, corpus):
    """The adaptation: the lookups of each database batched as ENCORE batches them, (3 b + 1) // 2 buckets holding
    every row three times, one Piano instance per bucket, each bucket queried once per search; the epoch share of a
    database is its size times the fraction of a bucket's query budget that one search uses."""
    traffic = hints = 0.0
    for rows, entry, lookups in tree_databases(root, corpus, "denseon"):
        entry = round_up(entry, 8)
        buckets = (3 * lookups + 1) // 2
        storage, per_query, maxq = partition(math.ceil(3 * rows / buckets), entry, 20, 30)
        traffic += buckets * per_query + 3 * rows * entry / maxq
        hints += buckets * storage
    return traffic, hints


# ---------------------------------------------------------------------------------------------- the other parts
def document_rounds(root, corpus):
    """(K = 10 round, R = 32 round) in MiB per search. MIRACL was not in the 2026-11-03 run: its two rounds are the
    buckets measured on 2026-11-19 (experiments/pir_cost_same_backend), same measurement, same driver."""
    if corpus == "miracl":
        return raw.mib(raw.swap_shape(root, "miracl_text10")), raw.mib(raw.swap_shape(root, "miracl_ours_text32"))
    k10, r32 = (raw.comm_round(raw.comm_shape(root, f"{corpus}_text_{n}")) for n in (10, 32))
    return k10["online"] + k10["pre"], r32["online"] + r32["pre"]


def tiptoe_first_stage(root, corpus, released):
    if corpus == "miracl":                        # measured 2026-11-19, experiments/tiptoe_first_stage_cost
        return raw.tiptoe_phase(root, "miracl")["mib"]
    t = raw.tiptoe_messages(root, corpus, released)
    return t["online"] + t["token"]


def size_rule_round(rows, width, lookups):
    """MiB of a PBC round by the size rule checked on the measured shapes: request 294,912 + 8 dim0 bytes, response
    ceil(limbs / 2048) x 12,288 bytes, limbs = (8 width + 14) // 15, dim0 from the mean bucket load."""
    buckets = (3 * lookups + 1) // 2
    n = math.ceil(3 * rows / buckets)
    limbs = (8 * width + 14) // 15
    target = max(2048, min(n, math.isqrt(n * limbs - 1) + 1))
    dim0 = 1 << (target - 1).bit_length()
    return buckets * (294912 + 8 * dim0 + -(-limbs // 2048) * 12288) / MIB


def ours(root, corpus, bits):
    """MiB per search of ENCORE: cluster round + R = 32 round."""
    if corpus != "miracl":
        cl = raw.comm_round(raw.comm_shape(root, f"{corpus}_cluster_saq{bits}_p{128 if corpus == 'nq' else 64}"))
        return cl["online"] + cl["pre"] + document_rounds(root, corpus)[1]
    if bits == 2:                                 # measured 2026-11-19
        return raw.mib(raw.swap_shape(root, "miracl_ours_cluster")) + document_rounds(root, corpus)[1]
    build = raw.load(root / "experiments/miracl/results/builds/L16384/s1/BUILD.json")
    width = build["capacity"] * build["codecs"]["1"]["packed_record_bytes_with_ID"] + 4
    assert build["capacity"] * build["codecs"]["2"]["packed_record_bytes_with_ID"] + 4 == raw.swap_shape(root, "miracl_ours_cluster")["width"]
    return size_rule_round(build["L"], width, 128) + document_rounds(root, corpus)[1]        # not measured: size rule


def metadata_gib(root, corpus):
    """Public metadata of the ENCORE client: L centroids of 768 FP32 values, the 768 x 768 rotation and the document
    directory of the R = 32 round. Sizes on NQ from the files of the September rebuild; other corpora scale the
    centroid count with L and the directory with N (an assumption, not a measurement)."""
    rec = raw.load(root / "experiments/server_cpu_and_client_time/results/parallel_setup/step1/records/RECORDS.json")
    centroid = rec["public_client_state_bytes"]["centroids_pca_f32"] / 4096            # bytes per centroid on NQ (L = 4,096)
    rotation = rec["public_client_state_bytes"]["pca_basis_f32"]
    directory = rec["directory_text"]["bytes_u32"]
    cells = 16384 if corpus == "miracl" else 4096
    return (cells * centroid + rotation + directory * raw.N_DOCS[corpus] / raw.N_DOCS["nq"]) / GIB


def expected(root):
    cells = {ds: {} for ds in CORPORA}
    for ds in CORPORA:
        k10, r32 = document_rounds(root, ds)
        rel, ad = raw.pacmann_released(root, ds), raw.pacmann_adaptation(root, ds, DIM)
        traffic, hints = pillar_released(root, ds)
        pbc_traffic, pbc_hints = pillar_pbc(root, ds)
        c = cells[ds]
        c["Tiptoe"] = (tiptoe_first_stage(root, ds, True) + k10, "\\boldmath<0.01")
        c["PACMANN"] = (rel["online"] + rel["epoch"] + k10, rel["storage_gib"])
        c["PILLAR"] = (traffic / MIB + k10, (hints + 4 * raw.N_DOCS[ds]) / GIB)
        c["Tiptoe + CE"] = (tiptoe_first_stage(root, ds, False) + r32, "\\boldmath<0.01")
        c["PACMANN + CE"] = (ad["online"] + ad["epoch"] + r32, ad["storage_gib"])
        c["PILLAR + CE"] = (pbc_traffic / MIB + r32, (pbc_hints + 4 * raw.N_DOCS[ds]) / GIB)
        c["Ours SAQ1"] = (ours(root, ds, 1), metadata_gib(root, ds))
        c["Ours SAQ2"] = (ours(root, ds, 2), metadata_gib(root, ds))
    for ds, model, report in piano_check(root):
        assert abs(model[0] - report[0]) < 1e-3 and abs(model[1] - report[1]) < 1e-3, (ds, model, report)
    rows = []
    for label, key in (("Tiptoe [henzinger2023private]", "Tiptoe"), ("PACMANN [zhou2025pacmann]", "PACMANN"),
                       ("PILLAR+ [nguyen2026pillar]", "PILLAR"), ("[henzinger2023private] + CE", "Tiptoe + CE"),
                       ("[zhou2025pacmann] + CE", "PACMANN + CE"), ("[nguyen2026pillar] + CE", "PILLAR + CE"),
                       ("Ours SAQ1", "Ours SAQ1"), ("Ours SAQ2", "Ours SAQ2")):
        rows.append((label, [v for ds in CORPORA for v in cells[ds][key]]))
    return rows
