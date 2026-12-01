"""Table 4 (tab:eval_swap): cost per search in MiB and server core-seconds on NQ, MS MARCO and MIRACL.

Written for the artifact release; it is not part of any measured pipeline.

No cell of this table is a measured search. Every cell is a sum of per-bucket measurements times public bucket counts:
    MiB    = sum over the PIR databases of the system of  queries x (request bytes + response bytes) / 2^20
    core-s = sum over the PIR databases of the system of  queries x on-CPU seconds of the server per bucket query
with one measured bucket per database (series A, 2026-11-19, experiments/pir_cost_same_backend; ten queries after one
warmup). Bucket queries per search:
    PACMANN  2,880 graph-record queries (144 buckets in each of 20 rounds) + 15 for the K = 10 document round
    PILLAR   one query per bucket of its four tree levels and of its embedding database + 15
    ENCORE   192 or 96 cluster buckets (p = 128 or 64) + 48 for the R = 32 document round
Tiptoe keeps its own scheme: its first stage is measured per search (mean of 20 queries after one warmup, one core),
and its row adds the same K = 10 document round on InsPIRe.

Repeats: the server time of the PACMANN graph-record bucket is the mean of three runs; every other bucket, and each
Tiptoe first stage, is a single run.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _cost_raw as raw  # noqa: E402

PAPER = "table_swap_cost.tex"


def systems(root, corpus):
    """(MiB, core-s) per search of the four rows on one corpus."""
    s = raw.swap_shapes(root, corpus)
    k10 = s["text10"]                                        # the K = 10 document round every baseline row pays
    tiptoe = raw.tiptoe_phase(root, corpus)
    pillar = [s[n] for n in raw.PILLAR_SHAPES]
    return {
        "Tiptoe": (tiptoe["mib"] + raw.mib(k10), tiptoe["hint"] + tiptoe["ranking"] + raw.core_s(k10)),
        "PACMANN": (raw.mib(s["pacmann192_step"]) + raw.mib(k10), raw.core_s(s["pacmann192_step"]) + raw.core_s(k10)),
        "PILLAR": (sum(map(raw.mib, pillar)) + raw.mib(k10), sum(map(raw.core_s, pillar)) + raw.core_s(k10)),
        "Ours": (raw.mib(s["ours_cluster"]) + raw.mib(s["ours_text32"]), raw.core_s(s["ours_cluster"]) + raw.core_s(s["ours_text32"])),
    }


def expected(root):
    cost = {ds: systems(root, ds) for ds in ("nq", "msmarco", "miracl")}
    rows = []
    for label, key in (("Tiptoe [henzinger2023private]", "Tiptoe"), ("PACMANN [zhou2025pacmann]", "PACMANN"),
                       ("PILLAR [nguyen2026pillar]", "PILLAR"), ("Ours SAQ2", "Ours")):
        rows.append((label, [v for ds in ("nq", "msmarco", "miracl") for v in cost[ds][key]]))
    return rows
