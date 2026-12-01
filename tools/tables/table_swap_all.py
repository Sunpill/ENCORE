"""Supplementary table tab:supp_swap_all: cost per search on the PIR of ENCORE for the seven text corpora, adaptations
without the cross-encoder, with multiples of ENCORE in parentheses.

Written for the artifact release; it is not part of any measured pipeline.

Same arithmetic as table_swap_cost.py (series A): per-bucket measurements times public bucket counts, a baseline row
with the K = 10 document round, ENCORE with its R = 32 round. The multiple is the unrounded system value divided by
the unrounded ENCORE value. Only the PACMANN graph-record bucket is a mean of three runs.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _cost_raw as raw  # noqa: E402

PAPER = "table_swap_all.tex"
NAMES = {"nq": "NQ", "hotpotqa": "HotpotQA", "msmarco": "MS MARCO", "fever": "FEVER", "climate-fever": "Climate-FEVER",
         "dbpedia": "DBpedia", "miracl": "MIRACL"}


def per_search(root, corpus):
    """{system: (MiB, server core-s)} for PACMANN and PILLAR without the cross-encoder and for ENCORE SAQ2."""
    s = raw.swap_shapes(root, corpus)
    k10, pillar = s["text10"], [s[n] for n in raw.PILLAR_SHAPES]
    return {
        "PACMANN": (raw.mib(s["pacmann192_step"]) + raw.mib(k10), raw.core_s(s["pacmann192_step"]) + raw.core_s(k10)),
        "PILLAR": (sum(map(raw.mib, pillar)) + raw.mib(k10), sum(map(raw.core_s, pillar)) + raw.core_s(k10)),
        "Ours": (raw.mib(s["ours_cluster"]) + raw.mib(s["ours_text32"]), raw.core_s(s["ours_cluster"]) + raw.core_s(s["ours_text32"])),
    }


def expected(root):
    rows = [(0, ["PACMANN [zhou2025pacmann]", None, "PILLAR [nguyen2026pillar]", None, "Ours SAQ2", None])]   # header, no result
    for ds in raw.TEXT7:
        c = per_search(root, ds)
        ours_mib, ours_srv = c["Ours"]
        cells = []
        for system in ("PACMANN", "PILLAR"):
            m, s = c[system]
            cells += [f"{m:.2f} ({m / ours_mib:.1f})", f"{s:.1f} ({s / ours_srv:.1f})"]      # printed as "value (multiple)"
        rows.append((NAMES[ds], cells + [ours_mib, ours_srv]))
    return rows
