"""Supplementary table tab:supp_comm_all: communication per search on every workload, each system as designed
(PACMANN on Piano, Tiptoe on its own scheme, ENCORE on InsPIRe).

Written for the artifact release; it is not part of any measured pipeline.

Series C (2026-11-03, experiments/communication_as_designed). No cell is a measured search; each is a sum of
    online  query-dependent bytes        pre  bytes that can be prepared before the query        epoch  amortized hint streaming
built from these parts (all MiB per search):
    document round  one measured bucket of the corpus's own 2 KiB records: buckets x (request - key + response) online,
                    buckets x key pre; K = 10 -> 15 buckets (baseline rows), R = 32 -> 48 buckets (+ CE rows, ENCORE)
    ENCORE          cluster round (one measured bucket of random records of the padded width, p = 128 or 64) + R = 32 round
    Tiptoe          its online messages (online) and its hint-token messages (pre), mean of three runs
    PACMANN         released: online and amortized offline traffic of its cost report (mean of three runs; NQ one run);
                    adaptation: sub-queries issued by the corrected client x bytes per sub-query (online) and the
                    amortized offline traffic of the report (epoch), mean of three seeds
Message sizes were equal over the three measured queries of every bucket. The same function fills the NQ break-down
of table_baseline_traffic_new.py.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _cost_raw as raw  # noqa: E402

PAPER = "table_comm_all.tex"
CORPORA = ("nq", "hotpotqa", "msmarco", "fever", "climate-fever", "dbpedia", "wiki6m")
P = {"nq": 128, "hotpotqa": 128, "msmarco": 64, "fever": 128, "climate-fever": 64, "dbpedia": 128, "wiki6m": 64}   # selected p


def rows_of(root, corpus):
    """{row: dict(online, pre, epoch, total)} for one corpus; released rows are absent on Wiki6M (no released encoder for images)."""
    doc = raw.comm_round(raw.comm_shape(root, f"{corpus}_text_10"))        # K = 10 round of every baseline row
    ce = raw.comm_round(raw.comm_shape(root, f"{corpus}_text_32"))         # R = 32 round of a + CE row and of ENCORE
    rows = {}
    if corpus != "wiki6m":
        t, p = raw.tiptoe_messages(root, corpus, released=True), raw.pacmann_released(root, corpus)
        rows["Released Tiptoe"] = dict(online=t["online"] + doc["online"], pre=t["token"] + doc["pre"], epoch=0.0)
        rows["Released PACMANN"] = dict(online=p["online"] + doc["online"], pre=doc["pre"], epoch=p["epoch"])
    t = raw.tiptoe_messages(root, corpus, released=False)
    rows["Tiptoe"] = dict(online=t["online"] + doc["online"], pre=t["token"] + doc["pre"], epoch=0.0)
    rows["Tiptoe + CE"] = dict(online=t["online"] + ce["online"], pre=t["token"] + ce["pre"], epoch=0.0)
    for dim, label in ((192, "PACMANN PCA-192"), (768, "PACMANN 768")):
        p = raw.pacmann_adaptation(root, corpus, dim)
        rows[label] = dict(online=p["online"] + doc["online"], pre=doc["pre"], epoch=p["epoch"])
        rows[label + " + CE"] = dict(online=p["online"] + ce["online"], pre=ce["pre"], epoch=p["epoch"])
    for bits in (1, 2):
        cl = raw.comm_round(raw.comm_shape(root, f"{corpus}_cluster_saq{bits}_p{P[corpus]}"))
        rows[f"Ours SAQ{bits}"] = dict(online=cl["online"] + ce["online"], pre=cl["pre"] + ce["pre"], epoch=0.0)
    for r in rows.values():
        r["total"] = r["online"] + r["pre"] + r["epoch"]
    return rows


def expected(root):
    table = {ds: rows_of(root, ds) for ds in CORPORA}
    out = [("System", [None] * 6 + ["Wiki6M"])]        # header, no result (listed because the name holds a digit)
    for label, key in (("Tiptoe [henzinger2023private]", "Released Tiptoe"), ("PACMANN [zhou2025pacmann]", "Released PACMANN"),
                       ("[henzinger2023private]", "Tiptoe"), ("[henzinger2023private] + CE", "Tiptoe + CE"),
                       ("[zhou2025pacmann] PCA-192", "PACMANN PCA-192"), ("[zhou2025pacmann] PCA-192 + CE", "PACMANN PCA-192 + CE"),
                       ("[zhou2025pacmann] 768", "PACMANN 768"), ("[zhou2025pacmann] 768 + CE", "PACMANN 768 + CE"),
                       ("Ours SAQ1", "Ours SAQ1"), ("Ours SAQ2", "Ours SAQ2")):
        out.append((label, [table[ds][key]["total"] if key in table[ds] else None for ds in CORPORA]))   # None: printed n/a
    return out
