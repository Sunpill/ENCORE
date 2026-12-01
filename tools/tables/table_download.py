"""Table 8 (tab:eval_download): searches after which one download of the 2-bit index costs less than a private
first stage, on NQ and MS MARCO.

Written for the artifact release; it is not part of any measured pipeline.

    index (header)   N x 244 B: the SAQ2 records with their document identifiers, as the index-download scan packed
                     them (experiments/index_download_and_scaling/results/index_download/<corpus>/INDEX_SCAN.json,
                     packed_bytes, the same in its three runs); GiB = bytes / 2^30
    MiB/search       communication of the first stage alone, per search, measured message sizes x bucket counts:
                     PACMANN 2,880 graph-record bucket queries and PILLAR its five databases (series A,
                     experiments/pir_cost_same_backend), ENCORE its cluster round (series A), Tiptoe its own token and
                     online messages (experiments/tiptoe_first_stage_cost), ENCORE at N/L = 540 the measured MS MARCO
                     shape L = 16,384, p = 256 (experiments/index_download_and_scaling/results/lsweep_msmarco)
    Searches         index MiB / first-stage MiB, plain division of the unrounded values

Rounding convention of two cells. The paper prints the first stage of Tiptoe on NQ and of PILLAR on MS MARCO as the
difference of two numbers it rounded first: the per-search total of Table 4 minus the K = 10 document round. This
module computes those two cells the same way, round(total, 2) - round(K = 10 round, 2):
    Tiptoe, NQ           48.93 - 8.14 = 40.79; the unrounded first stage is 40.7844 MiB, which prints as 40.78
    PILLAR, MS MARCO     6,338.24 - 11.89 = 6,326.35; the unrounded first stage is 6,326.34375 MiB (6,326.34)
The break-even cells use the unrounded values; neither difference changes a printed break-even. Both cells are listed
in tools/conventions.json, and the checker prints them with their unrounded values.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _cost_raw as raw  # noqa: E402

PAPER = "table_download.tex"
GIB = 2 ** 30
SCAN = "experiments/index_download_and_scaling/results"


def index_mib(root, corpus):
    scan = raw.load(root / SCAN / "index_download" / corpus / "INDEX_SCAN.json")
    runs = list(scan["runs"].values())
    assert len(runs) == 3 and all(r["record_bytes_with_id"] == 244 and r["packed_bytes"] == r["N"] * 244 for r in runs)
    return sum(r["packed_bytes"] for r in runs) / 3 / raw.MIB


def first_stages(root, corpus):
    """Unrounded first-stage MiB per search, and the two printed differences of rounded numbers."""
    s = raw.swap_shapes(root, corpus)
    k10 = raw.mib(s["text10"])
    tiptoe = raw.tiptoe_phase(root, corpus)["mib"]
    pillar = sum(raw.mib(s[n]) for n in raw.PILLAR_SHAPES)
    exact = dict(Tiptoe=tiptoe, PACMANN=raw.mib(s["pacmann192_step"]), PILLAR=pillar, ENCORE=raw.mib(s["ours_cluster"]))
    printed = dict(exact)
    printed["Tiptoe"] = round(tiptoe + k10, 2) - round(k10, 2)      # Table 4 cell minus the K = 10 round, both rounded
    printed["PILLAR"] = round(pillar + k10, 2) - round(k10, 2)
    return exact, printed


def fixed_cluster_size_shape(root):
    """Stage 1 MiB per search of ENCORE with N/L = 540 (MS MARCO at L = 16,384), p = 256: 384 buckets, measured shape."""
    d = root / SCAN / "lsweep_msmarco/shapes/msmarco_L16384_saq2_p256"
    v, plan = raw.load(d / "VERIFIED.json"), raw.load(d.parent / "msmarco_L16384_saq2_p256_PLAN.json")
    assert v["status"] == "PASS"
    sizes = {(t["request_bytes"], t["response_bytes"]) for t in v["trials"] if not t["warmup"]}
    assert len(sizes) == 1
    request, response = sizes.pop()
    return plan["buckets"] * (request + response) / raw.MIB


def expected(root):
    idx = {ds: index_mib(root, ds) for ds in ("nq", "msmarco")}
    stage = {ds: first_stages(root, ds) for ds in ("nq", "msmarco")}
    rows = [(0, [f"NQ (index {idx['nq'] * raw.MIB / GIB:.2f}GiB)", None, f"MS MARCO ({idx['msmarco'] * raw.MIB / GIB:.2f}GiB)", None])]
    for label, key in (("Tiptoe [henzinger2023private]", "Tiptoe"), ("PACMANN [zhou2025pacmann]", "PACMANN"),
                       ("PILLAR [nguyen2026pillar]", "PILLAR"), ("ENCORE, L=4096", "ENCORE")):
        cells = []
        for ds in ("nq", "msmarco"):
            exact, printed = stage[ds]
            cells += [printed[key], idx[ds] / exact[key]]
        rows.append((label, cells))
    fixed = fixed_cluster_size_shape(root)
    rows.append(("ENCORE, N/L=540, p=256", [None, None, fixed, idx["msmarco"] / fixed]))
    return rows
