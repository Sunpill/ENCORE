"""Numbers stated in the running text about the text baselines (Tiptoe, PACMANN, PILLAR): their retrieval quality, its
share of exhaustive search, the gains of our adaptations over the released configurations, the gaps to ENCORE with
and without the cross-encoder, PACMANN's record delivery (released batching, corrected Piano client, every record
delivered), the PILLAR Bin comparison, Tiptoe's oracle check, the released encoders' MRR, and the MIRACL corpus size.

Written for the artifact release; it is not part of any measured pipeline.

Locations: abstract (0_abstact.tex), introduction (1.intro_revised_by_HS.tex), Section 4 (4.previous_work.tex),
Sections 6.1 and 6.3 (6.eval_new.tex), conclusion (8.conclusion.tex), supplement C.4 and C.7 (supp_eval_new.tex).
Cost numbers (MiB, core-seconds, GiB of hints, bucket counts) are in the cost module, ENCORE-only numbers in quality.py.

Conventions.
  * Quality cells are those of Table 3 and Table S12, recomputed by tools/tables/table_baselines_new*.py and
    table_baselines_768*.py (three-run means of per-query means). The two cross-modal columns come from the
    cross-modal module of the same table.
  * Every difference of two quality numbers is the difference of the two printed (rounded to two decimals) cells,
    as the paper computes it; for these the unrounded difference can differ by 0.01 (Tiptoe vs ENCORE on AToMiC:
    8.33 unrounded, PILLAR vs ENCORE on HotpotQA: 10.78, on DBpedia: -1.70; the printed cells give 8.34, 10.77, 1.71).
  * A share of exhaustive search is a ratio of unrounded three-run means.
"""
import json
import re
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tables"))
import _baselines_raw as raw  # noqa: E402
import table_baselines_768 as t768  # noqa: E402
import table_baselines_768_crossmodal as t768x  # noqa: E402
import table_baselines_new as t3  # noqa: E402
import table_baselines_new_crossmodal as t3x  # noqa: E402

WORKLOADS = ("nq", "dbpedia", "hotpotqa", "fever", "climate-fever", "msmarco", "miracl", "wiki6m", "atomic")  # Table 3 order
TEXT = WORKLOADS[:7]
BEIR = WORKLOADS[:6]
NAME = dict(raw.NAME, wiki6m="Wiki6M", atomic="AToMiC")
SYSTEMS = ("tiptoe", "pacmann", "pillar")
REL = {"tiptoe": "Tiptoe [henzinger2023private]", "pacmann": "PACMANN [zhou2025pacmann]", "pillar": "PILLAR+ [nguyen2026pillar]"}
AD = {"tiptoe": "[henzinger2023private]", "pacmann": "[zhou2025pacmann]", "pillar": "[nguyen2026pillar]"}
CE = {s: AD[s] + " + CE" for s in SYSTEMS}
T3_SRC = ["tools/tables/table_baselines_new.py", "tools/tables/table_baselines_new_crossmodal.py"]
T768_SRC = ["tools/tables/table_baselines_768.py", "tools/tables/table_baselines_768_crossmodal.py"]
P = raw.PACMANN
T = raw.TIPTOE


def r2(x):
    """The cell as printed (two decimals)."""
    return float(f"{x:.2f}")


def merged(modules, root, width, order):
    """{row label: {workload: (nDCG cell, Crecall cell)}} of one paper table from all its modules (None = empty)."""
    rows = {}
    for mod in modules:
        for label, values in mod.expected(root):
            if not isinstance(label, str):
                continue
            cur = rows.setdefault(label, [None] * width)
            for i, v in enumerate(values):
                if cur[i] is None and isinstance(v, (int, float)):
                    cur[i] = float(v)
    return {label: {w: (v[2 * i], v[2 * i + 1]) for i, w in enumerate(order)} for label, v in rows.items()}


def ndcg(table, label, w):
    return table[label][w][0]


def crec(table, label, w):
    """Crecall@32 of a row; a + CE row shares the Crecall of the row above it."""
    return table[label.replace(" + CE", "")][w][1]


def span(values):
    values = list(values)
    return [min(values), max(values)]


def per(values, fmt="{:.2f}"):
    return ", ".join(f"{NAME[w]} " + fmt.format(v) for w, v in values.items())


def diag_loss(path):
    """Share of the issued sub-queries for which the Piano client returned no correct record (diag.json of the
    corrected client: every error class of the sub-PIR query except err_none, over the real queries issued)."""
    d = raw.load(path)
    assert d["out_missing"] == 0 and d["real_issued"] == d["requested_slots"]
    lost = sum(v for k, v in d.items() if k.startswith("err_") and k != "err_none")
    return 100 * lost / d["real_issued"], d


def command_flag(cmd, flag):
    return cmd[cmd.index(flag) + 1]


def claims(root):
    out = []

    def add(cid, where, text, printed, computed, kind, source, note=""):
        out.append(dict(id=cid, where=where, text=text, printed=printed, computed=computed, kind=kind, source=source, note=note))

    T3 = merged((t3, t3x), root, 18, WORKLOADS)
    S12 = merged((t768, t768x), root, 16, ("nq", "hotpotqa", "msmarco", "fever", "climate-fever", "dbpedia", "wiki6m", "mib"))
    S2, S1 = "Ours SAQ2", "Ours SAQ1"
    exh = {w: raw.exhaustive_ndcg(root, w) for w in TEXT}
    exh_src = [raw.QUALITY + "/results/cells/<corpus>/<corpus>__<build>__core.json (exhaustive_fp32_whole_corpus)",
               raw.MIRACL + "/results/L16384.json (summary.dev.exhaustive_fp32)"]

    # ---------------------------------------------------------------- share of exhaustive search (abstract, intro)
    share = {s: {w: 100 * ndcg(T3, AD[s], w) / exh[w] for w in TEXT} for s in SYSTEMS}
    add("abs-share-of-exhaustive", "Abstract; Section 1",
        "with the same encoder, Tiptoe, PACMANN and PILLAR reach only 30--47%, 54--77% and 73--91% of the nDCG@10 of "
        "non-private exhaustive search on seven text corpora",
        ["30", "47", "54", "77", "73", "91"], span(share["tiptoe"].values()) + span(share["pacmann"].values()) + span(share["pillar"].values()),
        "derived", T3_SRC + exh_src,
        "adaptation rows without the cross-encoder (Table 3) / exhaustive FP32 search with DenseOn (Table 2), unrounded "
        "three-run means; Tiptoe " + per(share["tiptoe"], "{:.1f}") + "; PACMANN " + per(share["pacmann"], "{:.1f}")
        + "; PILLAR " + per(share["pillar"], "{:.1f}"))
    add("sec1-pillar-loss", "Section 1", "PILLAR ... resulting in a 9--27% loss in nDCG@10 against the same reference",
        ["9", "27"], [100 - max(share["pillar"].values()), 100 - min(share["pillar"].values())], "derived", T3_SRC + exh_src,
        "100 minus the shares of the row above (FEVER and HotpotQA)")

    # ---------------------------------------------------------------- NQ with the cross-encoder (intro)
    add("sec1-nq-baselines-ce", "Section 1",
        "When the same cross-encoder reranks each protocol's top 32 on NQ, Tiptoe, PACMANN and PILLAR reach 31.39, 54.21 "
        "and 56.38 nDCG@10 ...; their 32 candidates hold 40.31, 73.08 and 76.60% of the judged-relevant documents",
        ["31.39", "54.21", "56.38", "40.31", "73.08", "76.60"],
        [ndcg(T3, CE[s], "nq") for s in SYSTEMS] + [crec(T3, AD[s], "nq") for s in SYSTEMS], "measured", T3_SRC,
        "Table 3, NQ; ENCORE's 61.24 and 84.04 in the same sentence are in quality.py (sec1-nq-ndcg-crecall)")

    # ---------------------------------------------------------------- best on eight of nine, margins (abstract, 1.1, 6.3, 8)
    base_rows = [REL[s] for s in SYSTEMS] + [AD[s] for s in SYSTEMS] + [CE[s] for s in SYSTEMS]

    def best_baseline(w):
        return max((ndcg(T3, l, w), l) for l in base_rows if ndcg(T3, l, w) is not None)
    lead = {w: r2(ndcg(T3, S2, w)) - r2(best_baseline(w)[0]) for w in WORKLOADS}
    wins = [w for w in WORKLOADS if lead[w] > 0]
    add("abs-best-on-eight-of-nine", "Abstract; Section 1.1; Section 6.3; Section 8",
        "ENCORE [with SAQ2] has the highest nDCG@10 on eight of the nine workloads", [8, 9], [len(wins), len(WORKLOADS)],
        "derived", T3_SRC, "against every baseline row of Table 3 (released, adaptation, adaptation + CE); the exception is "
        + ", ".join(NAME[w] for w in WORKLOADS if w not in wins))
    add("sec6.3-margin-best-baseline", "Section 6.3",
        "by 0.52 to 10.77 points over the best baseline row. On DBpedia, PILLAR with the same cross-encoder scores 1.71 points higher",
        ["0.52", "10.77", "1.71"], span([lead[w] for w in wins]) + [-lead["dbpedia"]], "derived", T3_SRC,
        "difference of printed cells, ENCORE SAQ2 minus the best baseline row per workload: " + per(lead))

    # ---------------------------------------------------------------- gaps with the cross-encoder (1.1, 6.3, 8)
    gap = {s: {w: r2(ndcg(T3, S2, w)) - r2(ndcg(T3, CE[s], w)) for w in WORKLOADS if ndcg(T3, CE[s], w) is not None} for s in SYSTEMS}
    for s, printed in (("tiptoe", ["8.34", "50.64"]), ("pacmann", ["3.68", "26.83"])):
        add(f"sec6.3-ce-gap-{s}", "Section 1.1; Section 6.3 (twice); Section 8",
            f"Even with the same cross-encoder, {'Tiptoe' if s == 'tiptoe' else 'PACMANN'} stays {printed[0]}--{printed[1]} points below ENCORE on every workload",
            printed + [len(gap[s])], span(gap[s].values()) + [sum(v > 0 for v in gap[s].values())], "derived", T3_SRC,
            "ENCORE SAQ2 minus the + CE row, difference of printed cells, all nine workloads (last number: workloads below): " + per(gap[s]))
    behind = {w: v for w, v in gap["pillar"].items() if v > 0}
    add("sec6.3-ce-gap-pillar", "Section 1.1; Section 6.3; Section 8",
        "PILLAR stays 0.52--10.77 points below on seven of its eight workloads and leads by 1.71 points on DBpedia",
        ["0.52", "10.77", 7, 8, "1.71"], span(behind.values()) + [len(behind), len(gap["pillar"]), -gap["pillar"]["dbpedia"]],
        "derived", T3_SRC, "PILLAR is not run on Wiki6M; difference of printed cells: " + per(gap["pillar"]))
    add("sec1.1-tiptoe-ce-text-gap", "Section 1.1",
        "Tiptoe with the same cross-encoder ... scores 17.93--50.64 points lower there [on the text corpora]", ["17.93", "50.64"],
        span(gap["tiptoe"][w] for w in TEXT), "derived", T3_SRC, "the Tiptoe + CE gaps above, seven text corpora; the 15--34% of "
        "the same sentence is a cost number")

    # ---------------------------------------------------------------- released -> adaptation (6.3)
    gain = {s: {w: r2(ndcg(T3, AD[s], w)) - r2(ndcg(T3, REL[s], w)) for w in TEXT} for s in SYSTEMS}
    add("sec6.3-released-to-adaptation", "Section 6.3",
        "Our embeddings raise Tiptoe by 5.66 to 20.54 nDCG@10 points, PILLAR by 0.63 to 20.45 and, with the batching "
        "correction below, PACMANN by 4.79 to 51.43", ["5.66", "20.54", "0.63", "20.45", "4.79", "51.43"],
        span(gain["tiptoe"].values()) + span(gain["pillar"].values()) + span(gain["pacmann"].values()), "derived", T3_SRC,
        "adaptation minus released row, both without the cross-encoder, difference of printed cells, seven text corpora "
        "(every gain is positive: each released row lies below its adaptation); PACMANN's adaptation rows have every record "
        "delivered, its released rows the released batching; PILLAR's released row is our re-implementation with MiniLM")

    # ---------------------------------------------------------------- candidate recall (6.3)
    cr_s2 = {w: crec(T3, S2, w) for w in WORKLOADS}
    cr_best = {w: max(c for c in (crec(T3, l, w) for l in base_rows if " + CE" not in l) if c is not None) for w in WORKLOADS}
    add("sec6.3-crec-dbpedia", "Section 6.3",
        "ENCORE has the highest Crecall@32 on every workload except DBpedia, where PILLAR's candidates hold 35.31 against our 34.97",
        ["35.31", "34.97", 8], [crec(T3, AD["pillar"], "dbpedia"), cr_s2["dbpedia"], sum(r2(cr_s2[w]) > r2(cr_best[w]) for w in WORKLOADS)],
        "measured", T3_SRC, "last number: workloads (of nine) on which ENCORE SAQ2 has the highest Crecall@32 of all rows")
    lead_pac = {w: r2(cr_s2[w]) - r2(crec(T3, AD["pacmann"], w)) for w in WORKLOADS}
    lead_pil = {w: r2(cr_s2[w]) - r2(crec(T3, AD["pillar"], w)) for w in WORKLOADS if crec(T3, AD["pillar"], w) is not None and w != "dbpedia"}
    add("sec6.3-crec-lead", "Section 6.3", "elsewhere it is ahead of PACMANN by 2.62 to 28.83 points and of PILLAR by 1.16 to 15.12",
        ["2.62", "28.83", "1.16", "15.12"], span(lead_pac.values()) + span(lead_pil.values()), "derived", T3_SRC,
        "Crecall@32 of ENCORE SAQ2 minus that of the adaptation, difference of printed cells; PACMANN " + per(lead_pac)
        + "; PILLAR (without DBpedia, not run on Wiki6M) " + per(lead_pil))
    add("sec6.3-narrowest-widest", "Section 6.3",
        "The margin over PILLAR is narrowest on MS MARCO and AToMiC, 0.52 and 1.66 points, where our Crecall@32 leads by 3.71 "
        "and 1.16, and widest on HotpotQA, 10.77, where it leads by 14.46",
        ["0.52", "1.66", "3.71", "1.16", "10.77", "14.46"],
        [gap["pillar"]["msmarco"], gap["pillar"]["atomic"], lead_pil["msmarco"], lead_pil["atomic"], gap["pillar"]["hotpotqa"], lead_pil["hotpotqa"]],
        "derived", T3_SRC, "nDCG@10 margins of ENCORE SAQ2 over PILLAR + CE and Crecall@32 margins over PILLAR, differences of printed cells")

    # ---------------------------------------------------------------- PILLAR Bin (6.1)
    bin_gap = {}
    for w in BEIR:
        b = raw.pillar_runs(root, w, "bin", config="bin_beta3_t2500")[0]["ce"]
        bin_gap[w] = r2(ndcg(T3, S2, w)) - r2(b)
    add("sec6.1-pillar-bin", "Section 6.1",
        "[PILLAR's Bin structure ...] its nDCG@10 is 2.4 to 34 points below that of ENCORE", ["2.4", "34"], span(bin_gap.values()),
        "derived", T3_SRC + [raw.PILLAR + "/results/pillar_cmp_1104/results/<corpus>_PILLAR_QUALITY_denseon192_bin.json (bin_beta3_t2500, 17m)"],
        "ENCORE SAQ2 minus our re-implementation of PILLAR Bin at its paper's configuration (t = 2,500 documents per bin, "
        "beta = 3 query rows, 10^6 rows) with our embeddings at PCA-192 and the same cross-encoder on its top 32; one run (the Bin "
        "lists do not depend on a clustering); six BEIR corpora (Bin was not run on MIRACL): " + per(bin_gap))
    add("sec6.1-pillar-bin-config", "Section 6.1", "its PIR database stores the embeddings of 2,500 documents for each of 10^6 keyword bins",
        ["2,500", "10^6"], None, "cited", ["experiments/baselines_pillar/src/pillar_cmp_1104/src/pl_run.py (BIN_T, R_ROWS)"],
        "configuration C4 of PILLAR's Bin structure (nguyen2026pillar, Table 4), which our re-implementation runs; the 'about "
        "300 times' of the same sentence is a size computed in the cost module")

    # ---------------------------------------------------------------- PACMANN record delivery
    rec = raw.search_log_counters(root / P / "logs/pacmann_pca192_0923/search.log")
    add("sec6.3-released-batching-denseon", "Section 6.3; Supplement C.4",
        "PACMANN's released batching returns only 71.92% of the records its walk requests on NQ with our embeddings "
        "(C.4: 552,377 of 768,000 on DenseOn at PCA-192 on NQ)", ["71.92", "552,377", "768,000"],
        [100 * rec["obtained"] / rec["requested"], rec["obtained"], rec["requested"]], "measured",
        [P + "/logs/pacmann_pca192_0923/search.log"],
        "PACMANN's own counters at the end of the run: records requested (400 queries x 20 steps x 3 paths x 32 neighbours) "
        "and records whose returned neighbour list equals the graph's (private-search.go GetVertexInfo); walk seed 1, one run")
    rel_logs = {"nq": [P + "/logs/followup_0917/baselines/jobs/pacmann_nq/00.log"]
                + [P + f"/logs/released_saq1img_1103/released/pacmann_s{s}/run.log" for s in (2, 3)]}
    for w in ("msmarco", "hotpotqa", "fever", "climate-fever", "dbpedia"):
        rel_logs[w] = [P + f"/logs/released_beir5_1103/{w}/pacmann_s{s}/run.log" for s in (1, 2, 3)]
    rate = {w: [100 * c["obtained"] / c["requested"] for c in (raw.search_log_counters(root / f) for f in fs)] for w, fs in rel_logs.items()}
    add("suppC.4-released-batching", "Supplement C.4",
        "With the released batching, 68.38% of the requested records arrive on NQ (68.39, 68.63 and 68.13% in the three runs), "
        "80.99% on MS MARCO, 78.23% on HotpotQA, 57.58% on FEVER, 57.50% on Climate-FEVER and 60.02% on DBpedia",
        ["68.38", "68.39", "68.63", "68.13", "80.99", "78.23", "57.58", "57.50", "60.02"],
        [st.mean(rate["nq"])] + rate["nq"] + [st.mean(rate[w]) for w in ("msmarco", "hotpotqa", "fever", "climate-fever", "dbpedia")],
        "measured", [f for fs in rel_logs.values() for f in fs],
        "released PACMANN (TAS-B, its PCA-192, released binary), walk seeds 1, 2, 3; obtained / requested records of each run, "
        "mean of the three; MIRACL (not stated in the text): see experiments/miracl/results/base/rel")
    corrected = []
    for s in (1, 2, 3):
        d = P + f"/results/baseline_x3_0927/pacmann/runs/pac192_s{s}_a1"
        _, dg = diag_loss(root / d / "diag.json")
        cmd = raw.load(root / d / "COMMAND.json")["cmd"]
        corrected.append((dg["requested_slots"], dg["real_issued"], int(command_flag(cmd, "-seed"))))
    add("suppC.4-corrected-issued", "Supplement C.4",
        "in each of the three corrected runs all 768,000 requested records were issued, with graph-walk seeds 1, 2 and 3",
        ["768,000", 1, 2, 3], [min(min(r, i) for r, i, _ in corrected)] + [c[2] for c in corrected], "measured",
        [P + "/results/baseline_x3_0927/pacmann/runs/pac192_s<seed>_a1/{diag.json,COMMAND.json}"],
        "NQ, PCA-192, corrected Piano client: requested = issued = " + ", ".join(f"{r:,}/{i:,}" for r, i, _ in corrected)
        + " (issued, not recovered: the Piano client then loses some, see suppC.7-piano-loss)")

    # Piano client losses over every corrected-client run
    runs = []
    for d in (192, 768):
        runs += [P + f"/results/baseline_x3_0927/pacmann/runs/pac{d}_s{s}_a1/diag.json" for s in (1, 2, 3)]
        runs += [P + f"/results/msmarco_baselines_1103/pacmann_runs/pac{d}_s{s}/diag.json" for s in (1, 2, 3)]
        runs += [P + f"/results/beir4_baselines_1103/{w}/pacmann_runs/pac{d}_s{s}/diag.json" for w in ("hotpotqa", "fever", "climate-fever", "dbpedia") for s in (1, 2, 3)]
        runs += [P + f"/results/seeds_pacimg_1103/imgquery/pacmann_runs/pac{d}_s{s}/diag.json" for s in (1, 2, 3)]
    runs += [raw.MIRACL + f"/results/base/ad/pacmann_s{s}/diag.json" for s in (1, 2, 3)]
    runs += [P + f"/results/atomic_run/pacmann/runs/pac192_s{s}/diag.json" for s in (1, 2, 3)]
    loss = {f: diag_loss(root / f)[0] for f in runs}
    lo, hi = min(loss, key=loss.get), max(loss, key=loss.get)
    add("suppC.7-piano-loss", "Supplement C.7", "with its Piano client, which loses 0.07 to 0.72% of the issued records",
        ["0.07", "0.72"], [loss[lo], loss[hi]], "measured", runs,
        f"{len(runs)} runs of the corrected Piano client (PCA-192 and 768, nine workloads): minimum {loss[lo]:.4f}% ({lo}), maximum "
        f"{loss[hi]:.4f}% ({hi}); PCA-192 runs alone: {min(v for f, v in loss.items() if '768' not in f):.2f}-"
        f"{max(v for f, v in loss.items() if '768' not in f):.2f}%; a loss is a sub-query error of Piano (no hit in the primary "
        "hint table, or too many queries in a chunk), counted in diag.json; no record was left unissued (out_missing = 0)")

    # every record delivered against the Piano client, same walks
    diff = {}
    for w in TEXT:
        e, p = raw.pacmann_exact(root, w, "exact"), raw.pacmann_exact(root, w, "priv")
        diff[w] = {k: raw.mean3(x[k] for x in e) - raw.mean3(x[k] for x in p) for k in ("ndcg", "ce", "crec")}
    w6 = raw.load(root / "experiments/wiki6m_infoseek/results/pacmann_exact/quality/RESULTS.json")["arms"]
    at = raw.load(root / "experiments/atomic/results/pacmann_exact/quality/RESULTS.json")["per_run"]
    for name, arms in (("wiki6m", w6), ("atomic", at)):
        m = {k: {kind: 100 * st.mean(arms[f"{kind}_s{s}"][part][metric] for s in (1, 2, 3)) for kind in ("exact", "priv")}
             for k, (part, metric) in (("ndcg", ("own", "ndcg10")), ("ce", ("ce", "ndcg10")), ("crec", ("own", "crecall32")))}
        diff[name] = {k: v["exact"] - v["priv"] for k, v in m.items()}
    add("suppC.7-piano-vs-exact", "Supplement C.7",
        "[with the Piano client] nDCG@10 differs by at most 0.26 points and Crecall@32 by at most 0.28", ["0.26", "0.28"],
        [max(max(abs(d["ndcg"]), abs(d["ce"])) for d in diff.values()), max(abs(d["crec"]) for d in diff.values())], "derived",
        [P + "/results/pacmann_exact_1119/quality/<corpus>/ARMS.json (arms exact_s*, priv_s*)",
         "experiments/wiki6m_infoseek/results/pacmann_exact/quality/RESULTS.json", "experiments/atomic/results/pacmann_exact/quality/RESULTS.json"],
        "three-run means with every record delivered minus the same walks through the Piano client (PCA-192), own and + CE "
        "nDCG@10 and Crecall@32, nine workloads: " + ", ".join(f"{NAME[w]} {d['ndcg']:+.2f}/{d['ce']:+.2f}/{d['crec']:+.2f}" for w, d in diff.items()))

    # ---------------------------------------------------------------- released encoders, timing of the timed runs (C.4)
    mrr = {s: raw.mean3(r["mrr"] for r in (raw.tiptoe_released if s == "tiptoe" else raw.pacmann_released)(root, "nq")) for s in ("tiptoe", "pacmann")}
    add("suppC.4-released-mrr", "Supplement C.4",
        "With their released encoder on NQ, the two reach 15.65 and 24.70 MRR@10 ..., as means of three runs", ["15.65", "24.70"],
        [mrr["tiptoe"], mrr["pacmann"]], "measured",
        [T + "/results/released_saq1img_1103/released/quality/ARMS.json", P + "/results/released_saq1img_1103/released/quality/ARMS.json"])
    q = [json.loads(line) for line in (root / T / "results/followup_0917/baselines/results/tiptoe_nq/queries.jsonl").read_text().splitlines()]
    assert len(q) == 400
    add("suppC.4-online-times", "Supplement C.4",
        "in the run we timed spend 0.144 and 0.080 s per search in their online nearest-neighbor stage, PACMANN spending 0.0846 s "
        "on DenseOn under the same PCA", ["0.144", "0.080", "0.0846"],
        [st.mean(x["online_seconds"] for x in q), raw.cost_report(root / P / "results/followup_0917/baselines/results/pacmann_nq/cost_report.txt")["online_s"],
         raw.cost_report(root / P / "results/pacmann_pca192_0923/pacmann_results/cost_report.txt")["online_s"]], "measured",
        [T + "/results/followup_0917/baselines/results/tiptoe_nq/queries.jsonl (online_seconds)",
         P + "/results/followup_0917/baselines/results/pacmann_nq/cost_report.txt", P + "/results/pacmann_pca192_0923/pacmann_results/cost_report.txt"],
        "one timed run each: the released NQ runs of 2026-09-17 with one Go thread (GOMAXPROCS=1, cpu_job.py), the DenseOn run "
        "of 2026-09-23 with GOMAXPROCS=8 on cores 24-31 (run_pacmann_pca192.sh), released batching in both PACMANN runs; Tiptoe: "
        "mean over the 400 queries of the timer around query encryption, answer and decryption-ranking (matched_baseline_test.go), "
        "without the token phase; PACMANN: 'Average Computation Time Per Query' of its report")

    # ---------------------------------------------------------------- configurations (Section 4, C.4)
    rows_bytes = raw.load(root / T / "results/followup_0917/baselines/inputs/nq/COMPLETE.json")["files"]["tiptoe_rows.u32"]["bytes"]
    n_nq = raw.load(root / T / "results/followup_0917/baselines/inputs/nq/COMPLETE.json")["documents"]
    add("sec4.1-tiptoe-duplication", "Section 4.1", "Tiptoe duplicates 20% of its documents into two clusters", ["20"],
        [100 * (rows_bytes / 4 - n_nq) / n_nq], "measured", [T + "/results/followup_0917/baselines/inputs/nq/COMPLETE.json"],
        "released NQ preparation: cluster entries (tiptoe_rows.u32, 4 bytes each) minus documents, over documents; the threshold is "
        "the 20th percentile of the distance gap between a document's two nearest centroids (prepare_ann_inputs.py)")
    add("sec4.1-pacmann-rounds", "Section 4.1",
        "20 rounds on a 3M corpus and 32 on a 100M corpus to reach 90% of the quality of non-private ANNS", ["20", "3M", "32", "100M", "90%"],
        None, "cited", [], "from the PACMANN paper (zhou2025pacmann); not measured here (our runs use 20 steps on every corpus)")
    ins = raw.load(root / T / "results/seeds_pacimg_1103/nq/tiptoe_s1/inputs/COMPLETE.json")
    eq = []
    for s in (1, 2, 3):
        d = root / T / f"results/seeds_pacimg_1103/nq/tiptoe_s{s}"
        items = [json.loads(x) for x in (d / "tiptoe_results/queries.jsonl").read_text().splitlines()]
        oracle = raw.load(d / "inputs/tiptoe_plaintext_oracle.json")
        assert len(items) == len(oracle) == 400 and all(it["decrypted_scores_verified"] for it in items)
        eq.append(sum([v["Row"] for v in it["scores"]] == o for it, o in zip(items, oracle)))
    add("suppC.4-tiptoe-oracle", "Supplement C.4",
        "Tiptoe scores one cluster under PCA-192 with five-bit integer slots ..., and its decrypted rankings match an exact "
        "integer-score oracle on all 400 queries", [192, 5, 400], [ins["dimension"], ins["slot_bits"], min(eq)], "measured",
        [T + "/results/seeds_pacimg_1103/nq/tiptoe_s<seed>/{tiptoe_results/queries.jsonl,inputs/tiptoe_plaintext_oracle.json,inputs/COMPLETE.json}"],
        "adaptation on NQ, k-means seeds 1234-1236: queries whose decrypted top-100 ranking equals the plaintext integer-score "
        "oracle: " + ", ".join(map(str, eq)) + "; every other Tiptoe run of the paper is checked the same way in "
        "experiments/baselines_tiptoe (README, Checks)")
    cmd = raw.load(root / P / "results/baseline_x3_0927/pacmann/runs/pac192_s1_a1/COMMAND.json")["cmd"]
    add("suppC.4-pacmann-walk", "Supplement C.4", "PACMANN walks its degree-32 graph for 20 steps along three paths toward k=100",
        [32, 20, 3, 100], [int(command_flag(cmd, f)) for f in ("-m", "-step", "-parallel", "-k")], "configured",
        [P + "/results/baseline_x3_0927/pacmann/runs/pac192_s1_a1/COMMAND.json"],
        "the flags of the recorded command (-m, -step, -parallel, -k); every PACMANN run of the paper uses the same flags")

    # ---------------------------------------------------------------- after Table S12 (C.4)
    s12 = ("nq", "hotpotqa", "msmarco", "fever", "climate-fever", "dbpedia")
    c768 = {w: r2(S12[S2][w][1]) - r2(S12["[zhou2025pacmann] 768"][w][1]) for w in s12}
    add("suppC.4-crec-vs-pacmann768", "Supplement C.4",
        "... and leads PACMANN 768 by 0.67 points on DBpedia to 22.58 on HotpotQA", ["0.67", "22.58"], [c768["dbpedia"], c768["hotpotqa"]],
        "derived", T768_SRC + T3_SRC,
        "the smallest and largest Crecall@32 lead of ENCORE SAQ2 over PACMANN 768, difference of printed cells (" + per(c768)
        + "); the quantifier of the same sentence is suppC.4-crec-every-baseline")
    # The quantifier, on every baseline row of Table 3 (released and adapted, nine workloads) and of Table S12 (the 768-d
    # rows, seven workloads); a + CE row has the Crecall@32 of the row above it. Printed cells are compared.
    rows768 = [lab for lab in S12 if not lab.startswith("Ours") and " + CE" not in lab]
    w768 = ("nq", "hotpotqa", "msmarco", "fever", "climate-fever", "dbpedia", "wiki6m")
    against = [(f"{lab} (Table 3)", w, crec(T3, lab, w), cr_s2[w]) for lab in base_rows if " + CE" not in lab
               for w in WORKLOADS if crec(T3, lab, w) is not None]
    against += [(f"{lab} (Table S12)", w, S12[lab][w][1], S12[S2][w][1]) for lab in rows768 for w in w768
                if S12[lab][w][1] is not None]
    exceptions = [(lab, w, a, b) for lab, w, a, b in against if not r2(b) > r2(a)]
    add("suppC.4-crec-every-baseline", "Supplement C.4",
        "ENCORE with SAQ2 holds a larger share of the relevant documents among its 32 candidates than every baseline on every corpus "
        "except DBpedia, where PILLAR holds more",
        ["DBpedia", "PILLAR"],
        [", ".join(sorted({NAME[w] for _, w, _, _ in exceptions})), ", ".join(sorted({"PILLAR" if "pillar" in lab.lower() else lab for lab, _, _, _ in exceptions}))],
        "derived", T768_SRC + T3_SRC,
        f"Crecall@32 of ENCORE SAQ2 against every baseline row of Table 3 (released and adapted, nine workloads) and of "
        f"Table S12 (PACMANN 768 and PILLAR 768, seven workloads): {len(against)} (row, workload) pairs, printed cells; the "
        "pairs where ENCORE does not lead: " + "; ".join(f"{lab} on {NAME[w]} holds {a:.2f} against ENCORE's {b:.2f}" for lab, w, a, b in exceptions))
    same = {w: r2(S12[S1][w][1]) - r2(S12["[zhou2025pacmann] 768"][w][1]) for w in ("msmarco", "climate-fever", "dbpedia")}
    higher = sum(S12[S1][w][0] > S12["[zhou2025pacmann] 768 + CE"][w][0] for w in same)
    add("suppC.4-saq1-vs-pacmann768", "Supplement C.4",
        "With SAQ1 it holds the same share as PACMANN 768 on MS MARCO and less on Climate-FEVER and DBpedia, by 0.08 and 0.20 "
        "points, yet reranks to a higher nDCG@10 on all three",
        ["same", "0.08", "0.20", 3], ["same" if same["msmarco"] == 0 else f"{same['msmarco']:.2f}", -same["climate-fever"], -same["dbpedia"], higher],
        "derived", T768_SRC, "Crecall@32 of ENCORE SAQ1 minus PACMANN 768 (difference of printed cells); nDCG@10 of SAQ1 against "
        "PACMANN 768 + CE (the higher of its two rows)")

    # ---------------------------------------------------------------- MIRACL workload (6.1)
    conv = raw.load(root / raw.MIRACL / "results/data/CONVERT.json")
    add("sec6.1-miracl-passages", "Section 6.1", "MIRACL, comprising 32,893,221 English Wikipedia passages", ["32,893,221"], [conv["N"]],
        "measured", [raw.MIRACL + "/results/data/CONVERT.json"], "passages of miracl-corpus-v1.0-en (66 files) after convert.py; the 799 "
        "development queries and the 400 selection queries are in quality.py")
    return out
