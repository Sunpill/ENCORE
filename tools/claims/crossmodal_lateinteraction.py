"""Numbers in the running text about the two cross-modal workloads (InfoSeek images over Wiki6M, TREC 2023 AToMiC),
the private late-interaction comparisons (ColBERTv2, LateOn) and the released RAGtime-PIANO Piano backend.

Written for the artifact release; it is not part of any measured pipeline.

Locations: abstract (0_abstact.tex), introduction (1.intro_revised_by_HS.tex), Sections 6.1 to 6.4 (6.eval_new.tex),
conclusion (8.conclusion.tex), Fig. 1 (fig_atomic_examples.tex), supplement B (protocol_late.tex), supplement C.4
(the ColBERTv2 paragraphs and the sentence on Piano over our cluster layout), C.5, C.6 and C.8 (supp_eval_new.tex,
fig_atomic_examples_supp.tex) and the caption of Table S14 (table_ragtime.tex).

Sources (all inside this repository):
    experiments/wiki6m_infoseek      image queries over Wikipedia articles: query sets, per-run metric files
    experiments/atomic               text queries over images: ranking files, reranker scores, NIST judgments, figure record
    experiments/colbertv2_private    ColBERTv2: per-query nDCG of three builds, NQ page layouts, R = 256 rebuild, storage audit
    experiments/lateon               LateOn: per-run result files of three builds, shard records, NQ page layouts of three codecs
    experiments/ragtime_piano        RAGtime-PIANO client and server logs, gate files, the transport patch; the official
                                     Piano code on ENCORE's padded NQ cluster layout (results/piano_on_cluster_layout)
and, for the numbers that compare with ENCORE or span all nine workloads of Table 3, the modules of the other parts:
    tools/tables/table_baselines_new.py   the seven text workloads of Table 3 (the cross-modal columns are
                                          table_baselines_new_crossmodal.py); the nine-workload ranges below merge the two
    tools/tables/_cost_raw.py             ENCORE's NQ per-search communication at the per-bucket sizes of Table eval_cost
    tools/tables/_quality_raw.py          ENCORE's selected p on NQ
    experiments/quality_three_seeds/results/per_query   ENCORE's per-query nDCG@10 of the three builds

The statements on all nine workloads of Table 3 are claims of tools/claims/baselines_text.py; this module recomputes them
independently from the table modules and marks them as cross-checks (key cross_check), which the checker verifies but
does not count again. The C.4 sentence on Piano over our cluster layout is the measured claim suppC4-piano-on-cluster of
this module (the official Piano client run on our padded cluster records); tools/claims/cost.py recomputes its hints as
arithmetic over the RAGtime-PIANO client's set sizes (c4-piano-on-ours, a cross-check).

Conventions, as the paper uses them:
  * a quality number is the mean over three runs (builds, seeds) of the mean over the queries, times 100;
  * a difference of quality numbers in the text is taken between the printed two-decimal values (p2 below);
  * a ratio is taken between unrounded values;
  * words ("four corpora", "three builds") are compared as words;
  * "within x" and "about x" statements are checked as stated in the note of each claim.
"""
import json
import math
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "tables"))
sys.path.insert(0, str(HERE.parent / "figures"))
import _atomic_metrics as am  # noqa: E402
import _cost_raw as cost  # noqa: E402
import _quality_raw as quality  # noqa: E402
import _wiki6m_raw as w6  # noqa: E402
import atomic_examples_check as fig  # noqa: E402
import atomic_examples_manifest as figman  # noqa: E402
import table_baselines_new as t3text  # noqa: E402
import table_baselines_new_crossmodal as t3xm  # noqa: E402
import table_lateon as tlateon  # noqa: E402
import table_native_new as tnative  # noqa: E402
import table_native_storage as tstorage  # noqa: E402
import table_ragtime as tragtime  # noqa: E402

WORD = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine", 10: "ten",
        11: "eleven", 20: "twenty"}
MIB, GIB = 2 ** 20, 2 ** 30
CORPORA = tnative.CORPORA                                  # (label, corpus) of the six BEIR corpora, table order
W6 = "experiments/wiki6m_infoseek/results"
AT = "experiments/atomic/results"
CB = "experiments/colbertv2_private/results"
LO = "experiments/lateon/results"
RT = "experiments/ragtime_piano/results"
WORKLOADS = ["NQ", "DBpedia", "HotpotQA", "FEVER", "C-FEVER", "MS MARCO", "MIRACL", "Wiki6M", "AToMiC"]   # Table 3 order
BASELINE_ROWS = ["Tiptoe [henzinger2023private]", "PACMANN [zhou2025pacmann]", "PILLAR+ [nguyen2026pillar]",
                 "[henzinger2023private]", "[henzinger2023private] + CE", "[zhou2025pacmann]", "[zhou2025pacmann] + CE",
                 "[nguyen2026pillar]", "[nguyen2026pillar] + CE"]
T3 = ["tools/tables/table_baselines_new.py (text columns)", "tools/tables/table_baselines_new_crossmodal.py (Wiki6M, AToMiC)"]


def load(root, rel):
    return json.loads((Path(root) / rel).read_text(encoding="utf-8"))


def text(root, rel):
    return (Path(root) / rel).read_text(encoding="utf-8", errors="replace")


def mean(values):
    values = list(values)
    return math.fsum(values) / len(values)


def p2(x):
    """The two-decimal value the paper prints."""
    return float(f"{x:.2f}")


def word(n):
    return WORD.get(n, str(n))


def single(values):
    """The one value of a set, or the whole set as a string (which then fails the comparison)."""
    values = set(values)
    return values.pop() if len(values) == 1 else str(sorted(values))


# ------------------------------------------------------------------------------------------------ Table 3, nine workloads
def table3(root):
    """{row label: {workload: (nDCG@10, Crecall@32)}} of Table 3, from the text module and the cross-modal module.
    A cell is a number, None (no cell; the Crecall of a + CE row is the row above) or "n/a"."""
    text_rows, xm_rows = dict(t3text.expected(root)), dict(t3xm.expected(root))
    out = {}
    for label in BASELINE_ROWS + ["Ours SAQ1", "Ours SAQ2"]:
        cells = [a if a is not None else b for a, b in zip(text_rows[label], xm_rows[label])]
        out[label] = {w: (cells[2 * i], cells[2 * i + 1]) for i, w in enumerate(WORKLOADS)}
    return out


def num(x):
    return None if x is None or isinstance(x, str) else p2(x)


def gaps(t, row, column=0):
    """{workload: printed SAQ2 cell minus printed cell of `row`} where both are numbers (column 0 nDCG, 1 Crecall)."""
    out = {}
    for w in WORKLOADS:
        a, b = num(t["Ours SAQ2"][w][column]), num(t[row][w][column])
        if a is not None and b is not None:
            out[w] = p2(a - b)
    return out


def best_baseline(t, w, column=0):
    values = [num(t[r][w][column]) for r in BASELINE_ROWS]
    return max(v for v in values if v is not None)


# ------------------------------------------------------------------------------------------------ AToMiC
ATOMIC_ARMS = {"Exhaustive": "exhaustive", "Tiptoe": "tiptoe", "PACMANN": "exact", "PILLAR": "pillar_c3",
               "ENCORE, p=64": "courier_saq2_p64", "ENCORE, p=128": "courier_saq2_p128"}
FOUR = ["own_ndcg10", "ce_ndcg10", "own_condensed", "ce_condensed"]     # nDCG@10 and nDCG'@10, without and with the reranker
FIGURE_LABELS = {"robotics": ["relevant, grade 2", "not relevant", "not judged", "not judged"],        # as printed, in the
                 "ganges": ["relevant, grade 1", "not relevant", "not judged", "not judged"],          # order ENCORE, PILLAR,
                 "feminism": ["relevant, grade 1", "not judged", "not judged", "not judged"],          # PACMANN, Tiptoe
                 "organism": ["relevant, grade 1", "not judged", "not relevant", "not judged"],
                 "state": ["relevant, grade 1", "not relevant", "not judged", "not judged"]}


def atomic_table(d):
    return {label: am.system_means(d, arm)[0] for label, arm in ATOMIC_ARMS.items()}


# ------------------------------------------------------------------------------------------------ ColBERTv2
def colbert_geometry(root, run, bits):
    return load(root, f"{CB}/x3/geometry/nq_r{run}_b{bits}.json")


def stage_mib(stage):
    return stage["geometry"]["buckets"] * (stage["request_bytes"] + stage["response_bytes"]) / MIB


def colbert_three(root, bits, key):
    """Per-build values of the NQ page layout of `bits`: key = "buckets" (Stage 1), "stage1" (MiB) or a total in MiB at
    R = 8192 / 256, the sum over the stages of buckets x (request + response) of the measured per-bucket lengths."""
    out = []
    for run in (1, 2, 3):
        g = colbert_geometry(root, run, bits)
        s = g["stages"]
        if key == "buckets":
            out.append(s["cluster"]["geometry"]["buckets"])
        elif key == "stage1":
            out.append(stage_mib(s["cluster"]))
        else:
            stage2 = s["document_R8192"] if key == "R8192" else s["document_R256"]
            total = sum(stage_mib(x) for x in (s["cluster"], stage2, s["text"]))
            assert abs(total * MIB - g["totals"][key]["bytes"]) < 1e-3, (run, bits, key)
            out.append(total)
    return out


def encore_nq_mib(root):
    """ENCORE's NQ search at p = 128, R = 32: 192 cluster and 48 text buckets at the per-bucket sizes of Table eval_cost
    (experiments/pir_buckets_nq, series B of _cost_raw). Returns (first stage, document round, total) in MiB."""
    parts = [cost.four_core_bucket(root, n) for n in ("cluster_128", "text_32")]
    stage = [b["buckets"] * (b["request"] + b["response"]) / MIB for b in parts]
    return stage[0], stage[1], stage[0] + stage[1]


# ------------------------------------------------------------------------------------------------ LateOn
def lateon_padded_totals(root, bits, nprobe):
    """Per-codec-seed per-search MiB of the padded LateOn page layout on NQ at R = 8192, K = 10, recomputed from the gated
    geometry of each of the three codecs: Stage 1 = buckets x the measured per-bucket shape of the geometry file,
    Stage 2 = B2_TABLE_quality.json document_stage, Stage 3 = 15 buckets of 557,056 + 12,288 bytes (b2_totals.py, the
    measured ColBERTv2 text-stage shape)."""
    table = load(root, f"{LO}/x3/results/B2_TABLE_quality.json")
    doc = table["document_stage"][str(bits)]
    stage3 = 15 * (557056 + 12288)
    out, buckets = [], []
    for seed in ("20260915", "20260916", "20260917"):
        g = load(root, f"{LO}/x3/results/b2/nq/geometry_s{seed}_b{bits}.json")
        row = next(r for r in g["nprobe"] if r["nprobe"] == nprobe)
        shape = g["measured_shape"]
        assert row["shape_equals_measured_shape"] and row["dim0"] == shape["dim0"]
        out.append((row["stage1_buckets"] * (shape["request"] + shape["response"])
                    + doc["buckets"] * (doc["request"] + doc["response"]) + stage3) / MIB)
        buckets.append(row["stage1_buckets"])
        logged = table["corpora"]["nq"]["seeds"][seed][f"b{bits}"]["nprobe"][str(nprobe)]
        assert abs(out[-1] - logged["total_mib_R8192"]) < 1e-9 and abs(stage3 / MIB - logged["stage3_mib_K10"]) < 1e-9
    summary = table["corpora"]["nq"]["summary"][f"b{bits}"]["nprobe"][str(nprobe)]["total_mib_R8192"]["mean"]
    assert abs(mean(out) - summary) < 1e-9
    return out, buckets


# ------------------------------------------------------------------------------------------------ the claims
def claims(root):
    root = Path(root)
    out = []

    def add(cid, where, statement, printed, computed, source, kind="derived", note="", tol=0):
        entry = dict(id=cid, where=where, text=statement, printed=printed, computed=computed, kind=kind, source=source, note=note)
        if tol:
            entry["tol"] = tol
        out.append(entry)

    # ============================================================== Section 6.1, data and models
    prepared = load(root, f"{W6}/imgquery/corpus/prepared.done.json")
    assert prepared["duplicate_ids_dropped"] == 0 and prepared["embedded_rows"] == prepared["N"]
    add("sec6.1-wiki6m-articles", "Section 6.1", "Wiki6M, a knowledge base of 6,084,491 articles", ["6,084,491"], [prepared["N"]],
        [f"{W6}/imgquery/corpus/prepared.done.json"], "measured", "articles embedded and kept (no duplicate identifier dropped)")
    cut = {int(x) for x in re.findall(r'wikipedia_content"\]\)\.encode\("utf-8"\)\[:(\d+)\]',
                                      text(root, "experiments/wiki6m_infoseek/src/imgquery/embed_corpus.py"))}
    add("sec6.1-wiki6m-2kib", "Section 6.1", "Each article is represented by the first 2 KiB of its title and text", ["2"],
        [single(cut) / 1024 if len(cut) == 1 else str(cut)], ["experiments/wiki6m_infoseek/src/imgquery/embed_corpus.py"], "configured",
        "constant of the as-run embedding script: title + ' ' + text, encoded as UTF-8 and cut at 2,048 bytes")
    qrels_test, qrels_dev = load(root, f"{W6}/imgquery/qsets/test/qrels.json"), load(root, f"{W6}/imgquery/qsets/dev/qrels.json")
    relevant = {len([e for e, g in v.items() if g > 0]) for v in list(qrels_test.values()) + list(qrels_dev.values())}
    add("sec6.1-wiki6m-one-relevant", "Section 6.1", "each query has one relevant article corresponding to its annotated entity",
        ["one"], [word(single(relevant))], [f"{W6}/imgquery/qsets/test/qrels.json", f"{W6}/imgquery/qsets/dev/qrels.json"], "measured",
        "number of relevant articles per query image, over the 400 test and 400 development images")
    at_q, at_c = load(root, f"{AT}/qsets/QUERIES.json"), load(root, f"{AT}/corpus/prepared.done.json")
    at_qrels = load(root, f"{AT}/qsets/test/qrels.json")
    assert at_c["duplicate_ids_dropped"] == 0 and at_q["judged_in_corpus"] == 1.0 and len(at_qrels) == at_q["queries"]
    add("sec6.1-atomic-queries-images", "Section 6.1", "74 NIST-judged queries over 11,019,202 images", ["74", "11,019,202"],
        [len(at_qrels), at_c["N"]], [f"{AT}/qsets/test/qrels.json", f"{AT}/corpus/prepared.done.json"], "measured",
        "queries with NIST judgments (every judged image is in the corpus, qsets/QUERIES.json); images embedded and kept")
    grades = {g for v in at_qrels.values() for g in v.values()}
    add("sec6.1-atomic-three-levels", "Section 6.1", "relevance judgments on three levels", ["three"], [word(len(grades))],
        [f"{AT}/qsets/test/qrels.json"], "measured", f"grades present: {sorted(grades)}")
    test_ids = load(root, f"{W6}/imgquery/qsets/test/query_ids.json")
    add("sec6.1-wiki6m-test-images", "Section 6.1", "Wiki6M 400 test images", ["400"], [len(test_ids)],
        [f"{W6}/imgquery/qsets/test/query_ids.json"], "measured")
    dims = {load(root, f"{W6}/imgquery/emb/DONE_{k:02d}.json")["truncate_dim"] for k in range(6)}
    dims |= {load(root, f"{AT}/emb/DONE_{k:02d}.json")["truncate_dim"] for k in range(6)}
    dims |= {load(root, f"{W6}/imgquery/qsets/QUERIES.json")["truncate_dim"], at_q["truncate_dim"]}
    add("sec6.1-crossmodal-768", "Section 6.1", "jina-clip-v2 encodes queries, articles and images into 768-dimensional embeddings",
        ["768"], [single(dims)], [f"{W6}/imgquery/emb/DONE_*.json", f"{AT}/emb/DONE_*.json", f"{W6}/imgquery/qsets/QUERIES.json",
        f"{AT}/qsets/QUERIES.json"], "measured", "truncate_dim recorded by every embedding worker and by both query embeddings")
    cb_seeds = {c: {load(root, f"{CB}/x3/per_query/{c}__colbert_{cfg}__run{r}.json")["seed"] for cfg in tnative.CONFIGS for r in (1, 2, 3)}
                for _, c in CORPORA}
    lo_seeds = {c: {r: {load(root, p.relative_to(root))["seed_effective"] for p in (root / f"{LO}/x3/work/{c}/run{r}").glob("shardinfo_b*_*.json")}
                    for r in (1, 2, 3)} for _, c in CORPORA}
    assert all(len(s) == 1 for v in lo_seeds.values() for s in v.values())          # one PLAID seed per build, on every shard
    builds = {len(v) for v in cb_seeds.values()} | {len(v) for v in lo_seeds.values()}
    add("sec6.1-late-interaction-three-builds", "Section 6.1",
        "every measurement involving randomness (... late-interaction index builds) is repeated three times", ["three"],
        [word(single(builds))], [f"{CB}/x3/per_query/<corpus>__colbert_<config>__run[123].json", f"{LO}/x3/work/<corpus>/run[123]/shardinfo_*.json"],
        "measured", "ColBERTv2: three index builds per corpus (codebook seeds 20260915, 20260916, 20260917); LateOn: three builds "
        "of every shard of every corpus (PLAID seeds 42, 43, 44)")

    # ============================================================== Section 6.2, operating point of Wiki6M
    res = load(root, f"{W6}/imgquery/results/RESULTS.json")
    dev = res["per_cell"]["dev"]
    cand = (64, 128)                                                     # the p at which the run reranked (score_img.py CE_P)
    best = [max(dev[f"s1_p{p}_fp32_ce"][m] for p in cand) for m in ("mrr10", "ndcg10")]
    ok = [p for p in cand if all(best[i] - dev[f"s1_p{p}_fp32_ce"][m] <= 0.005 for i, m in enumerate(("mrr10", "ndcg10")))]
    dev_ids = load(root, f"{W6}/imgquery/qsets/dev/query_ids.json")
    assert min(ok) == w6.selected_p(root)
    add("sec6.2-wiki6m-p", "Section 6.2", "p = 64 on Wiki6M, on 400 development images disjoint from the test images",
        ["64", "400", "disjoint"], [min(ok), len(dev_ids), "disjoint" if not set(dev_ids) & set(test_ids) else "overlapping"],
        [f"{W6}/imgquery/results/RESULTS.json", f"{W6}/imgquery/qsets/dev/query_ids.json", f"{W6}/imgquery/qsets/test/query_ids.json"],
        "derived", "the rule of Section 6.2 on build 1, FP32 first stage + reranker, development images; the run reranked only at "
        "p = 64 and p = 128, so the rule chose between these two values (MRR@10 / nDCG@10: "
        + ", ".join(f"p={p} {100 * dev[f's1_p{p}_fp32_ce']['mrr10']:.2f}/{100 * dev[f's1_p{p}_fp32_ce']['ndcg10']:.2f}" for p in cand) + ")")
    ent_test = {e for v in qrels_test.values() for e in v}
    ent_dev = {e for v in qrels_dev.values() for e in v}
    add("sec6.2-wiki6m-entities", "Section 6.2", "144 of the 243 test entities also appear among them", ["144", "243"],
        [len(ent_test & ent_dev), len(ent_test)], [f"{W6}/imgquery/qsets/test/qrels.json", f"{W6}/imgquery/qsets/dev/qrels.json"],
        "measured", "distinct Wikidata entities of the test and development images (also in qsets/QUERIES.json)")

    # ============================================================== Table 3 over the nine workloads
    t = table3(root)
    top = [w for w in WORKLOADS if num(t["Ours SAQ2"][w][0]) > best_baseline(t, w)]
    margins = dict((w, p2(num(t["Ours SAQ2"][w][0]) - best_baseline(t, w))) for w in top)
    add("t3-best-eight-of-nine", "Abstract; Section 1; Section 6.3; Section 8",
        "ENCORE [with SAQ2] has the highest nDCG@10 on eight of the nine workloads", ["eight", "nine"],
        [word(len(top)), word(len(WORKLOADS))], T3, note="SAQ2 above every released and adapted baseline row, with and without "
        f"the reranker; the exception is {sorted(set(WORKLOADS) - set(top))}; Wiki6M and AToMiC are among the eight")
    out[-1]["cross_check"] = "abs-best-on-eight-of-nine (baselines_text)"
    add("sec6.3-margin-best-row", "Section 6.3", "by 0.52 to 10.77 points over the best baseline row", ["0.52", "10.77"],
        [min(margins.values()), max(margins.values())], T3,
        note=f"printed SAQ2 cell minus the best printed baseline cell; Wiki6M {margins['Wiki6M']:.2f} (PACMANN + CE) and AToMiC "
        f"{margins['AToMiC']:.2f} (PILLAR + CE) lie inside the range")
    out[-1]["cross_check"] = "sec6.3-margin-best-baseline (baselines_text)"
    tip, pac, pil = gaps(t, "[henzinger2023private] + CE"), gaps(t, "[zhou2025pacmann] + CE"), gaps(t, "[nguyen2026pillar] + CE")
    below = [g for g in pil.values() if g > 0]
    lead = [w for w, g in pil.items() if g < 0]
    add("t3-ce-gaps", "Section 1; Section 6.3; Section 8",
        "with the same cross-encoder, Tiptoe and PACMANN stay 8.34-50.64 and 3.68-26.83 points below ENCORE on every workload; PILLAR "
        "stays 0.52-10.77 points below on seven of its eight workloads and leads by 1.71 points on DBpedia",
        ["8.34", "50.64", "3.68", "26.83", "0.52", "10.77", "seven", "eight", "1.71", "DBpedia"],
        [min(tip.values()), max(tip.values()), min(pac.values()), max(pac.values()), min(below), max(below), word(len(below)),
         word(len(pil)), -pil[lead[0]], single(lead)], T3,
        note=f"differences of printed cells; Tiptoe and PACMANN on all nine workloads (all positive: "
        f"{all(g > 0 for g in tip.values()) and all(g > 0 for g in pac.values())}), Tiptoe's lower end is AToMiC "
        f"({tip['AToMiC']:.2f}; 8.33 unrounded); PILLAR did not run on Wiki6M")
    out[-1]["cross_check"] = "sec6.3-ce-gap-tiptoe, sec6.3-ce-gap-pacmann, sec6.3-ce-gap-pillar (baselines_text)"
    other = [w for w in WORKLOADS if not num(t["Ours SAQ2"][w][1]) > best_baseline(t, w, 1)]
    best_other = max(num(t[r][other[0]][1]) for r in BASELINE_ROWS if num(t[r][other[0]][1]) is not None)
    add("sec6.3-crecall-except-dbpedia", "Section 6.3", "the highest Crecall@32 on every workload except DBpedia, where PILLAR's candidates "
        "hold 35.31 against our 34.97", ["DBpedia", "35.31", "34.97"], [" ".join(other), best_other, num(t["Ours SAQ2"][other[0]][1])], T3,
        note="the workloads on which no baseline row has a higher printed Crecall@32 than ENCORE SAQ2")
    out[-1]["cross_check"] = "sec6.3-crec-dbpedia (baselines_text)"
    cpac = {w: g for w, g in gaps(t, "[zhou2025pacmann]", 1).items() if w != "DBpedia"}
    cpil = {w: g for w, g in gaps(t, "[nguyen2026pillar]", 1).items() if w != "DBpedia"}
    add("sec6.3-crecall-gaps", "Section 6.3", "elsewhere it is ahead of PACMANN by 2.62 to 28.83 points and of PILLAR by 1.16 to 15.12",
        ["2.62", "28.83", "1.16", "15.12"], [min(cpac.values()), max(cpac.values()), min(cpil.values()), max(cpil.values())], T3,
        note=f"workloads other than DBpedia; both lower ends are AToMiC ({cpac['AToMiC']:.2f}, {cpil['AToMiC']:.2f})")
    out[-1]["cross_check"] = "sec6.3-crec-lead (baselines_text)"
    narrow = sorted((g, w) for w, g in pil.items() if g > 0)
    crec_pil = gaps(t, "[nguyen2026pillar]", 1)
    add("sec6.3-pillar-margins", "Section 6.3", "the margin over PILLAR is narrowest on MS MARCO and AToMiC, 0.52 and 1.66 points, where our "
        "Crecall@32 leads by 3.71 and 1.16, and widest on HotpotQA, 10.77, where it leads by 14.46",
        ["MS MARCO", "AToMiC", "0.52", "1.66", "3.71", "1.16", "HotpotQA", "10.77", "14.46"],
        [narrow[0][1], narrow[1][1], narrow[0][0], narrow[1][0], crec_pil[narrow[0][1]], crec_pil[narrow[1][1]], narrow[-1][1], narrow[-1][0],
         crec_pil[narrow[-1][1]]], T3, note="margin = printed SAQ2 nDCG@10 minus PILLAR + CE; Crecall lead = SAQ2 minus PILLAR")
    out[-1]["cross_check"] = "sec6.3-narrowest-widest (baselines_text)"

    # ============================================================== Section 6.3, text queries over images (AToMiC), Fig. 1, C.8
    d = am.load(root)
    a = atomic_table(d)
    ASRC = [f"{AT}/builds/s[123]/candidate_files_test", f"{AT}/pillar", f"{AT}/tiptoe", f"{AT}/pacmann_exact", f"{AT}/ce",
            f"{AT}/qsets/test/qrels.json", "tools/tables/_atomic_metrics.py"]
    judged = max(100 * a[r][k] for r in a for k in ("own_judged10", "ce_judged10"))
    add("sec6.3-atomic-judged", "Section 6.3", "on average at most 46% of a system's top 10 is judged", ["46%"], [judged], ASRC, "derived",
        "largest Judged@10 of Table eval_atomic, 45.81 (exhaustive search after the reranker)")
    enc = a["ENCORE, p=128"]
    below_all = [s for s in ("Tiptoe", "PACMANN", "PILLAR") if all(enc[k] > a[s][k] for k in FOUR)]
    share = [100 * enc[k] / a["Exhaustive"][k] for k in FOUR]
    add("sec6.3-atomic-share", "Section 6.3", "under both measures, with or without the reranker, ENCORE at p=128 ranks above the three baselines "
        "and reaches 89.5 to 93.3% of exhaustive search", ["three", "89.5", "93.3"],
        [word(len(below_all)), min(share), max(share)], ASRC, "derived",
        "ratios of unrounded means: " + ", ".join(f"{x:.2f}" for x in share) + " for nDCG@10 own, + CE, nDCG'@10 own, + CE")
    diff = {s: [p2(100 * enc[k]) - p2(100 * a[s][k]) for k in FOUR] for s in ("PILLAR", "PACMANN", "Tiptoe")}
    add("sec6.3-atomic-gaps", "Section 6.3", "PILLAR comes closest, 1.73 to 3.53 points below, then PACMANN, 4.08 to 6.81 below, and Tiptoe, "
        "7.60 to 11.49 below", ["1.73", "3.53", "4.08", "6.81", "7.60", "11.49"],
        [f(diff[s]) for s in ("PILLAR", "PACMANN", "Tiptoe") for f in (min, max)], ASRC, "derived",
        "differences of the printed cells of Table eval_atomic over nDCG@10 and nDCG'@10, own and + CE")
    record = {c["qid"]: c for c in json.loads((root / "experiments/atomic/figure/candidates.json").read_text(encoding="utf-8"))}
    chosen = fig.select(d, "exact")                                      # PACMANN with every requested record delivered
    assert not fig.compare(record, chosen) and not fig.compare(record, fig.select(d, "pacmann192"))
    shown = {f: [q for ff, q, _ in figman.DISPLAYED if ff == f] for f in ("Fig. 1", "supplementary figure")}
    FSRC = ["experiments/atomic/figure/candidates.json", "experiments/atomic/figure/RECHECK.json", "tools/figures/atomic_examples_check.py"]
    add("sec6.3-atomic-examples", "Section 6.3", "Fig. 1 shows two queries on which only our top image is relevant, in at least one build of every "
        "system (supplementary Fig. shows three more)", ["two", "three"],
        [word(sum(q in chosen for q in shown["Fig. 1"])), word(sum(q in chosen for q in shown["supplementary figure"]))], FSRC, "derived",
        "queries of each figure that meet the selection rule when it is applied again to the released rankings, with PACMANN's "
        "exact-delivery rankings; its Piano-client rankings, on which the run picked the examples, give the same queries and images")
    n_runs = {arm: len([k for k in d["lists"] if re.fullmatch(arm + r"_s\d", k)]) for arm in ("courier_saq2_p128", "pillar_c3", "exact", "tiptoe")}
    for system, arm in (("ENCORE", "courier_saq2_p128"), ("PILLAR", "pillar_c3")):
        n = len(fig.count_relevant_first(d, arm, need=2))
        add(f"sec6.3-atomic-20-of-74-{system.lower()}", "Section 6.3", "ENCORE and PILLAR each rank a relevant image first, in at least two of "
            f"three builds, on 20 of the 74 queries ({system})", ["three", "20", "74"], [word(n_runs[arm]), n, len(d["qids"])],
            ASRC + ["tools/figures/atomic_examples_check.py"], "derived",
            "top image after jina-reranker-m0 reranks the top 32 (ENCORE: SAQ2, p = 128), relevant in at least two of the runs; the "
            "count printed by count_examples.py was not saved by the run and is recomputed here; it does not involve PACMANN")
    labels = {2: "relevant, grade 2", 1: "relevant, grade 1", 0: "not relevant", None: "not judged"}
    for figure, qid, stem in figman.DISPLAYED:
        top1 = chosen[qid]["top1"]
        add(f"fig-atomic-{stem}", "Fig. 1" if figure == "Fig. 1" else "Supplementary figure (C.8)",
            f"{record[qid]['page_title']} / {record[qid]['section_title']}: the frames of ENCORE, PILLAR, PACMANN and Tiptoe",
            FIGURE_LABELS[stem], [labels[top1[s]["grade"]] for s in ("courier", "pillar_c3", "pacmann192", "tiptoe")],
            ["experiments/atomic/figure/DISPLAYED_IMAGES.json"] + FSRC, "measured",
            "NIST grade of each system's top image in its first run where the rule holds, recomputed from the released rankings")
    all12 = [q for q, v in chosen.items() if v["consistency"] == 12]
    displayed = [q for _, q, _ in figman.DISPLAYED]
    supp = shown["supplementary figure"]
    add("figS-atomic-caption", "Supplementary figure (C.8)", "three more AToMiC queries ... on which the top image of ENCORE is judged relevant and "
        "none of the others' is, in all three builds of every system; with the Robotics query of Fig. 1, they are four of the five queries "
        "where this holds in all builds", ["three", "three", "four", "five"],
        [word(len(supp)), word(single(n_runs.values())) if all(chosen[q]["consistency"] == 12 for q in supp) else "not in all builds",
         word(len(set(all12) & set(displayed))), word(len(all12))], FSRC, "derived",
        f"consistency 12 = 4 systems x 3 builds; the fifth query: {[record[q]['page_title'] for q in all12 if q not in displayed]}")

    # ============================================================== Section 6.4 and supplements B, C.4: ColBERTv2
    cited = tnative.reported(root)
    cb = {c: {cfg: p2(mean(tnative.colbert_runs(root, c, cfg))) for cfg in tnative.CONFIGS} for _, c in CORPORA}
    ours = {c: p2(mean(tnative.encore_runs(root, c))) for _, c in CORPORA}
    g1 = {b: colbert_geometry(root, 1, b) for b in (1, 2)}
    lay_file = load(root, f"{CB}/r256/LAYOUT_CHECKS.json")
    lay = lay_file["checks"]
    QSRC = [f"{CB}/x3/per_query/<corpus>__colbert_<config>__run[123].json", "experiments/quality_three_seeds/results/per_query/*__saq2ce__seed*.json"]
    add("sec6.4-colbert-config", "Section 6.4", "two cluster probes per query token and a candidate budget of R=8,192", ["two", "8,192"],
        [word(single(g1[b]["nprobe"] for b in (1, 2))), lay_file["R_old"]], [f"{CB}/x3/geometry/nq_r1_b1.json", f"{CB}/r256/LAYOUT_CHECKS.json"],
        "configured", "the setting as the layout records it; the per-query files name the same setting (configs b1/b2_p2_r8192)")
    add("sec6.4-colbert-published", "Section 6.4", "on the five corpora with a published value, our 2-bit runs at the released budget lie within 0.73 points of it",
        ["five", "0.73"], [word(len(cited)), max(abs(p2(cb[c]["b2_p2_r8192"] - v)) for c, v in cited.items())],
        QSRC[:1] + ["experiments/colbertv2_private/cited/colbertv2_published_beir.json"],
        note="largest absolute difference between the printed 2-bit nDCG@10 at R = 8,192 and the cited value (FEVER, 79.23 against 78.5)")
    lead8 = [lbl for lbl, c in CORPORA if ours[c] > max(cb[c]["b1_p2_r8192"], cb[c]["b2_p2_r8192"])]
    lost8 = [lbl for lbl, c in CORPORA if lbl not in lead8]
    add("sec6.4-colbert-leads", "Section 6.4", "at the released budget ENCORE leads on four corpora and ColBERTv2 on MS MARCO and DBpedia",
        ["four", "MS MARCO", "DBpedia"], [word(len(lead8))] + lost8, QSRC,
        note="printed ENCORE nDCG@10 against the better of the 1- and 2-bit runs at R = 8,192")
    add("sec8-colbert-leads", "Section 8", "ENCORE also scores higher than a private ColBERTv2 protocol on four of the six corpora",
        ["four", "six"], [word(len(lead8)), word(len(CORPORA))], QSRC, note="as sec6.4-colbert-leads")
    rows = tstorage.storage_rows(root)
    tpd = {c: rows[c]["tokens"] / rows[c]["documents"] for _, c in CORPORA}
    ratio1 = {c: tstorage.payload_bytes(rows[c]["tokens"], 1) / rows[c]["courier_saq2_padded_embedding_db_bytes"] for _, c in CORPORA}
    add("sec6.4-colbert-tokens", "Section 6.4", "a document leaves 59.4 to 93.7 tokens behind, depending on the corpus", ["59.4", "93.7"],
        [min(tpd.values()), max(tpd.values())], [f"{CB}/storage/native_storage_data.json"], "measured", "stored tokens / documents of the six indexes")
    add("sec6.4-colbert-payload-ratio", "Section 6.4", "at the cheaper 1-bit setting, the result already occupies 3.24 to 5.12 times our whole "
        "capacity-padded SAQ2 cluster database", ["3.24", "5.12"], [min(ratio1.values()), max(ratio1.values())],
        [f"{CB}/storage/native_storage_data.json"], note="tokens x (4 + 16) bytes over the padded SAQ2 database bytes, unrounded")
    s1 = {b: mean(colbert_three(root, b, "stage1")) for b in (1, 2)}
    enc_s1, enc_s2, enc_total = encore_nq_mib(root)
    tot8 = {b: mean(colbert_three(root, b, "R8192")) for b in (1, 2)}
    tot256 = {b: mean(colbert_three(root, b, "R256")) for b in (1, 2)}
    s2share = {b: g1[b]["stages"]["document_R8192"] for b in (1, 2)}
    SRC_G = [f"{CB}/x3/geometry/nq_r[123]_b[12].json", "experiments/pir_buckets_nq/results/lowbudget_costs (ENCORE, via tools/tables/_cost_raw.py)"]
    add("sec6.4-colbert-stage1", "Section 6.4", "fixed 64 KiB pages ... Reading the token index costs 355.30 MiB at one bit and 578.06 at two, "
        "against 198.75 MiB for our own first stage, so 1.8 and 2.9 times", ["64", "355.30", "578.06", "198.75", "1.8", "2.9"],
        [single(g1[b]["page_bytes"] for b in (1, 2)) / 1024, s1[1], s1[2], enc_s1, s1[1] / enc_s1, s1[2] / enc_s1], SRC_G,
        note="mean over the three builds of Stage-1 buckets x (request + response) / 2^20; ENCORE: 192 cluster buckets at p = 128")
    add("sec6.4-colbert-r8192", "Section 6.4", "at ColBERTv2's released budget of R=8,192 a search costs 4,299.44 and 4,666.20 MiB against our "
        "218.81, 20 and 21 times, but nearly all of the difference is fetching the 8,192 candidates",
        ["8,192", "4,299.44", "4,666.20", "218.81", "20", "21"],
        [lay_file["R_old"], tot8[1], tot8[2], enc_total, tot8[1] / enc_total, tot8[2] / enc_total], SRC_G,
        note="three-build means of the exact per-build totals (the mean of the rounded per-build totals would give 4,666.21 at two "
        "bits); the Stage-2 fetch is " + " and ".join(f"{100 * stage_mib(s2share[b]) / (tot8[b] - enc_total):.1f}%" for b in (1, 2))
        + " of the difference")
    add("sec1-colbert-costs", "Section 1", "reading the token index alone costs 1.8 to 2.9 times the whole first stage of ENCORE, and a search at "
        "ColBERTv2's released candidate budget costs 20 to 21 times a search of ENCORE", ["1.8", "2.9", "20", "21"],
        [s1[1] / enc_s1, s1[2] / enc_s1, tot8[1] / enc_total, tot8[2] / enc_total], SRC_G, note="as sec6.4-colbert-stage1 and -r8192")
    add("sec8-colbert-costs", "Section 8", "on NQ, reading that protocol's token index alone costs 1.8 to 2.9 times what our whole first stage spends",
        ["1.8", "2.9"], [s1[1] / enc_s1, s1[2] / enc_s1], SRC_G, note="as sec6.4-colbert-stage1")
    d256 = {c: p2(cb[c]["b2_p2_r256"] - cb[c]["b2_p2_r8192"]) for _, c in CORPORA}
    lead256 = {cfg: sum(ours[c] > cb[c][cfg] for _, c in CORPORA) for cfg in ("b1_p2_r256", "b2_p2_r256")}
    add("sec6.4-colbert-r256-quality", "Section 6.4", "dropping the 2-bit codec to 256 candidates moves it by -2.40 to 0.00 points and leaves us "
        "ahead on five corpora rather than four", ["256", "-2.40", "0.00", "five", "four"],
        [lay_file["R_new"], min(d256.values()), max(d256.values()), word(lead256["b2_p2_r256"]),
         word(sum(ours[c] > cb[c]["b2_p2_r8192"] for _, c in CORPORA))], QSRC,
        note="printed 2-bit nDCG@10 at R = 256 minus that at R = 8,192 (HotpotQA, Climate-FEVER); counts against the 2-bit runs")
    add("sec6.4-colbert-r256-cost", "Section 6.4", "we rebuilt the layout at 256 and measured 528.44 and 755.70 MiB, still 2.4 and 3.5 times ours, of "
        "which the token index is now 67 and 76%", ["528.44", "755.70", "2.4", "3.5", "67", "76%"],
        [tot256[1], tot256[2], tot256[1] / enc_total, tot256[2] / enc_total, 100 * s1[1] / tot256[1], 100 * s1[2] / tot256[2]], SRC_G,
        note="three-build means; Stage 1 is the same at both budgets")
    add("sec6.4-colbert-r256-lead", "Section 6.4", "at 256 candidates we lead on five corpora under both codecs", ["five"],
        [word(single(lead256.values()))], QSRC, note=f"corpora led at R = 256: {lead256}")
    add("suppB-colbert-page-budget", "Supplement B", "stores each cluster's codes as 64 KiB pages ... a public page budget per search ... (446 pages "
        "at one bit and 722 at two on NQ)", ["64", "446", "722"],
        [single(g1[b]["page_bytes"] for b in (1, 2)) / 1024, g1[1]["fixed_page_batch_nprobe2"], g1[2]["fixed_page_batch_nprobe2"]],
        [f"{CB}/x3/geometry/nq_r1_b1.json", f"{CB}/x3/geometry/nq_r1_b2.json"], "measured",
        "first build (codebook seed 20260915, the same as the single-build campaign): sum of the largest per-cell page counts over "
        "the 64 probed cells (two probes for each of 32 query tokens)")
    inp = {c: load(root, f"{CB}/x3/{c}/run1/INPUTS.json")["model"] for _, c in CORPORA}
    add("suppC4-colbert-settings", "Supplement C.4", "128-dimensional token embeddings, documents capped at 180 tokens on MS MARCO and 300 elsewhere, "
        "queries at 32 except 64 on Climate-FEVER", ["128", "180", "300", "32", "64"],
        [single(v["dim"] for v in inp.values()), inp["msmarco"]["doc_maxlen"], single(inp[c]["doc_maxlen"] for _, c in CORPORA if c != "msmarco"),
         single(inp[c]["query_maxlen"] for _, c in CORPORA if c != "climate-fever"), inp["climate-fever"]["query_maxlen"]],
        [f"{CB}/x3/<corpus>/run1/INPUTS.json"], "configured",
        f"model {inp['nq']['model']} at revision {inp['nq']['revision']}; settings recorded by the first build of every corpus")
    add("suppC4-colbert-published-values", "Supplement C.4", "its published BEIR nDCG@10 values are 56.2, 66.7, 78.5, 17.6 and 44.6",
        ["56.2", "66.7", "78.5", "17.6", "44.6"], [cited[c] for c in ("nq", "hotpotqa", "fever", "climate-fever", "dbpedia")],
        ["experiments/colbertv2_private/cited/colbertv2_published_beir.json"], "cited", "Santhanam et al., NAACL 2022, Table 5(a)")
    st = {b: g1[b]["stages"] for b in (1, 2)}
    add("suppC4-colbert-page", "Supplement C.4", "each 64 KiB page has an 8-byte header", ["64", "8"],
        [single(g1[b]["page_bytes"] for b in (1, 2)) / 1024, single(g1[b]["page_header_bytes"] for b in (1, 2))],
        [f"{CB}/x3/geometry/nq_r1_b1.json", f"{CB}/x3/geometry/nq_r1_b2.json"], "configured", "the page format as the layout records it")
    n_builds = {b: len(list((root / f"{CB}/x3/geometry").glob(f"nq_r[0-9]_b{b}.json"))) for b in (1, 2)}
    add("suppC4-colbert-buckets", "Supplement C.4", "At NQ, two cluster probes/token and T_q=32, the first of the three index builds produces "
        "669/1,083 Stage 1 buckets ... Stage 2 uses 12,288 buckets at R=8,192, and Stage 3 uses 15 for K=10",
        ["two", "32", "three", "669", "1,083", "12,288", "8,192", "15", "10"],
        [word(single(g1[b]["nprobe"] for b in (1, 2))), lay_file["query_maxlen"], word(single(n_builds.values())),
         st[1]["cluster"]["geometry"]["buckets"], st[2]["cluster"]["geometry"]["buckets"],
         single(st[b]["document_R8192"]["geometry"]["buckets"] for b in (1, 2)), lay_file["R_old"],
         single(st[b]["text"]["geometry"]["buckets"] for b in (1, 2)), lay_file["topK"]],
        [f"{CB}/x3/geometry/nq_r1_b[12].json", f"{CB}/r256/LAYOUT_CHECKS.json"], "measured", "ceil(1.5 x batch) of the page budget, R and K")
    smib = [stage_mib(x) for b in (1, 2) for x in (st[b]["cluster"], st[b]["document_R8192"], st[b]["text"])]
    add("suppC4-colbert-stage-mib", "Supplement C.4", "those stages account for 339.73, 3,936.00 and 8.14 MiB per search at one bit, and 549.96, "
        "4,080.00 and 8.14 at two", ["339.73", "3,936.00", "8.14", "549.96", "4,080.00", "8.14"], smib,
        [f"{CB}/x3/geometry/nq_r1_b[12].json", f"{CB}/pir_r8192/native_b[12]_p2_R8192_*_COMPLETE.json"],
        note="buckets x measured request + response bytes of one bucket of each shape")
    req = {b: sum(x["geometry"]["buckets"] for x in (st[b]["cluster"], st[b]["document_R8192"], st[b]["text"])) for b in (1, 2)}
    key = single(x["key_bytes"] for b in (1, 2) for x in st[b].values())
    add("suppC4-colbert-keys", "Supplement C.4", "a 96 KiB fresh key rides on each of the 12,972 and 13,386 requests, 1,216.13 and 1,254.94 MiB of the totals",
        ["96", "12,972", "13,386", "1,216.13", "1,254.94"], [key / 1024, req[1], req[2], req[1] * key / MIB, req[2] * key / MIB],
        [f"{CB}/x3/geometry/nq_r1_b[12].json"], note="the key is a prefix of each request (r256/TOTALS.json key_bytes_note); "
        "1,216.125 MiB exactly at one bit, printed rounded half up")
    totals = load(root, f"{CB}/r256/TOTALS.json")["report"]
    docs = [c for c in lay if c["stage"] == "document"]
    complete = load(root, f"{CB}/r256/results/COMPLETE.json")
    resp256 = {c["case"]: c["results"]["payload_bytes"]["response_bytes"]["mean"] for c in complete["cases"]}
    resp8192 = {b: load(root, f"{CB}/pir_r8192/native_b{b}_p2_R8192_document_COMPLETE.json")["results"]["payload_bytes"]["response_bytes"]["mean"]
                for b in (1, 2)}
    req256 = {c["results"]["payload_bytes"]["request_bytes"]["mean"] for c in complete["cases"]}
    add("suppC4-colbert-r256-shapes", "Supplement C.4", "Stage 2 there uses 384 buckets of 21,277 records against 12,288 buckets of 746, so its request "
        "grows from 311,296 to 425,984 bytes while its response is unchanged", ["384", "21,277", "12,288", "746", "311,296", "425,984", "unchanged"],
        [single(c["buckets_R256"] for c in docs), single(c["R256"]["records"] for c in docs), single(c["buckets_R8192"] for c in docs),
         single(c["R8192"]["records"] for c in docs), single(st[b]["document_R8192"]["request_bytes"] for b in (1, 2)), single(req256),
         "unchanged" if [resp256[f"native_b{b}_p2_R256_document"] for b in (1, 2)] == [resp8192[1], resp8192[2]] else "changed"],
        [f"{CB}/r256/LAYOUT_CHECKS.json", f"{CB}/r256/results/COMPLETE.json", f"{CB}/pir_r8192/native_b[12]_p2_R8192_document_COMPLETE.json"],
        "measured", "responses: " + ", ".join(f"{resp8192[b]:,} B at {b} bit(s)" for b in (1, 2)) + " at both budgets")
    add("suppC4-colbert-r256-first-build", "Supplement C.4", "the per-search totals are 512.87 and 727.61 MiB rather than the 471 and 686 ...",
        ["512.87", "727.61"], [totals["1"]["total_R256"]["bytes"] / MIB, totals["2"]["total_R256"]["bytes"] / MIB],
        [f"{CB}/r256/TOTALS.json"], note="first build, the measured per-bucket sizes of the rebuilt layout times its bucket counts")
    add("suppC4-colbert-r256-prediction", "Supplement C.4", "... rather than the 471 and 686 that holding the shapes fixed would predict",
        ["471", "686"], [totals["1"]["paper_estimate_recomputed"]["bytes"] / MIB, totals["2"]["paper_estimate_recomputed"]["bytes"] / MIB],
        [f"{CB}/r256/TOTALS.json"], "modelled",
        "first build; a prediction, not a run: the R = 8,192 Stage-2 shape (2,048-row requests) kept, with 384 buckets")
    b3 = {b: mean(colbert_three(root, b, "buckets")) for b in (1, 2)}
    add("suppC4-colbert-three-builds", "Supplement C.4", "over the three builds the Stage 1 bucket counts average 699.7 and 1,138.3, and the per-search "
        "totals are 4,299.44 and 4,666.20 MiB at R=8,192 and 528.44 and 755.70 MiB at R=256",
        ["699.7", "1,138.3", "4,299.44", "4,666.20", "528.44", "755.70"], [b3[1], b3[2], tot8[1], tot8[2], tot256[1], tot256[2]],
        [f"{CB}/x3/geometry/nq_r[123]_b[12].json"])
    identical = all(c["identical_to_R8192"] for c in lay if c["stage"] in ("cluster", "text"))
    parity = [sum(t["whole_response_field_parity"] and t["record_byte_parity"] for t in c["results"]["trials"]) for c in complete["cases"]]
    ntrials = {len(c["results"]["trials"]) for c in complete["cases"]}
    add("suppC4-colbert-gate", "Supplement C.4", "we confirmed their directories and record counts are bit-identical, and the correctness gate passed 91 "
        "of 91 field-parity and byte-equality checks per configuration", ["bit-identical", "91", "91"],
        ["bit-identical" if identical else "different", single(parity), single(ntrials)],
        [f"{CB}/r256/LAYOUT_CHECKS.json", f"{CB}/r256/results/COMPLETE.json"], "measured",
        "Stage-1 and Stage-3 directories recomputed at R = 256 equal those at R = 8,192 (LAYOUT_CHECKS: Stage 1 at both codecs, "
        "Stage 3 at one bit); 91 trials per R = 256 document configuration (one warmup and 90 measured), each with whole-response "
        "field parity and record byte parity")

    # ============================================================== Section 6.4, supplement C.5, LateOn
    lat = {c: {b: p2(mean(tlateon.lateon_runs_ndcg(root, c, b))) for b in (1, 2)} for _, c in CORPORA}
    dl = {c: p2(lat[c][2] - ours[c]) for _, c in CORPORA}
    LSRC = [f"{LO}/x3/results/<corpus>_b<bits>_run<r>.json", "experiments/quality_three_seeds/results/per_query/*__saq2ce__seed*.json"]
    near = max(abs(dl[c]) for c in ("nq", "hotpotqa", "msmarco"))
    add("sec6.4-lateon-quality", "Section 6.4", "at two bits it ranks above ENCORE on FEVER and DBpedia, by 2.87 and 2.37 nDCG, below us on "
        "Climate-FEVER by 5.83, and within 1.5 points of us on NQ, HotpotQA and MS MARCO", ["2.87", "2.37", "5.83", "1.5"],
        [dl["fever"], dl["dbpedia"], -dl["climate-fever"], 1.5 if near <= 1.5 else near], LSRC,
        note=f"differences of the printed cells; 'within 1.5' holds (largest {near:.2f}, HotpotQA); unrounded: "
        + ", ".join(f"{c} {mean(tlateon.lateon_runs_ndcg(root, c, 2)) - mean(tlateon.encore_runs_ndcg(root, c)):+.3f}" for _, c in CORPORA))
    above = [c for _, c in CORPORA if dl[c] > 0]
    add("sec1-lateon-quality", "Section 1", "LateOn scores 0.78 to 2.87 nDCG@10 points above ENCORE on five of the six corpora and 5.83 below on the sixth",
        ["0.78", "2.87", "five", "six", "5.83"], [min(dl[c] for c in above), max(dl[c] for c in above), word(len(above)), word(len(CORPORA)),
        -min(dl.values())], LSRC, note="differences of the printed cells at two bits")
    one = {c: tlateon.single_build(root, c) for _, c in CORPORA}
    pay = {c: one[c]["payload_bytes"] / tlateon.encore_db_bytes(root, c) for _, c in CORPORA}
    idx = {c: one[c]["index_bytes"] / tlateon.encore_db_bytes(root, c) for _, c in CORPORA}
    add("sec8-lateon", "Section 8", "LateOn ranks at or above ENCORE on five of the six corpora and holds six to eleven times the data to do it",
        ["five", "six", "six", "eleven"], [word(sum(dl[c] >= 0 for _, c in CORPORA)), word(len(CORPORA)), word(round(min(pay.values()))),
        word(round(max(pay.values())))], LSRC + [f"{LO}/allcorpora_0923/results/<corpus>_b2.json", f"{CB}/storage/native_storage_data.json"],
        note=f"2-bit payload over ENCORE's padded SAQ2 database: {min(pay.values()):.2f} to {max(pay.values()):.2f}, rounded to whole numbers")
    add("sec6.4-lateon-volume", "Section 6.4", "LateOn's 2-bit payload is 6.5 to 11.0 times our SAQ2 cluster database and its index 15.6 to 26.3 times",
        ["6.5", "11.0", "15.6", "26.3"], [min(pay.values()), max(pay.values()), min(idx.values()), max(idx.values())],
        [f"{LO}/allcorpora_0923/results/<corpus>_b2.json", f"{CB}/storage/native_storage_data.json"], note="ratios of bytes, unrounded")
    p8, b8 = lateon_padded_totals(root, 2, 8)
    p2_, b2_ = lateon_padded_totals(root, 2, 2)
    logs = [f"experiments/lateon/logs/x3/{c}/search_{w}_r{r}_b{b}.log" for _, c in CORPORA for w in ("A", "B") for r in (1, 2, 3) for b in (1, 2)]
    search = re.findall(r'"n_ivf_probe": (\d+), "n_full_scores": (\d+)', "".join(text(root, f) for f in logs if (root / f).is_file()))
    probe, full = map(int, single(search))
    LPSRC = [f"{LO}/x3/results/b2/nq/geometry_s2026091[567]_b2.json", f"{LO}/x3/results/B2_TABLE_quality.json"]
    add("sec6.4-lateon-padded-ratios", "Section 6.4", "with a padded page layout built for it, a search on NQ at its default of eight cluster probes per "
        "token and R=8,192 costs ... 26.58 times our 218.81 MiB (... 21.61 times, at two probes)", ["eight", "8,192", "26.58", "218.81", "21.61"],
        [word(probe), full, mean(p8) / enc_total, enc_total, mean(p2_) / enc_total],
        LPSRC + ["experiments/lateon/logs/x3/<corpus>/search_*.log (n_ivf_probe, n_full_scores of every shard search)"],
        note=f"three codec seeds; every one of the {len(search)} shard searches of the quality runs logged n_ivf_probe {probe} and "
        f"n_full_scores {full}")
    add("sec6.4-lateon-padded-totals", "Section 6.4", "costs 5,815.72 MiB ... (4,728.33 MiB ... at two probes)", ["5,815.72", "4,728.33"],
        [mean(p8), mean(p2_)], LPSRC, "derived",
        f"mean over the three codec seeds of [buckets x (311,296 + 221,184) + 12,288 x (311,296 + 36,864) + 15 x (557,056 + 12,288)] "
        f"bytes / 2^20 with Stage-1 buckets {b8} (eight probes) and {b2_} (two probes): {mean(p8):.8f} and {mean(p2_):.8f} MiB, "
        f"the means the run itself stored (corpora.nq.summary of B2_TABLE_quality.json); they round to {mean(p8):.2f} and "
        f"{mean(p2_):.2f}.")
    ins = load(root, f"{LO}/pir_layout_0924/work/index_nq/INPUTS.json")["model"]
    cfg = ins["config_sentence_transformers"]
    add("suppC5-lateon-model", "Supplement C.5", "it emits 128-dimensional token vectors at a document length of 300 and a query length of 32",
        ["128", "300", "32"], [ins["dim"], cfg["document_length"], cfg["query_length"]], [f"{LO}/pir_layout_0924/work/index_nq/INPUTS.json"],
        "configured", f"model {ins['model']}, snapshot {ins['snapshot'].rsplit('/', 1)[-1]}, config_sentence_transformers.json as recorded")
    tpd_l = {c: one[c]["tokens"] / one[c]["documents"] for _, c in CORPORA}
    add("suppC5-lateon-tokens", "Supplement C.5", "it stores 65.7 to 111.7 tokens per document across the six corpora, 266M on NQ and 627M on MS MARCO",
        ["65.7", "111.7", "266M", "627M"], [min(tpd_l.values()), max(tpd_l.values()), f"{round(one['nq']['tokens'] / 1e6)}M",
        f"{round(one['msmarco']['tokens'] / 1e6)}M"], [f"{LO}/allcorpora_0923/results/<corpus>_b2.json"], "measured",
        "the three later builds store the same token counts (table_lateon.py checks it)")
    d1 = p2(lat["climate-fever"][1] - ours["climate-fever"])
    add("suppC5-lateon-diffs", "Supplement C.5", "LateOn minus ENCORE SAQ2 at two bits: +2.87 FEVER, +2.37 DBpedia, -5.83 Climate-FEVER, +0.78 NQ, "
        "+1.45 HotpotQA, +1.03 MS MARCO; at one bit LateOn loses Climate-FEVER by 8.81 points",
        ["+2.87", "+2.37", "-5.83", "+0.78", "+1.45", "+1.03", "8.81"],
        [dl["fever"], dl["dbpedia"], dl["climate-fever"], dl["nq"], dl["hotpotqa"], dl["msmarco"], -d1], LSRC,
        note="differences of the printed cells; the unrounded one-bit difference is "
        f"{mean(tlateon.lateon_runs_ndcg(root, 'climate-fever', 1)) - mean(tlateon.encore_runs_ndcg(root, 'climate-fever')):+.3f}")
    full_shards = []
    for _, c in CORPORA:
        infos = [load(root, p.relative_to(root)) for p in sorted((root / f"{LO}/x3/work/{c}/run1").glob("shardinfo_b2_*.json"))]
        last = max(i["shard"] for i in infos)
        full_shards += [i["documents"] for i in infos if i["shard"] != last]
    beyond = sorted({p.parent.name for p in (root / f"{LO}/allcorpora_0923/work").glob("*/shardinfo_b2_*.json")})
    add("suppC5-lateon-shards", "Supplement C.5", "each corpus is indexed as independent shards of about 425,000 to 450,000 documents ... For the five "
        "corpora beyond NQ no full index was ever resident: the column sums per-shard measurements", ["425,000", "450,000", "five"],
        [min(full_shards), max(full_shards), word(len(beyond)) if "nq" not in beyond else str(beyond)],
        [f"{LO}/x3/work/<corpus>/run1/shardinfo_b2_*.json", f"{LO}/allcorpora_0923/work/<corpus>/shardinfo_b2_*.json"], "measured",
        f"every shard but the last of each corpus (the last holds the remainder); the five: {beyond}, built only as shards in the "
        "single-build run whose index column the table prints")
    proto = "experiments/lateon/logs/nq_prototype_0923/lateon"
    stall = [int(x) for f in ("index_lowmem.log", "index_once6.log") for x in re.findall(r'"done": (\d+)', text(root, f"{proto}/{f}"))]
    oom = all("OutOfMemoryError" in text(root, f"{proto}/{f}") for f in ("index_lowmem.log", "index_once6.log"))
    add("suppC5-lateon-single-index", "Supplement C.5", "a single index stalled past 1.35M documents", ["1.35M"], [f"{max(stall) / 1e6:.2f}M"],
        [f"{proto}/index_lowmem.log", f"{proto}/index_once6.log"], "measured",
        f"last progress line of the two one-index attempts on NQ; both logs then end with a CUDA out-of-memory error ({oom}) while "
        "adding the next 450,000 documents, so the attempt failed rather than stalled")
    free = float(re.search(r"START climate-fever .*\| free=([\d.]+) GiB", text(root, "experiments/lateon/logs/allcorpora_0923/climate-fever/driver.log")).group(1))
    cf_index = tlateon.single_build(root, "climate-fever")["index_bytes"] / GIB
    add("suppC5-lateon-free-space", "Supplement C.5", "Climate-FEVER's 2-bit index alone is larger than the free space the run started with",
        ["larger"], ["larger" if cf_index > free else "not larger"],
        ["experiments/lateon/logs/allcorpora_0923/climate-fever/driver.log", f"{LO}/allcorpora_0923/results/climate-fever_b2.json"], "measured",
        f"2-bit index {cf_index:.2f} GiB (sum of its shards) against free={free:.2f} GiB on the START line of the driver log")
    kshard = {tlateon.lateon_run(root, c, b, r)["k_per_shard"] for _, c in CORPORA for b in (1, 2) for r in (1, 2, 3)}
    kshard |= {tlateon.single_build(root, c, b)["k_per_shard"] for _, c in CORPORA for b in (1, 2)}
    add("suppC5-lateon-top100", "Supplement C.5", "retrieval takes the top 100 from every shard and merges them by MaxSim score", ["100"],
        [single(kshard)], [f"{LO}/x3/results/<corpus>_b<bits>_run<r>.json", f"{LO}/allcorpora_0923/results/<corpus>_b<bits>.json"],
        "configured", "k_per_shard as every result file records it")
    seeds = {load(root, p.relative_to(root))["seed_effective"] for r in (1, 2, 3)
             for p in (root / f"{LO}/x3/work/nq/run{r}").glob("shardinfo_b*_*.json")}
    add("suppC5-lateon-three-builds", "Supplement C.5", "the reported quality averages three independent index builds", ["three"],
        [word(single(len(v) for v in lo_seeds.values()))], [f"{LO}/x3/work/<corpus>/run[123]/shardinfo_*.json"], "measured",
        f"PLAID seeds of the shard builds: {sorted(seeds)} (NQ; the same on every corpus)")
    gap = {c: one[c]["index_bytes"] / one[c]["payload_bytes"] for _, c in CORPORA}
    far = max(gap.values(), key=lambda x: abs(x - 2.4))
    add("suppC5-lateon-index-over-payload", "Supplement C.5", "the gap between the two columns, a factor of about 2.4 at two bits", ["2.4"], [far],
        [f"{LO}/allcorpora_0923/results/<corpus>_b2.json"], note=f"index / payload bytes over the six corpora, {min(gap.values()):.3f} to "
        f"{max(gap.values()):.3f}; the value checked is the one farthest from 2.4")

    # ============================================================== supplements C.4 and C.6, RAGtime-PIANO and Piano on our layout
    audit = load(root, f"{RT}/piano_on_cluster_layout/audit/VERIFIED.json")
    assert audit["status"] == "PASS"
    nq = {}
    for r in audit["rows"]:
        if r["dataset"] == "nq":
            nq.setdefault(r["representation"], []).append(r)
    for rep in nq.values():
        assert len(rep) == 3 and len({(r["hint_bytes"], r["streamed_db_bytes"], r["epoch_queries"], r["N"]) for r in rep}) == 1
    saq2 = nq["SAQ2"][0]
    p_nq = quality.selected_p(root, "nq")
    PSRC = [f"{RT}/piano_on_cluster_layout/audit/VERIFIED.json", f"{RT}/piano_on_cluster_layout/RESULTS.json"]
    add("suppC4-piano-on-cluster", "Supplement C.4", "applying Piano to our own padded cluster database would give hints of 0.97, 1.69 and 21.25 GiB for "
        "SAQ1, SAQ2 and FP32 on NQ, allowing 532 accesses per epoch", ["0.97", "1.69", "21.25", "532"],
        [nq["SAQ1"][0]["hint_bytes"] / GIB, saq2["hint_bytes"] / GIB, nq["FP32"][0]["hint_bytes"] / GIB, single(r["epoch_queries"] for v in nq.values() for r in v)],
        PSRC, "measured", "the official Piano client on 4,096 padded cluster records of each representation, three repetitions; hint "
        "= the client's Local Storage Size; cross-checked by cost.py (c4-piano-on-ours), which derives the same hints as arithmetic "
        "over the RAGtime-PIANO client's set sizes")
    add("suppC6-cluster-records", "Supplement C.6", "ENCORE packs a padded cluster into one record, 4,096 of them on NQ, and Piano would hold a 1.69 GiB "
        "hint against a 0.91 GiB database, enough for about four searches per epoch", ["4,096", "1.69", "0.91", "four"],
        [saq2["N"], saq2["hint_bytes"] / GIB, saq2["streamed_db_bytes"] / GIB, word(round(saq2["epoch_queries"] / p_nq))], PSRC,
        note=f"database = the streamed SAQ2 records; {saq2['epoch_queries']} accesses per epoch / p = {p_nq} cluster records per search "
        f"= {saq2['epoch_queries'] / p_nq:.2f}")
    big, small = tragtime.client_report(root, "nqscale"), tragtime.client_report(root, "n1m")
    add("suppC6-ragtime-records", "Supplement C.6", "RAGtime-PIANO stores one record per vector, 2.68M of them ... its hint stays small, 2.34 GiB against a "
        "20.46 GiB database", ["2.68M", "2.34", "20.46"], [f"{big['n'] / 1e6:.2f}M", big["storage_mib"] / 1024, big["n"] * big["entry_bytes"] / GIB],
        [f"{RT}/nqscale/client.log", f"{RT}/nqscale/server.log"], "measured",
        "the client's Local Storage Size line (its MB = 2^20 bytes); database = DBSize x the server's Entry Size")
    add("suppC6-ragtime-paper-layout", "Supplement C.6", "the 4,096 clusters and 100 cluster probes its own paper uses; its own evaluation is at 65,000 documents",
        ["4,096", "100", "65,000"], [4096, 100, 65000], ["RAGtime-PIANO paper (januszewicz2026ragtime)"], "cited",
        "configuration and corpus size of the RAGtime-PIANO evaluation, taken from that paper (januszewicz2026ragtime), not measured here")
    fetch = 100 * big["n"] / 4096
    add("suppC6-ragtime-projection", "Supplement C.6", "a search asks for roughly 65,500 records against the 24,238 an epoch allows: it spends nearly three "
        "epochs on one search", ["65,500", "three"], [round(fetch, -2), word(round(fetch / big["budget"]))],
        [f"{RT}/nqscale/client.log"], "modelled", f"a projection, not a measured search: 100 probes x {big['n']:,} / 4,096 records "
        f"= {fetch:,.1f} requests (the cluster layout of the RAGtime-PIANO paper applied to NQ) = {fetch / big['budget']:.2f} epochs "
        f"of {big['budget']:,} accesses")
    add("suppC6-ragtime-epoch", "Supplement C.6", "against the 24,238 an epoch allows ... each re-streaming that database in 45.9 s, where we take "
        "about four searches from one", ["24,238", "45.9", "four"],
        [big["budget"], big["setup_ms"] / 1000, word(round(saq2["epoch_queries"] / p_nq))], [f"{RT}/nqscale/client.log"] + PSRC,
        note=f"the client's totalQueryNum and Setup Phase time at n = {big['n']:,} (measured); four = "
             f"{saq2['epoch_queries']} accesses per epoch on our cluster layout / p = {p_nq} cluster records per search")
    width = {tragtime.client_report(root, n)["entry_bytes"] for n in ("gate4096", "n1m", "nqscale")}
    add("suppC6-record-width", "Supplement C.6; Table S14 caption", "one record per vector at its fixed 8 KiB record width", ["8"],
        [single(width) / 1024], [f"{RT}/gate4096/server.log", f"{RT}/n1m/server.log", f"{RT}/nqscale/server.log"], "measured",
        "Entry Size the server prints at every size")
    add("suppC6-768-doubles", "Supplement C.6", "the client's vector path decodes a record as 768 double-precision values", ["768"], [768],
        ["third-party source: the RAGtime-PIANO client (client_new.go) at the pinned commit; not part of this repository"], "cited",
        "a property of the released third-party code, read in its source, not measured and not a paper citation; 768 x 8 bytes "
        "fit the 8,192-byte record")
    gates = {n: load(root, f"{RT}/{n}/GATE.json") for n in ("gate4096", "n1m", "nqscale")}
    sizes = {n: tragtime.client_report(root, n)["n"] for n in gates}
    add("suppC6-gate", "Supplement C.6", "at n=4,096, 1,048,576 and 2,681,468, all twenty requested records matched byte for byte",
        ["4,096", "1,048,576", "2,681,468", "twenty"],
        [sizes["gate4096"], sizes["n1m"], sizes["nqscale"], word(single(g["matched"] for g in gates.values()))],
        [f"{RT}/{n}/GATE.json" for n in gates] + [f"{RT}/{n}/client.log" for n in gates], "measured",
        f"requested / recovered / matched: {[(g['requested'], g['recovered'], g['matched']) for g in gates.values()]}; "
        "src/ragtime_gate.py compares every recovered record with the generated source")
    over = load(root, f"{RT}/gate_overflow/GATE.json")
    olog = tragtime.client_report(root, "gate_overflow")
    finished = re.findall(r"Finish Online Phase with (\d+) queries", text(root, f"{RT}/gate_overflow/client.log"))
    assert over["requested"] - over["matched"] == over["requested"] - over["recovered"]        # every recovered record correct
    add("suppC6-overflow", "Supplement C.6", "at n=4,096, whose epoch allows 532 accesses, a list of 700 indices returned 532 correct records and the client "
        "reported normal completion, dropping the remaining 168", ["4,096", "532", "700", "532", "168"],
        [olog["n"], olog["budget"], over["requested"], over["matched"], over["requested"] - over["recovered"]],
        [f"{RT}/gate_overflow/GATE.json", f"{RT}/gate_overflow/client.log"], "measured",
        f"the client logs 'Finish Online Phase with {finished[-1]} queries' and no error")
    ratio = {k: sorted(r["client_peak_rss_bytes"] for r in v)[1] / v[0]["hint_bytes"] for k, v in nq.items()}
    add("suppC6-rss", "Supplement C.6", "at the larger size the measured resident set is 5.01 GiB, 2.14 times that hint, in line with the 2.16 to 2.18 we "
        "observed on our cluster layout", ["5.01", "2.14", "2.16", "2.18"],
        [big["peak_kib"] / 2 ** 20, big["peak_kib"] * 1024 / big["hint_bytes"], min(ratio.values()), max(ratio.values())],
        [f"{RT}/nqscale/time_rss.log", f"{RT}/nqscale/client.log"] + PSRC, "derived",
        "Maximum resident set size of /usr/bin/time over the client's hint; cluster layout: MEDIAN over three repetitions of the "
        "client peak RSS over the hint, NQ, " + ", ".join(f"{k} {v:.4f}" for k, v in sorted(ratio.items()))
        + "; the means over the repetitions are " + ", ".join(f"{k} {mean(r['client_peak_rss_bytes'] for r in v) / v[0]['hint_bytes']:.4f}"
                                                         for k, v in sorted(nq.items())) + ", all 2.17")
    patch = text(root, "experiments/ragtime_piano/patch/transport_limit.diff").splitlines()
    minus = [ln for ln in patch if ln.startswith("-") and not ln.startswith("---")]
    plus = [ln for ln in patch if ln.startswith("+") and not ln.startswith("+++")]
    constant = lambda ln: math.prod(int(x) for x in re.search(r":= ([\d *]+)$", ln).group(1).split("*"))   # "12 * 1024 * 1024"
    old, new = single(constant(ln) for ln in minus), single(constant(ln) for ln in plus)
    chunk = re.search(r"([\d,]+)-byte setup chunk", text(root, "experiments/ragtime_piano/src/ragtime/run_nq_mod.sh")).group(1)
    launch = {n: text(root, f"{RT}/{n}_launch.log") for n in ("n1m", "nqscale")}
    add("suppC6-transport", "Supplement C.6", "the released build completes setup at the smaller size unmodified, and fails at the larger one",
        ["completes", "fails"],
        ["completes" if "client exit 0" in launch["n1m"] else "fails", "fails" if "client exit 1" in launch["nqscale"] else "completes"],
        [f"{RT}/n1m_launch.log", f"{RT}/nqscale_launch.log"], "measured",
        "exit codes of the released client at both sizes (n1m_launch.log: client exit 0; nqscale_launch.log: client exit 1); "
        "the launch logs do not say where the larger run failed")
    add("suppC6-transport-chunk", "Supplement C.6", "inside its own transport layer, attempting a 16,471,425-byte chunk",
        ["16,471,425"], [int(chunk.replace(",", ""))], ["experiments/ragtime_piano/src/ragtime/run_nq_mod.sh (comment)"], "recorded",
        "read from a comment of the as-run script, not from a raw file: the client and server logs of the failed "
        "released-build run were removed when run_nq_mod.sh reran the case in the same folder, and no log of this "
        "repository shows the chunk size or the failing call")
    add("suppC6-transport-limit", "Supplement C.6", "against a 12,582,912-byte limit. We raised that constant to 96 MiB in both binaries, changing two lines",
        ["12,582,912", "96", "two"], [old, new / MIB, word(len(minus))], ["experiments/ragtime_piano/patch/transport_limit.diff"],
        "configured", "12 x 1024 x 1024 and 96 x 1024 x 1024 are the two constants of the patch, one line in each binary")
    add("tabS14-caption-transport", "Table S14 caption", "The larger size needed the transport constant raised from 12 to 96 MiB", ["12", "96"],
        [old / MIB, new / MIB], ["experiments/ragtime_piano/patch/transport_limit.diff"], "configured")
    occ = big["n"] / 4096
    cap = single(r["config"]["cluster_capacity"] for r in load(root, f"{RT}/piano_on_cluster_layout/RESULTS.json") if r["config"]["dataset"] == "nq")
    assert cap == math.ceil(1.5 * big["n"] / 4096)
    add("suppC6-occupancy", "Supplement C.6", "the mean occupancy those give on NQ, 654.7 vectors per cluster, rather than our capacity-padded 982",
        ["654.7", "982"], [occ, cap], [f"{RT}/nqscale/client.log", f"{RT}/piano_on_cluster_layout/RESULTS.json"],
        note="2,681,468 / 4,096; ENCORE's capacity ceil(1.5 N / L) as recorded for the padded layout")
    add("tabS14-budget-formula", "Table S14 caption", "Budget: accesses per hint epoch, floor(sqrt(n) ln n)", ["14,195", "24,238"],
        [math.floor(math.sqrt(small["n"]) * math.log(small["n"])), math.floor(math.sqrt(big["n"]) * math.log(big["n"]))],
        [f"{RT}/n1m/client.log", f"{RT}/nqscale/client.log"], note=f"the formula of the caption at the two n; the client logs totalQueryNum "
        f"{small['budget']} and {big['budget']}")
    return out
