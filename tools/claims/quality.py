"""Numbers in the running text about ENCORE's own quality: the 400-query results, the bit sweep, operating-point
selection, capacity-constrained clustering, first-stage storage, the full splits and the development/test study.

Written for the artifact release; it is not part of any measured pipeline.

Sources (all inside this repository):
    experiments/quality_three_seeds      three builds, 400 queries: per-query cells (core scope; extended scope with the
                                         p and R sweeps)
    experiments/bit_sweep_full_split     three builds: bit sweep and full evaluation splits (per query)
    experiments/reranker_ladder          three cross-encoder sizes on the candidates of the first build
    experiments/dev_test_selection       the separate development/test selection study
    experiments/storage_accounting       codec inventories (entry bytes, capacity)
    experiments/miracl/results/L16384.json   the MIRACL row of Table 2
    data/queries                         query identifier lists

Conventions, as the paper uses them:
  * a quality number is the mean over the three builds of the mean over the queries, times 100;
  * a difference or a range of such numbers in the text is taken between the printed two-decimal means (the same
    convention as the Delta columns of the supplementary tables); where the unrounded difference rounds otherwise,
    the note of the claim says so;
  * "at least x%" prints a lower bound truncated, not rounded, to one decimal.

Full splits: the numbers come from tools/tables/table_fullsplit.py, which reads the per-query files of the three builds.
"""
import hashlib
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tables"))
import _quality_raw as raw  # noqa: E402
import table_development_inline as devtest  # noqa: E402
import table_fullsplit as fullsplit  # noqa: E402
import table_storage as storage  # noqa: E402

CELLS = "experiments/quality_three_seeds/results/cells/*/*__core.json"
EXT = "experiments/quality_three_seeds/results/cells/*/*__extended.json.gz (checked against results/TABLES_extended.json)"
BITS = "experiments/bit_sweep_full_split/results/bits/*/*__bits.json"
FULLSRC = "experiments/bit_sweep_full_split/results/work/full/*/*/scores/results.json.gz"
MIRACL = "experiments/miracl/results/L16384.json"
TOL_RULE = 0.5                                                               # the 0.5-point tolerance of the selection rule


def m3(root, corpus, selector, scorer="ce17m", metric="ndcg_at10", policy=raw.CAP):
    return raw.mean(raw.core3(root, corpus, selector, scorer, metric, policy))


def bit_mean(root, corpus, b, metric):
    values = raw.core3(root, corpus, "saq_b" + b, "ce17m", metric) if b in ("1", "2") else raw.bits3(root, corpus, b, metric)
    return raw.mean(values)


# ------------------------------------------------------------------------------------------------ operating point
def select(values, allowed):
    """The rule of Section 6.2: the smallest tested p whose MRR@10 and nDCG@10 are both within 0.5 points of the best
    values among the allowed p. values: {p: (mrr, ndcg)}. (The as-run script falls back to the smallest maximum
    regret when no p is within the tolerance of both; the best p itself always is, so the fallback never applies.)"""
    best = [max(values[p][k] for p in allowed) for k in (0, 1)]
    return min(p for p in allowed if all(best[k] - values[p][k] <= TOL_RULE + 1e-10 for k in (0, 1)))


def probe_values(root, corpus, seed=None):
    """FP32 + cross-encoder at R = 32 for every tested p: {p: (MRR@10, nDCG@10)} of one build, or the three-build mean."""
    out = {}
    for p in raw.GRID:
        per_seed = [raw.sweep3(root, corpus, "exact_fp32", p, 32, m) for m in ("mrr_at10", "ndcg_at10")]
        out[p] = tuple(v[seed - 1] if seed else raw.mean(v) for v in per_seed)
    return out


def selection(root, seed=None):
    """{corpus: (p with the cap p <= 128, p without the cap)} on one build (seed 1, 2, 3) or on the three-build means."""
    capped = [p for p in raw.GRID if p <= 128]
    return {c: (select(probe_values(root, c, seed), capped), select(probe_values(root, c, seed), raw.GRID)) for c in raw.CORPORA}


# ------------------------------------------------------------------------------------------------ query lists
def query_lists(root):
    """Lengths of the query lists, after checking the rules that define them."""
    q = Path(root) / "data/queries"
    out = {}
    for c in raw.CORPORA:
        full, selected = raw.load(q / f"beir_{c}_full.json"), raw.load(q / f"beir_{c}_selected400.json")
        assert full == sorted(full) and len(set(full)) == len(full)
        assert selected == [full[int(j * len(full) / 400)] for j in range(400)], c     # positions floor(j * Nq / 400)
        assert selected == raw.selection_queries(root, c)                               # the queries the 400-query runs scored
        out[c] = (len(full), len(selected))
    for c in ("nq", "hotpotqa", "climate-fever"):
        full, selected = raw.load(q / f"beir_{c}_full.json"), set(raw.load(q / f"beir_{c}_selected400.json"))
        dev, test = raw.load(q / f"devtest_{c}_development200.json"), raw.load(q / f"devtest_{c}_test200.json")
        # the further 400 queries: the queries outside the selected 400, ordered by this hash; first 200 development, next 200 test
        order = sorted((x for x in full if x not in selected),
                       key=lambda x: hashlib.sha256(f"fresh-followup-20260917-v1:{c}:{x}".encode()).hexdigest())
        assert dev == order[:200] and test == order[200:400], c
        assert raw.load(q / f"devtest_{c}_all400.json") == dev + test and not selected & set(dev + test)
        out["devtest_" + c] = (len(dev + test), len(dev), len(test))
    return out


# ------------------------------------------------------------------------------------------------ the claims
def claims(root):
    root = Path(root)
    C = raw.CORPORA
    out = []

    def add(cid, where, text, printed, computed, source, kind="derived", note=""):
        out.append(dict(id=cid, where=where, text=text, printed=printed, computed=computed, kind=kind, source=source, note=note))

    # ---- bit budget on NQ (abstract, introduction, Section 6.2)
    ann1, ann4 = bit_mean(root, "nq", "1", "ann_top10_agreement"), bit_mean(root, "nq", "4", "ann_top10_agreement")
    nq_bits = [raw.r2(bit_mean(root, "nq", b, "ndcg_at10")) for b in ("1", "1.5", "2", "3", "4")]
    spread = raw.r2(max(nq_bits) - min(nq_bits))
    for cid, where in (("abs-nq-ann-1-to-4-bits", "Abstract"), ("sec1-nq-ann-1-to-4-bits", "Section 1")):
        add(cid, where, "on NQ, one to four bits per dimension: ANN Recall@10 from 73.4% to 90.0%", ["73.4", "90.0"], [ann1, ann4],
            [CELLS, BITS], "measured", "ANN Recall@10 = ann_top10_agreement of the scoring script")
        add(cid.replace("ann", "ndcg-move"), where, "... and moves final nDCG@10 by at most 0.75 points", ["0.75"], [spread], [CELLS, BITS],
            note="largest minus smallest printed nDCG@10 of NQ over 1, 1.5, 2, 3 and 4 bits (61.29 at 3 bits, 60.54 at 1 bit)")
    add("sec6.2-nq-ann-1-to-4-bits", "Section 6.2", "ANN Recall@10 from 73.40% to 89.97%, while nDCG@10 stays between 60.54 and 61.29",
        ["73.40", "89.97", "60.54", "61.29"], [ann1, ann4, min(nq_bits), max(nq_bits)], [CELLS, BITS], "measured")

    # ---- storage (abstract, introduction, Section 6.2, conclusion)
    sizes = {c: storage.sizes(root, c) for c in C}                           # (SAQ1 entry, SAQ2 entry, FP32 bytes, SAQ2 bytes)
    ratio = [sizes[c][2] / sizes[c][3] for c in C]
    inv = "experiments/storage_accounting/results/codecs/*/b2_INVENTORY.json"
    for cid, where, text in (("abs-storage-reduction", "Abstract", "With two bits, the first-stage database is 12.6--13.0 times smaller than at full precision"),
                             ("sec1-storage-reduction", "Section 1", "Two-bit records are 12.6 to 13.0 times smaller than full-precision ones"),
                             ("sec8-storage-reduction", "Section 8", "reducing its padded cluster database by 12.6--13.0 times")):
        add(cid, where, text, ["12.6", "13.0"], [min(ratio), max(ratio)], [inv],
            note="capacity-padded cluster database, FP32 over SAQ2, smallest and largest of the six BEIR corpora")
    add("sec6.2-entry-bytes", "Section 6.2", "a SAQ2 entry takes 236--244 bytes ..., against 3,076 for FP32, shrinking the padded cluster database 12.6--13.0 times",
        [236, 244, 3076, "12.6", "13.0"], [min(s[1] for s in sizes.values()), max(s[1] for s in sizes.values()), storage.FP32_ENTRY, min(ratio), max(ratio)],
        [inv], note="FP32 entry = 768 four-byte floats + a four-byte identifier")

    # ---- Table 2 ratios and comparisons
    miracl = raw.load(root / MIRACL)
    dev, mp = miracl["per_seed"]["dev"], miracl["selected_p"]
    miracl_saq2 = 100 * raw.mean(dev[f"saq_b2_p{mp}"][s]["ce_ndcg10"] for s in "123")
    miracl_esti = 100 * raw.mean(dev[f"saq_b2_p{mp}"][s]["own_ndcg10"] for s in "123")
    miracl_exh = 100 * dev["exhaustive_fp32"]["0"]["own_ndcg10"]
    saq2 = {c: m3(root, c, "saq_b2") for c in C}
    fp32 = {c: m3(root, c, "exact_fp32") for c in C}
    esti = {c: m3(root, c, "saq_b2", "estimator_only") for c in C}
    exh = {c: m3(root, c, "exhaustive", "bi_encoder") for c in C}
    share = [100 * saq2[c] / exh[c] for c in C] + [100 * miracl_saq2 / miracl_exh]
    add("abs-share-of-exhaustive", "Abstract", "ENCORE reaches 94--109% of the nDCG@10 of non-private exhaustive search on the seven text corpora",
        [94, 109], [min(share), max(share)], [CELLS, MIRACL],
        note="SAQ2 with the cross-encoder over exhaustive FP32 search without a cross-encoder; MS MARCO lowest, Climate-FEVER highest")
    add("sec1-nq-ndcg-crecall", "Section 1", "ENCORE reaches 61.24 [nDCG@10 on NQ]; its 32 candidates hold 84.04% of the judged-relevant documents",
        ["61.24", "84.04"], [saq2["nq"], m3(root, "nq", "saq_b2", metric="qrels_candidate_recall")], [CELLS], "measured")
    higher = [raw.LABEL[c] for c in C if raw.r2(saq2[c]) > raw.r2(exh[c])] + (["MIRACL"] if raw.r2(miracl_saq2) > raw.r2(miracl_exh) else [])
    add("sec6.2-above-exhaustive", "Section 6.2", "On NQ, HotpotQA and Climate-FEVER the reranked result scores higher than exhaustive vector search, and lower on the other four",
        ["NQ, HotpotQA, Climate-FEVER", 4], [", ".join(higher), 7 - len(higher)], [CELLS, MIRACL])
    loss_ndcg = max(raw.r2(raw.r2(fp32[c]) - raw.r2(saq2[c])) for c in C)
    loss_mrr = max(raw.r2(raw.r2(m3(root, c, "exact_fp32", metric="mrr_at10")) - raw.r2(m3(root, c, "saq_b2", metric="mrr_at10"))) for c in C)
    add("sec6.2-saq2-loss", "Section 6.2", "Compared with FP32, SAQ2 loses at most 0.33 points of nDCG@10 and 0.62 points of MRR@10",
        ["0.33", "0.62"], [loss_ndcg, loss_mrr], [CELLS], note="differences of printed means; nDCG: Climate-FEVER, MRR: DBpedia")
    half = [raw.r2(raw.r2(fp32[c]) - raw.r2(bit_mean(root, c, "0.5", "ndcg_at10"))) for c in C]
    add("sec6.2-half-bit-loss", "Section 6.2", "at 0.5 bits, nDCG@10 drops by 1.5--10.6 points on the six corpora", ["1.5", "10.6"], [min(half), max(half)],
        [CELLS, BITS], note="FP32 minus SAQ at 0.5 bits, differences of printed means; MS MARCO smallest, HotpotQA largest")
    gain = {c: raw.r2(raw.r2(saq2[c]) - raw.r2(esti[c])) for c in C}
    gain["miracl"] = raw.r2(raw.r2(miracl_saq2) - raw.r2(miracl_esti))
    others = [v for c, v in gain.items() if c != "msmarco"]
    add("sec6.2-ce-gain", "Section 6.2", "the cross-encoder raises nDCG@10 by 1.78--7.27 points over the Stage 1 ranking alone on six corpora, and changes it by -0.09 points on MS MARCO",
        ["1.78", "7.27", "-0.09"], [min(others), max(others), gain["msmarco"]], [CELLS, MIRACL],
        note="differences of printed means; the six corpora are the seven text corpora without MS MARCO (MIRACL: +5.07); "
             "the unrounded FEVER difference is 1.79")
    retention = [100 * raw.r2(saq2[c]) / raw.r2(fp32[c]) for c in C]       # ratio of the printed means
    add("suppC.2-min-retention", "Supplement C.2", "The SAQ2-versus-FP32 minimum retention, computed from the three-seed means, is 99.19%",
        ["99.19"], [min(retention)], [CELLS], note="Climate-FEVER, ratio of the printed means 40.20 / 40.53; the ratio of the unrounded "
        f"means is {min(100 * saq2[c] / fp32[c] for c in C):.2f}%")

    # ---- probe sweep and operating point (Section 6.2)
    p_ndcg = {(c, p): raw.r2(raw.mean(raw.sweep3(root, c, "exact_fp32", p, 32, "ndcg_at10"))) for c in ("nq", "hotpotqa") for p in raw.GRID}
    add("sec6.2-p-1-to-128", "Section 6.2", "raising p from 1 to 128 improves nDCG@10 from 27.43 to 61.28 on NQ and from 25.57 to 76.56 on HotpotQA",
        ["27.43", "61.28", "25.57", "76.56"], [p_ndcg["nq", 1], p_ndcg["nq", 128], p_ndcg["hotpotqa", 1], p_ndcg["hotpotqa", 128]], [EXT], "measured")
    doublings = ((64, 128), (128, 256), (256, 512))
    unrounded = [raw.mean(raw.sweep3(root, "nq", "exact_fp32", b, 32, "ndcg_at10")) - raw.mean(raw.sweep3(root, "nq", "exact_fp32", a, 32, "ndcg_at10"))
                 for a, b in doublings]
    add("sec6.2-p-doubling", "Section 6.2", "on NQ, doubling p from 64 to 128, 128 to 256 and 256 to 512 improves nDCG@10 by only 1.97, 1.33 and 0.67 points",
        ["1.97", "1.33", "0.67"], [raw.r2(p_ndcg["nq", b] - p_ndcg["nq", a]) for a, b in doublings], [EXT],
        note="differences of printed means; the unrounded differences are " + ", ".join(f"{u:.4f}" for u in unrounded))
    first, mean3 = selection(root, 1), selection(root)
    for c in C:                                                              # what the runs used, and what the as-run record of the first build says
        assert first[c][0] == raw.selected_p(root, c)
    asrun = raw.load(root / "experiments/storage_accounting/results/r32_extract.json")["datasets"]
    assert all(asrun[c]["selected_p"] == first[c][0] and asrun[c]["selection"]["unrestricted"]["p"] == first[c][1] for c in C)
    add("sec6.2-selected-p", "Section 6.2", "p <= 128, smallest tested p within 0.5 points of the best MRR and nDCG@10, first clustering seed: p=128 on NQ, HotpotQA, FEVER and DBpedia, p=64 on MS MARCO and Climate-FEVER",
        [128, 128, 64, 128, 64, 128], [first[c][0] for c in C], [EXT, "experiments/storage_accounting/results/r32_extract.json"],
        note="order NQ, HotpotQA, MS MARCO, FEVER, Climate-FEVER, DBpedia; rule applied to the first build. On the three-build means "
             "the same rule gives " + ", ".join(str(mean3[c][0]) for c in C) + " (MS MARCO and FEVER would take p=100)")
    larger = sum(mean3[c][1] > first[c][0] for c in C)
    larger_first = sum(first[c][1] > first[c][0] for c in C)
    stays = [raw.LABEL[c] for c in C if not first[c][1] > first[c][0]]
    add("sec6.2-uncapped-p", "Section 6.2", "without the cap, every corpus selects a larger p (supplementary Table S1)",
        ["every"], ["every" if larger == 6 else f"{larger} of 6"],
        [EXT, "experiments/storage_accounting/results/r32_extract.json"],
        note="the rule without the cap on the three-build means that the cited Table S1 prints: "
             + ", ".join(f"{raw.LABEL[c]} {mean3[c][1]}" for c in C) + " against the capped " + ", ".join(str(first[c][0]) for c in C)
             + f". On the first build alone, which the capped selection used, {larger_first} of 6 select a larger p ("
             + ", ".join(stays) + " keeps the capped value)")
    train = {int(p): (100 * v["ce_mrr10"], 100 * v["ce_ndcg10"]) for p, v in miracl["selection"]["values"].items()}
    add("sec6.2-miracl-p", "Section 6.2", "By the same rule we select p=128 on MIRACL, on 400 of its training queries", [128, 400],
        [select(train, sorted(train)), int(miracl["selection"]["queries"].split()[0])], [MIRACL],
        note="tested p on the training queries: " + ", ".join(map(str, sorted(train))) + "; first build")

    # ---- candidate budget (Section 6.2)
    r32 = {c: raw.r2(raw.mean(raw.sweep3(root, c, "saq_b2", 128, 32, "ndcg_at10"))) for c in C}
    r256 = {c: raw.r2(raw.mean(raw.sweep3(root, c, "saq_b2", 128, 256, "ndcg_at10"))) for c in C}
    add("sec6.2-r-256", "Section 6.2", "At p=128 with SAQ2, increasing R from 32 to 256 lowers nDCG@10 on five of six corpora; HotpotQA gains 2.65 points",
        [5, "2.65"], [sum(r256[c] < r32[c] for c in C), raw.r2(r256["hotpotqa"] - r32["hotpotqa"])], [EXT])
    add("sec6.2-eight-times", "Section 6.2", "retrieving eight times fewer candidate documents and scoring eight times fewer pairs", [8], [256 / 32],
        [EXT], "configured", "R = 256 over R = 32, the two candidate budgets of the runs")

    # ---- capacity-constrained assignment (Section 5.3, Section 6.1, Supplement C.4)
    heads = {c: [raw.core(root, c, s)[0]["assignment"] for s in (1, 2, 3)] for c in C}
    widest = [raw.mean(a["raw"]["max_over_mean"] for a in heads[c]) for c in C]
    moved = [100 * raw.mean(a[raw.CAP]["spill_fraction"] for a in heads[c]) for c in C]
    padded = [a[raw.CAP]["L"] * a[raw.CAP]["cap"] / a[raw.CAP]["N"] for c in C for a in heads[c]]
    assert all(a[raw.CAP]["cap"] == math.ceil(1.5 * a[raw.CAP]["N"] / a[raw.CAP]["L"]) and a[raw.CAP]["max"] <= a[raw.CAP]["cap"]
               for c in C for a in heads[c])
    fallbacks = sum(a[raw.CAP]["fallback_count"] for c in C for a in heads[c])
    add("sec5.3-largest-cluster", "Section 5.3", "padding every cluster to the largest one would make the padded cluster database 4.0--7.2 times its unpadded size",
        ["4.0", "7.2"], [min(widest), max(widest)], [CELLS], note="largest cluster over mean cluster under nearest-centroid assignment, mean of the three builds; MS MARCO smallest, Climate-FEVER largest")
    add("sec5.3-capacity-factor", "Section 5.3", "The padded cluster database is then 1.5 times the original", ["1.5", "1.5"], [min(padded), max(padded)], [CELLS],
        note="L * c / N with c = ceil(1.5 N / L), smallest and largest over the 18 builds")
    add("sec5.3-moved", "Section 5.3", "5.0--8.7% of the documents leave their nearest centroid", ["5.0", "8.7"], [min(moved), max(moved)], [CELLS], "measured",
        "mean of the three builds; NQ smallest, HotpotQA largest")
    mfall = [raw.load(root / f"experiments/miracl/results/builds/L{miracl['L']}/s{s}/BUILD.json")["assignment"]["fallback_count"]
             for s in miracl["seeds"]]
    add("suppC.4-moved", "Supplement C.4", "On the six BEIR corpora, capacity-bounded assignment moved 5.04--8.73% of documents off their nearest centroid and never needed a fallback beyond their 64 nearest centroids; MIRACL needed one",
        ["5.04", "8.73", "never", "needed"],
        [min(moved), max(moved), "never" if fallbacks == 0 else str(fallbacks), "needed" if any(m > 0 for m in mfall) else "never"],
        [CELLS, "experiments/miracl/results/builds/L16384/s*/BUILD.json"], "measured",
        "the six BEIR corpora: fallback_count summed over their 18 builds; MIRACL's three builds record "
        f"fallback_count {', '.join(map(str, mfall))} (no free cluster among the 64 nearest centroids, then the most similar free centroid)")
    unb_saq2 = [raw.r2(raw.r2(saq2[c]) - raw.r2(m3(root, c, "saq_b2", policy="raw"))) for c in C]
    unb_fp32 = [raw.r2(raw.r2(fp32[c]) - raw.r2(m3(root, c, "exact_fp32", policy="raw"))) for c in C]
    add("sec5.3-capacity-ndcg", "Section 5.3", "the final nDCG@10 moves by at most 0.25 points against the unconstrained assignment at the same p and R on all six corpora",
        ["0.25"], [max(abs(v) for v in unb_saq2)], [CELLS], note="SAQ2 with the cross-encoder, constrained minus unconstrained, differences of printed means: "
        + ", ".join(f"{v:+.2f}" for v in unb_saq2))
    add("sec6.1-capacity-ndcg-fp32", "Section 6.1", "this capacity constraint changes nDCG@10 by -0.25 to +0.06 points across the six BEIR corpora when using FP32 embeddings",
        ["-0.25", "0.06"], [min(unb_fp32), max(unb_fp32)], [CELLS], note="differences of printed means: " + ", ".join(f"{v:+.2f}" for v in unb_fp32))
    add("sec6.1-clusters", "Section 6.1", "We use L=4,096 centroids, and L=16,384 on MIRACL", [4096, 16384],
        [heads["nq"][0][raw.CAP]["L"], miracl["L"]], [CELLS, MIRACL], "configured", "L as the builds record it")

    # ---- query sets (Section 6.1, Section 6.2, Supplement C.3)
    q = query_lists(root)
    add("sec6.1-400-queries", "Section 6.1", "400 queries per corpus, at positions floor(j*Nq/400) of the sorted labeled query identifiers; DBpedia's split is exactly 400 queries; MIRACL uses all 799 development queries",
        [400, 400, 799], [max(v[1] for c, v in q.items() if c in C), q["dbpedia"][0], miracl["NQ"]], ["data/queries/beir_*", MIRACL], "measured",
        "the rule is checked against the stored lists of all six corpora")
    add("sec6.2-all-queries", "Section 6.2", "On all 26,438 evaluation queries", [26438], [sum(q[c][0] for c in C)], ["data/queries/beir_*_full.json"], "measured")
    add("suppC.3-further-queries", "Supplement C.3", "400 further queries on NQ, HotpotQA and Climate-FEVER, disjoint from the main 400-query subsets and split into 200 development and 200 test queries",
        [400, 200, 200], list(q["devtest_nq"]), ["data/queries/devtest_*"], "measured",
        "same for the three corpora; the lists are the queries outside the selected 400 ordered by sha256('fresh-followup-20260917-v1:<corpus>:<id>')")

    # ---- full splits (Section 6.2, Section 8, Supplement C.3)
    rows = dict(fullsplit.expected(root))                                    # label -> [queries, FP32, SAQ2, Delta_CE, SAQ2 without selection]
    six = [raw.LABEL[c] for c in C]
    full_loss = max(raw.r2(raw.r2(rows[x][1]) - raw.r2(rows[x][2])) for x in six)
    for cid, where in (("sec6.2-full-saq2-loss", "Section 6.2"), ("suppC.3-full-saq2-loss", "Supplement C.3")):
        add(cid, where, "on all evaluation queries SAQ2 loses at most 0.35 nDCG@10 points against FP32", ["0.35"], [full_loss], [FULLSRC, CELLS],
            note="difference of printed means, HotpotQA")
    add("sec6.2-full-ce-gain", "Section 6.2", "the cross-encoder raises nDCG@10 on all six corpora (by 1.63 points on MS MARCO)", [6, "1.63"],
        [sum(rows[x][3] > 0 for x in six), rows["MS MARCO"][3]], [FULLSRC, CELLS])
    add("suppC.3-msmarco-ce", "Supplement C.3", "on MS MARCO, its change of -0.09 points on the subset becomes +1.63", ["-0.09", "1.63"],
        [gain["msmarco"], rows["MS MARCO"][3]], [FULLSRC, CELLS])
    full_ret = min(100 * raw.r2(rows[x][2]) / raw.r2(rows[x][1]) for x in six)
    add("sec8-retention", "Section 8", "a nominal 2-bit representation preserves at least 99.1% of the matched FP32 pipeline's nDCG on our 400-query subsets, and 99.5% over the full evaluation splits",
        ["99.1", "99.5"], [math.floor(10 * min(retention)) / 10, math.floor(10 * full_ret) / 10], [CELLS, FULLSRC],
        note=f"lower bounds truncated to one decimal: {min(retention):.3f}% (Climate-FEVER, 400 queries) and {full_ret:.3f}% (HotpotQA, full split)")
    held = max(abs(raw.r2(raw.r2(rows[x][4]) - raw.r2(rows[x][2]))) for x in six if rows[x][4] is not None)
    for cid, where in (("sec6.2-full-without-selection", "Section 6.2"), ("suppC.3-full-without-selection", "Supplement C.3")):
        add(cid, where, "removing the 400 queries used for selection changes SAQ2 by at most 0.80 points", ["0.80"], [held], [FULLSRC],
            note="difference of printed means, Climate-FEVER (43.26 - 42.46); DBpedia has no queries outside the selection")

    # ---- reranker ladder (Section 6.5)
    ladder = raw.load(root / "experiments/reranker_ladder/results/nq/ladder.json")["models"]
    add("sec6.5-ladder-nq", "Section 6.5", "on NQ, with the candidates of our first clustering seed, the 17M model reaches 61.65 and a 400M one 67.98",
        ["61.65", "67.98"], [100 * raw.mean(x["ndcg_at10"] for x in ladder[s]["per_query"]) for s in ("17m", "400m")],
        ["experiments/reranker_ladder/results/nq/ladder.json"], "measured", "one build; 61.65 is also the first-build SAQ2 value of the three-build run")

    # ---- development/test study (Supplement C.3)
    def contrast(corpus, other, metric):
        p, R, bit = devtest.frozen(root, corpus)
        chosen = devtest.test_row(root, corpus, devtest.selector_of(bit), p, R)["per_query"]
        ref = devtest.test_row(root, corpus, *other(p, R))["per_query"]
        return 100 * raw.mean(chosen[x][metric] - ref[x][metric] for x in chosen)

    dts = ["experiments/dev_test_selection/results/*/TEST/results.json", "experiments/dev_test_selection/results/*/FROZEN_DECISION.json"]
    add("suppC.3-nq-contrast", "Supplement C.3", "On NQ the selected setting has 7.00 points lower candidate recall and 1.85 points higher nDCG than FP32 at p=512, R=256",
        ["7.00", "1.85"], [-contrast("nq", lambda p, R: ("exact_fp32", 512, 256), "qrels_candidate_recall"),
                           contrast("nq", lambda p, R: ("exact_fp32", 512, 256), "ndcg_at10")], dts,
        note="mean over the 200 test queries of the per-query difference (not a difference of printed means: 59.96 - 58.10 would print 1.86)")
    add("suppC.3-hotpotqa-contrast", "Supplement C.3", "HotpotQA's selected SAQ2 setting loses 0.93 points nDCG to its matched FP32 setting", ["0.93"],
        [-contrast("hotpotqa", lambda p, R: ("exact_fp32", p, R), "ndcg_at10")], dts, note="mean per-query difference on the 200 test queries, FP32 at the same p and R")
    cf = raw.load(root / "experiments/dev_test_selection/results/climate-fever/FROZEN_DECISION.json")
    add("suppC.3-climate-fever-fp32", "Supplement C.3", "Climate-FEVER retains FP32 because neither compressed budget meets the development criterion",
        ["FP32"], ["FP32" if cf["bit"] == 32 and not cf["compressed_choice_feasible"] else f"{cf['bit']} bits"], dts[1:], "measured",
        "bit = 32 and compressed_choice_feasible = false in the frozen decision")

    # ---- the SAQ correction (Section 6.1, Supplement C.4)
    patch = (root / "experiments/quality_three_seeds/src/published_build/saq_onebit_fix/patch.diff").read_text(encoding="utf-8").splitlines()
    removed = [x[1:].strip() for x in patch if x.startswith("-") and not x.startswith("---")]
    added = [x[1:].strip() for x in patch if x.startswith("+") and not x.startswith("+++")]
    add("suppC.4-saq-correction", "Supplement C.4", "The SAQ encoder correction is at its 1-bit guard, from num_bits_ > 1 to num_bits_ > 0 (Section 6.1: a one-line correction)",
        ["if (num_bits_ > 1) {", "if (num_bits_ > 0) {", 1], [removed[0], added[0], len(removed)],
        ["experiments/quality_three_seeds/src/published_build/saq_onebit_fix/patch.diff"], "configured",
        "the diff against saqlib/quantization/caq/caq_encoder.hpp of SAQ commit 2163ebcedd0ad9c9f4de326e6ca7a860f9eafe52: one line removed, one added")
    return out
