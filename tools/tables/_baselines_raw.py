"""Readers for the raw result files of the text baselines (Tiptoe, PACMANN, PILLAR) and of the two ENCORE rows.

Written for the artifact release; it is not part of any measured pipeline.

Shared by tools/tables/table_baselines_new.py, tools/tables/table_baselines_768.py and tools/claims/baselines_text.py.
Only file reading and the two averaging steps live here; everything else is written out in the module that prints
the number.

How a quality cell is formed (the same for every system):
    per run   = 100 x mean over the queries of the per-query value (400 queries per BEIR corpus, 799 on MIRACL)
    cell      = mean over the three runs
A "run" is a k-means seed for Tiptoe (1234, 1235, 1236), a graph-walk seed for PACMANN (1, 2, 3), a clustered order
for PILLAR, and a build (clustering seed, assignment permutation, SAQ seed) for ENCORE.

Files (paths relative to the repository root; the scoring scripts that wrote them are in the src/ folders):
    ARMS.json            one scoring process of score_x3.py: per arm, per query nDCG@10 and MRR@10 of the system's own
                         ranking (own_per_query), the share of the judged-relevant documents among its first 32
                         (cand_recall_per_query) and nDCG@10 after the cross-encoder reranked those 32 (ce17m_per_query)
    *_PILLAR_QUALITY*.json  pl_score.py: per clustered order, the query means of the same three quantities
    cells/*__core.json   ENCORE, one build: per query nDCG@10 and qrels candidate recall
    L16384.json          ENCORE on MIRACL: per seed, the query means
"""
import json
import re
import statistics as st
from pathlib import Path

TIPTOE = "experiments/baselines_tiptoe"
PACMANN = "experiments/baselines_pacmann"
PILLAR = "experiments/baselines_pillar"
MIRACL = "experiments/miracl"
QUALITY = "experiments/quality_three_seeds"
COMM = "experiments/communication_as_designed"

BEIR6 = ("nq", "dbpedia", "hotpotqa", "fever", "climate-fever", "msmarco")          # column order of Table 3
TEXT7 = BEIR6 + ("miracl",)
NAME = {"nq": "NQ", "dbpedia": "DBpedia", "hotpotqa": "HotpotQA", "fever": "FEVER", "climate-fever": "Climate-FEVER",
        "msmarco": "MS MARCO", "miracl": "MIRACL"}
ENCORE_TAGS = ("pub_s1", "leg_s2", "leg_s3")     # the three ENCORE builds; PILLAR's adaptation uses their clustered orders
MIB, GIB = 2 ** 20, 2 ** 30


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def mean3(values):
    values = list(values)
    assert len(values) == 3, len(values)
    return st.mean(values)


# ------------------------------------------------------------------------------------------------ ARMS.json (score_x3.py)
def arm_values(arms, arm, queries):
    """Per-run values of one arm, recomputed from its per-query entries: own nDCG@10, own MRR@10, Crecall@32 and
    nDCG@10 after the cross-encoder, all x100."""
    a = arms[arm]
    own, rec, ce = a["own_per_query"], a["cand_recall_per_query"], a["ce17m_per_query"]
    assert len(own) == len(rec) == len(ce) == queries == arms["_meta"]["queries"], (arm, len(own))
    assert arms["_meta"]["R"] == 32 and arms["_meta"]["model"] == "cross-encoder/ettin-reranker-17m-v1"
    return dict(ndcg=100 * st.mean(v["ndcg_at10"] for v in own.values()),
                mrr=100 * st.mean(v["mrr_at10"] for v in own.values()),
                crec=100 * st.mean(rec.values()),
                ce=100 * st.mean(v["ndcg_at10"] for v in ce.values()))


def arms_runs(path, pattern, queries):
    """The three runs of one system in one ARMS.json; pattern has one {} for the run number."""
    arms = load(path)
    return [arm_values(arms, pattern.format(s), queries) for s in (1, 2, 3)]


def n_queries(corpus):
    return 799 if corpus == "miracl" else 400


def tiptoe_released(root, corpus):
    q = n_queries(corpus)
    if corpus == "nq":
        return arms_runs(root / TIPTOE / "results/released_saq1img_1103/released/quality/ARMS.json", "tiptoe_s{}", q)
    if corpus == "miracl":
        return arms_runs(root / MIRACL / "results/base/rel/quality_tt/ARMS.json", "tiptoe_s{}", q)
    return arms_runs(root / TIPTOE / "results/released_beir5_1103" / corpus / "quality/ARMS.json", "tiptoe_s{}", q)


def tiptoe_adapted(root, corpus):
    q = n_queries(corpus)
    if corpus == "miracl":
        return arms_runs(root / MIRACL / "results/base/ad/quality_tt/ARMS.json", "tiptoe_s{}", q)
    return arms_runs(root / TIPTOE / "results/seeds_pacimg_1103" / corpus / "quality/ARMS.json", "tiptoe_s{}", q)


def pacmann_released(root, corpus):
    q = n_queries(corpus)
    if corpus == "nq":
        return arms_runs(root / PACMANN / "results/released_saq1img_1103/released/quality/ARMS.json", "pacmann_s{}", q)
    if corpus == "miracl":
        return arms_runs(root / MIRACL / "results/base/rel/quality_pac/ARMS.json", "pacmann_s{}", q)
    return arms_runs(root / PACMANN / "results/released_beir5_1103" / corpus / "quality/ARMS.json", "pacmann_s{}", q)


def pacmann_exact(root, corpus, delivery="exact"):
    """PACMANN adaptation at PCA-192 on one text workload. delivery = "exact": every requested record delivered (the rows
    of the main table); "priv": the same walks through the corrected Piano client, scored in the same process."""
    return arms_runs(root / PACMANN / "results/pacmann_exact_1119/quality" / corpus / "ARMS.json", delivery + "_s{}", n_queries(corpus))


def pacmann_piano(root, corpus, dim):
    """PACMANN adaptation with the corrected Piano client, as first scored (dim = 192 or 768; six BEIR corpora, and
    192 on MIRACL)."""
    if corpus == "nq":
        return arms_runs(root / PACMANN / "results/baseline_x3_0927/quality/ARMS.json", f"p{dim}" + "_s{}", 400)
    if corpus == "msmarco":
        return arms_runs(root / PACMANN / "results/msmarco_baselines_1103/quality/ARMS.json", f"pac{dim}" + "_s{}", 400)
    if corpus == "miracl":
        assert dim == 192
        return arms_runs(root / MIRACL / "results/base/ad/quality_pac/ARMS.json", "pac192_s{}", 799)
    return arms_runs(root / PACMANN / "results/beir4_baselines_1103" / corpus / "quality/ARMS.json", f"pac{dim}" + "_s{}", 400)


# ------------------------------------------------------------------------------------------------ PILLAR (pl_score.py)
def pillar_runs(root, corpus, variant, config="tree_C3_qstar"):
    """The three clustered orders of one PILLAR variant on one corpus, x100. variant: "minilm" (released-style row),
    "denseon192" (adaptation), "denseon768" (768-dimensional variant), "bin" (Bin structure, our embeddings at PCA-192;
    config then names the Bin variant, e.g. bin_beta3_t2500, which has one run)."""
    if corpus == "miracl":
        f = {"minilm": "miracl_PILLAR_QUALITY_minilm_tree.json", "denseon192": "miracl_PILLAR_QUALITY_denseon192_tree.json"}[variant]
        data = load(root / MIRACL / "results/base/pillar/results" / f)
    else:
        f = {"minilm": "_minilm", "denseon192": "_denseon192_tree", "denseon768": "", "bin": "_denseon192_bin"}[variant]
        data = load(root / PILLAR / "results/pillar_cmp_1104/results" / f"{corpus}_PILLAR_QUALITY{f}.json")
    if variant == "bin":
        rows = [data["per_variant"][config]]
    else:
        tags = ("s1", "s2", "s3") if variant == "minilm" else ENCORE_TAGS
        rows = [data["per_variant"][f"{config}_{t}"] for t in tags]
    return [dict(ndcg=100 * r["own"]["ndcg_at10"], mrr=100 * r["own"]["mrr_at10"], crec=100 * r["own"]["qrels_candidate_recall"],
                 ce=100 * r["17m"]["ndcg_at10"], pool=r["mean_pool"]) for r in rows]


# ------------------------------------------------------------------------------------------------ ENCORE
def encore_runs(root, corpus, bits):
    """ENCORE with SAQ at `bits` bits per dimension, cross-encoder on the first 32 candidates, at the selected p."""
    if corpus == "miracl":
        d = load(root / MIRACL / "results/L16384.json")
        per = d["per_seed"]["dev"][f"saq_b{bits}_p{d['selected_p']}"]
        return [dict(ce=100 * per[str(s)]["ce_ndcg10"], crec=100 * per[str(s)]["crecall32"]) for s in (1, 2, 3)]
    out = []
    for tag in ENCORE_TAGS:
        cell = load(root / QUALITY / "results/cells" / corpus / f"{corpus}__{tag}__core.json")
        want = f"strict_cap1.5__saq_b{bits}__p{cell['selected_p']}"
        rows = [r for r in cell["results"] if r["config"] == want and r["scorer"] == "ce17m" and r["R"] == 32]
        assert len(rows) == 1 and len(rows[0]["per_query"]) == 400, (corpus, tag, want)
        pq = rows[0]["per_query"].values()
        out.append(dict(ce=100 * st.mean(v["ndcg_at10"] for v in pq), crec=100 * st.mean(v["qrels_candidate_recall"] for v in pq)))
    return out


def exhaustive_ndcg(root, corpus):
    """nDCG@10 (x100) of non-private exhaustive search with the same encoder: the 10 nearest neighbours of the query among
    all documents by FP32 similarity, no reranker."""
    if corpus == "miracl":
        return 100 * load(root / MIRACL / "results/L16384.json")["summary"]["dev"]["exhaustive_fp32"]["own_ndcg10"]
    values = []
    for tag in ENCORE_TAGS:   # the same list in each of the three cell files
        cell = load(root / QUALITY / "results/cells" / corpus / f"{corpus}__{tag}__core.json")
        rows = [r for r in cell["results"] if r["config"] == "exhaustive_fp32_whole_corpus"]
        assert len(rows) == 1 and len(rows[0]["per_query"]) == 400
        values.append(100 * st.mean(v["ndcg_at10"] for v in rows[0]["per_query"].values()))
    assert max(values) - min(values) < 1e-9, (corpus, values)
    return values[0]


def documents(root, corpus):
    """Corpus size as the runs recorded it."""
    if corpus == "miracl":
        return load(root / MIRACL / "results/data/CONVERT.json")["N"]
    return load(root / TIPTOE / "results/seeds_pacimg_1103" / corpus / "tiptoe_s1/inputs/COMPLETE.json")["documents"]


# ------------------------------------------------------------------------------------------------ PACMANN counters
def search_log_counters(path):
    """The record counters PACMANN's search binary prints at the end of a run: requested records (20 steps x 3 paths x
    32 neighbours per query), records it obtained, and its own success rate."""
    text = Path(path).read_text(encoding="utf-8")
    total = int(re.search(r"Total query number:\s+(\d+)", text).group(1))
    ok = int(re.search(r"Successful query number:\s+(\d+)", text).group(1))
    return dict(requested=total, obtained=ok)


def cost_report(path):
    """Numbers of a PACMANN cost report (it labels them MB and KB; the paper's tables divide by 1024)."""
    text = Path(path).read_text(encoding="utf-8")

    def field(label):
        return float(next(x for x in text.splitlines() if label in x).rsplit(":", 1)[1])
    return dict(storage_mb=field("Storage (MB)"), offline_kb=field("Offline Communication Cost Per Q (KB, amt.)"),
                online_kb=field("Online Communication Per Q (KB)"), online_s=field("Average Computation Time Per Query (s)"))


def comm_shape(root, name):
    """One bucket shape of the communication accounting (experiments/communication_as_designed): public bucket count and
    the measured request, key and response bytes of one bucket query."""
    return load(root / COMM / "results/COMM.json")["shapes"][name]
