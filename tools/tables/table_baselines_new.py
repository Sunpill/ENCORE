"""Table 3 (tab:eval_headline), the seven text workloads: retrieval quality of the released baselines, of our adaptations
with and without the cross-encoder, and of ENCORE. nDCG@10 and Crecall@32, x100, means of three runs.

Written for the artifact release; it is not part of any measured pipeline.

Columns covered here: NQ, DBpedia, HotpotQA, FEVER, Climate-FEVER, MS MARCO, MIRACL (two cells each) and the corpus
sizes of the header. The Wiki6M and AToMiC columns are returned as None: the cross-modal experiments cover them.

Every cell = mean over three runs of (100 x mean over the queries of the per-query value); see _baselines_raw.py.
Where each row comes from:
  Released Tiptoe / PACMANN   released encoder (TAS-B) and released parameters; PACMANN with its released batching.
                              experiments/baselines_tiptoe and baselines_pacmann, results/released_saq1img_1103 (NQ) and
                              results/released_beir5_1103 (five corpora); MIRACL: experiments/miracl/results/base/rel.
  Released PILLAR             our re-implementation of Tree C3 with its MiniLM encoder at PCA-192, k-means orders of
                              seeds 1-3. experiments/baselines_pillar/results/pillar_cmp_1104/results/*_minilm.json.
  Tiptoe adaptation           our embeddings, PCA-192, five-bit slots. results/seeds_pacimg_1103/<corpus>/quality.
  PACMANN adaptation          our embeddings, PCA-192, every requested record delivered (arms exact_s1..3).
                              experiments/baselines_pacmann/results/pacmann_exact_1119/quality/<corpus>/ARMS.json.
  PILLAR adaptation           Tree C3, our embeddings at PCA-192, the clustered orders of the three ENCORE builds.
  + CE                        the same runs, top 32 reranked by ettin-reranker-17m-v1; the Crecall@32 cell is shared.
  Ours SAQ1 / SAQ2            experiments/quality_three_seeds/results/cells (six BEIR corpora, arms saq_b1 / saq_b2 with
                              the cross-encoder at the selected p) and experiments/miracl/results/L16384.json.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _baselines_raw as raw  # noqa: E402

PAPER = "table_baselines_new.tex"
CROSS_MODAL = [None] * 4          # Wiki6M and AToMiC, two cells each


def cells(runs_of, keys):
    """One table row over the seven text workloads: for each workload the three-run mean of every key (None = the
    cell is empty in this row)."""
    out = []
    for corpus in raw.TEXT7:
        runs = runs_of(corpus)
        out += [None if k is None else raw.mean3(r[k] for r in runs) for k in keys]
    return out + CROSS_MODAL


def expected(root):
    own, ce = ("ndcg", "crec"), ("ce", None)
    sizes = []
    for corpus in raw.TEXT7:
        sizes += [raw.documents(root, corpus) / 1e6, None]
    return [
        ("N (millions)", sizes + CROSS_MODAL),
        ("Tiptoe [henzinger2023private]", cells(lambda c: raw.tiptoe_released(root, c), own)),
        ("PACMANN [zhou2025pacmann]", cells(lambda c: raw.pacmann_released(root, c), own)),
        ("PILLAR+ [nguyen2026pillar]", cells(lambda c: raw.pillar_runs(root, c, "minilm"), own)),
        ("[henzinger2023private]", cells(lambda c: raw.tiptoe_adapted(root, c), own)),
        ("[henzinger2023private] + CE", cells(lambda c: raw.tiptoe_adapted(root, c), ce)),
        ("[zhou2025pacmann]", cells(lambda c: raw.pacmann_exact(root, c), own)),
        ("[zhou2025pacmann] + CE", cells(lambda c: raw.pacmann_exact(root, c), ce)),
        ("[nguyen2026pillar]", cells(lambda c: raw.pillar_runs(root, c, "denseon192"), own)),
        ("[nguyen2026pillar] + CE", cells(lambda c: raw.pillar_runs(root, c, "denseon192"), ce)),
        ("Ours SAQ1", cells(lambda c: raw.encore_runs(root, c, 1), ("ce", "crec"))),
        ("Ours SAQ2", cells(lambda c: raw.encore_runs(root, c, 2), ("ce", "crec"))),
    ]
