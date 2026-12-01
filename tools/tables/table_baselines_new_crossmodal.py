"""table_baselines_new.tex, the two cross-modal workloads only (columns Wiki6M and AToMiC): where the numbers come from.

Written for the artifact release; it is not part of any measured pipeline.

The seven text workloads of this table are covered by another module; here every other cell is None.

Wiki6M (400 InfoSeek test images over 6,084,491 Wikipedia articles), means of three runs of per-run query means, read
with _wiki6m_raw.py from experiments/wiki6m_infoseek/results:
  Tiptoe adaptation          arms tiptoe_s1..3            own nDCG@10, Crecall@32; + CE nDCG@10
  PACMANN adaptation         arms exact_s1..3             every requested record delivered
  PILLAR                     not run on this workload (the articles' own text is what the query has to find)
  Ours SAQ1, SAQ2            p = 64 selected on the development images; nDCG@10 after the reranker, Crecall@32
AToMiC (74 queries over 11,019,202 images), recomputed from the ranking files with _atomic_metrics.py:
  Tiptoe, PACMANN (every record delivered), PILLAR    own nDCG@10, Crecall@32; + CE nDCG@10
  Ours SAQ1, SAQ2            at p = 64 (table_atomic.tex also gives p = 128); nDCG@10 after the reranker, Crecall@32
No released configuration takes images, so the three Released rows hold n/a in both workloads.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _atomic_metrics as am  # noqa: E402
import _wiki6m_raw as w6  # noqa: E402

PAPER = "table_baselines_new.tex"
WIKI, ATOMIC = 14, 16            # index of the nDCG cell of each workload in a row's 18 value cells; Crecall follows it


def _row(wiki=(None, None), atomic=(None, None)):
    cells = [None] * 18
    cells[WIKI], cells[WIKI + 1] = wiki
    cells[ATOMIC], cells[ATOMIC + 1] = atomic
    return cells


def expected(root):
    d = am.load(root)
    at = {arm: am.system_means(d, arm)[0] for arm in ("tiptoe", "exact", "pillar_c3", "courier_saq1_p64", "courier_saq2_p64")}
    m3 = w6.mean3
    assert w6.selected_p(root) == 64
    na = ("n/a", "n/a")
    return [
        ("Dataset", _row(("Wiki6M", None), ("AToMiC", None))),
        ("N (millions)", _row((w6.corpus_size(root) / 1e6, None), (11019202 / 1e6, None))),
        ("Tiptoe [henzinger2023private]", _row(na, na)),
        ("PACMANN [zhou2025pacmann]", _row(na, na)),
        ("PILLAR+ [nguyen2026pillar]", _row(na, na)),
        ("[henzinger2023private]", _row((m3(w6.baseline(root, "tiptoe", "own", "ndcg10")), m3(w6.baseline(root, "tiptoe", "own", "crecall32"))),
                                        (100 * at["tiptoe"]["own_ndcg10"], 100 * at["tiptoe"]["crecall32"]))),
        ("[henzinger2023private] + CE", _row((m3(w6.baseline(root, "tiptoe", "ce", "ndcg10")), None),
                                             (100 * at["tiptoe"]["ce_ndcg10"], None))),
        ("[zhou2025pacmann]", _row((m3(w6.baseline(root, "exact", "own", "ndcg10")), m3(w6.baseline(root, "exact", "own", "crecall32"))),
                                   (100 * at["exact"]["own_ndcg10"], 100 * at["exact"]["crecall32"]))),
        ("[zhou2025pacmann] + CE", _row((m3(w6.baseline(root, "exact", "ce", "ndcg10")), None),
                                        (100 * at["exact"]["ce_ndcg10"], None))),
        ("[nguyen2026pillar]", _row(na, (100 * at["pillar_c3"]["own_ndcg10"], 100 * at["pillar_c3"]["crecall32"]))),
        ("[nguyen2026pillar] + CE", _row(("n/a", None), (100 * at["pillar_c3"]["ce_ndcg10"], None))),
        ("Ours SAQ1", _row((m3(w6.encore_saq1(root, "ndcg10")), m3(w6.encore_saq1(root, "crecall32"))),
                           (100 * at["courier_saq1_p64"]["ce_ndcg10"], 100 * at["courier_saq1_p64"]["crecall32"]))),
        ("Ours SAQ2", _row((m3(w6.encore_saq2(root, "ndcg10")), m3(w6.encore_saq2(root, "crecall32"))),
                           (100 * at["courier_saq2_p64"]["ce_ndcg10"], 100 * at["courier_saq2_p64"]["crecall32"]))),
    ]
