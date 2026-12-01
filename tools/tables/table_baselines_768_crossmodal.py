"""table_baselines_768.tex, the Wiki6M column only: where the numbers come from.

Written for the artifact release; it is not part of any measured pipeline.

The six text corpora and the two NQ cost columns of this table are covered by another module; here every other cell is
None. Wiki6M (400 InfoSeek test images), means of three runs of per-run query means, read with _wiki6m_raw.py from
experiments/wiki6m_infoseek/results:
  PACMANN 768        arms pac768_s1..3 of baselines_seeds/imgquery/quality/RESULTS.json: the 768-dimensional jina-clip-v2
                     vectors without the PCA-192 transform, walk seeds 1, 2, 3, PACMANN's Piano client (these rows were
                     not rerun with every requested record delivered); own nDCG@10, Crecall@32; + CE nDCG@10
  PILLAR 768         not run on this workload
  Ours SAQ1, SAQ2    repeated from table_baselines_new.tex
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _wiki6m_raw as w6  # noqa: E402

PAPER = "table_baselines_768.tex"
WIKI = 12                        # index of the Wiki6M nDCG cell in a row's 16 value cells; Crecall follows it


def _row(ndcg, crec=None):
    cells = [None] * 16
    cells[WIKI], cells[WIKI + 1] = ndcg, crec
    return cells


def expected(root):
    m3 = w6.mean3
    return [
        (0, _row("Wiki6M")),
        ("[zhou2025pacmann] 768", _row(m3(w6.baseline(root, "pac768", "own", "ndcg10")), m3(w6.baseline(root, "pac768", "own", "crecall32")))),
        ("[zhou2025pacmann] 768 + CE", _row(m3(w6.baseline(root, "pac768", "ce", "ndcg10")))),
        ("[nguyen2026pillar] 768", _row("n/a", "n/a")),
        ("[nguyen2026pillar] 768 + CE", _row("n/a")),
        ("Ours SAQ1", _row(m3(w6.encore_saq1(root, "ndcg10")), m3(w6.encore_saq1(root, "crecall32")))),
        ("Ours SAQ2", _row(m3(w6.encore_saq2(root, "ndcg10")), m3(w6.encore_saq2(root, "crecall32")))),
    ]
