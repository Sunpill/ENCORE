"""table_lateon.tex (LateOn against ENCORE on the six corpora): where the numbers come from.

Written for the artifact release; it is not part of any measured pipeline.

nDCG@10 (x 100, the same 400 queries per corpus):
  ENCORE        experiments/quality_three_seeds/results/per_query/<corpus>__saq2ce__seed<s>.json, per-query nDCG@10 of the
                three ENCORE builds (SAQ2, cross-encoder, R = 32); mean over the builds of the query means
  1-bit, 2-bit  experiments/lateon/results/x3/results/<corpus>_b<bits>_run<r>.json, key per_query[query]["ndcg_at10"]:
                the three index builds of every shard (run 1 = library default seed 42, runs 2 and 3 = seeds 43 and 44);
                mean over the builds of the query means
GiB:
  ENCORE        the capacity-padded SAQ2 cluster database, courier_saq2_padded_embedding_db_bytes of
                experiments/colbertv2_private/results/storage/native_storage_data.json (the bytes of table_storage.tex)
  Pay.          tokens * (2 * 128 / 8 + 4) bytes at two bits: a 4-byte centroid identifier and the packed residual per
                stored token, the accounting of table_native_storage.tex; tokens from
                experiments/lateon/results/allcorpora_0923/results/<corpus>_b2.json (the three later builds store the
                same number of tokens; checked below)
  Index         index_bytes of the same file: the sum of the measured bytes of the 2-bit shard indexes of the first
                (single-build) run. The three later builds give the same value at the two printed decimals; checked below.
"""
import json
from pathlib import Path

PAPER = "table_lateon.tex"
CORPORA = [("NQ", "nq"), ("HotpotQA", "hotpotqa"), ("MS MARCO", "msmarco"), ("FEVER", "fever"),
           ("Climate-FEVER", "climate-fever"), ("DBpedia", "dbpedia")]
GIB = 2 ** 30


def _json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _mean(values):
    values = list(values)
    return sum(values) / len(values)


def lateon_run(root, corpus, bits, run):
    return _json(Path(root) / f"experiments/lateon/results/x3/results/{corpus}_b{bits}_run{run}.json")


def lateon_runs_ndcg(root, corpus, bits):
    """nDCG@10 x 100 of the three builds (mean over the 400 queries of each)."""
    out = []
    for run in (1, 2, 3):
        per_query = lateon_run(root, corpus, bits, run)["per_query"]
        assert len(per_query) == 400
        out.append(100 * _mean(v["ndcg_at10"] for v in per_query.values()))
    return out


def encore_runs_ndcg(root, corpus):
    out = []
    for s in (1, 2, 3):
        d = _json(Path(root) / "experiments/quality_three_seeds/results/per_query" / f"{corpus}__saq2ce__seed{s}.json")
        out.append(100 * _mean(d["ndcg10"]))
    return out


def single_build(root, corpus, bits=2):
    return _json(Path(root) / f"experiments/lateon/results/allcorpora_0923/results/{corpus}_b{bits}.json")


def encore_db_bytes(root, corpus):
    rows = _json(Path(root) / "experiments/colbertv2_private/results/storage/native_storage_data.json")["rows"]
    return next(r for r in rows if r["dataset"] == corpus)["courier_saq2_padded_embedding_db_bytes"]


def expected(root):
    rows = [(0, ["nDCG@10", None, None, "GiB", None, None]),
            ("Corpus", ["ENCORE", "1-bit", "2-bit", "ENCORE", "Pay.", "Index"])]   # the column order assumed below
    for label, corpus in CORPORA:
        first = single_build(root, corpus)
        tokens = first["tokens"]
        payload = tokens * (2 * 128 // 8 + 4)
        assert payload == first["payload_bytes"]
        later = [lateon_run(root, corpus, 2, r) for r in (1, 2, 3)]
        assert all(v["tokens"] == tokens for v in later), corpus
        index = first["index_bytes"]
        assert f"{index / GIB:.2f}" == f"{_mean(v['index_bytes'] for v in later) / GIB:.2f}", corpus
        rows.append((label, [_mean(encore_runs_ndcg(root, corpus)), _mean(lateon_runs_ndcg(root, corpus, 1)),
                             _mean(lateon_runs_ndcg(root, corpus, 2)), encore_db_bytes(root, corpus) / GIB,
                             payload / GIB, index / GIB]))
    return rows
