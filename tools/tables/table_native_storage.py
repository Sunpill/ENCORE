"""table_native_storage.tex (stored representation volumes of ColBERTv2 and ENCORE, GiB): where the numbers come from.

Written for the artifact release; it is not part of any measured pipeline.

Source: experiments/colbertv2_private/results/storage/native_storage_data.json, the audit of the six full-corpus
ColBERTv2 indexes of the single-build campaign (written by src/storage/collect_native_storage_evidence.py: every code
and residual file was stat-ed and compared with its chunk manifest; the data file keeps the totals per corpus).
  Stored tokens per document = tokens / documents
  Native payload, b bits     = tokens * (4 + 128 * b / 8) bytes: a 4-byte centroid identifier and the packed residual of
                               one 128-dimensional token; the module checks that this equals the audited file sizes
                               (b1_code_plus_residual_bytes, b2_code_plus_residual_bytes)
  ENCORE SAQ2                = courier_saq2_padded_embedding_db_bytes, the capacity-padded SAQ2 cluster database that the
                               audit copied from ENCORE's storage accounting (the same bytes as table_storage.tex)
The token counts are those of the first build; the module checks that the three builds of
experiments/colbertv2_private/results/x3/<corpus>/run<r>/FINALIZE.json hold the same number of tokens.
"""
import json
from pathlib import Path

PAPER = "table_native_storage.tex"
CORPORA = [("NQ", "nq"), ("HotpotQA", "hotpotqa"), ("MS MARCO", "msmarco"), ("FEVER", "fever"),
           ("Climate-FEVER", "climate-fever"), ("DBpedia", "dbpedia")]
GIB = 2 ** 30


def storage_rows(root):
    path = Path(root) / "experiments/colbertv2_private/results/storage/native_storage_data.json"
    return {r["dataset"]: r for r in json.loads(path.read_text(encoding="utf-8"))["rows"]}


def payload_bytes(tokens, bits):
    return tokens * (4 + 128 * bits // 8)


def expected(root):
    data = storage_rows(root)
    rows = [("Corpus", ["per document", "1-bit", "2-bit", "SAQ2"])]      # header: the column order assumed below
    for label, corpus in CORPORA:
        r = data[corpus]
        tokens, documents = r["tokens"], r["documents"]
        assert payload_bytes(tokens, 1) == r["b1_code_plus_residual_bytes"]
        assert payload_bytes(tokens, 2) == r["b2_code_plus_residual_bytes"]
        for run in (1, 2, 3):                                            # the three later builds store the same tokens
            f = json.loads((Path(root) / f"experiments/colbertv2_private/results/x3/{corpus}/run{run}/FINALIZE.json").read_text())
            assert f["tokens"] == tokens and f["documents"] == documents, (corpus, run)
        rows.append((label, [tokens / documents, payload_bytes(tokens, 1) / GIB, payload_bytes(tokens, 2) / GIB,
                             r["courier_saq2_padded_embedding_db_bytes"] / GIB]))
    return rows
