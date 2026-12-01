"""Supplementary Table S11 (tab:supp_storage): entry sizes and sizes of the capacity-padded first-stage database.

Written for the artifact release; it is not part of any measured pipeline.

Source: the codec inventories of the 2026-09-16 campaign, written by run_study.py after encoding every document,
    experiments/storage_accounting/results/codecs/<corpus>/b1_INVENTORY.json and b2_INVENTORY.json
        packed_record_bytes_with_ID   bytes of one SAQ entry: codes, estimator factors and a 4-byte document identifier
        fixed_capacity                c = ceil(1.5 N / L), the number of entry slots of every cluster record
The database sizes follow the accounting of the as-run analysis script (src/analyze_quality.py), which adds a 4-byte
length to each of the L = 4096 cluster records:
    FP32 database = 4096 * (4 + c * (768 * 4 + 4)) bytes      one FP32 entry = 768 floats + identifier = 3076 bytes
    SAQ2 database = 4096 * (4 + c * entry bytes of SAQ2)
    reduction     = (4 + c * 3076) / (4 + c * entry bytes of SAQ2)
Sizes are before PBC replication and before any PIR encoding; document text is a separate database.
These are computed sizes of a serialized layout, not sizes of files on disk.

The inventories come from the one build of the 2026-09-16 campaign. Entry sizes and c do not depend on the build:
c depends only on N, and the module asserts that the SAQ1 and SAQ2 codecs of the four builds of the three-seed run
(experiments/quality_three_seeds/results/work/builds/<corpus>/<tag>/codecs/*.codec.json) have the same entry size
and the same segment plan as the inventory.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _quality_raw as raw  # noqa: E402

PAPER = "table_storage.tex"
L, FP32_ENTRY, GIB = 4096, 768 * 4 + 4, 2 ** 30


def inventory(root, corpus, bits):
    return raw.load(Path(root) / "experiments/storage_accounting/results/codecs" / corpus / f"b{bits}_INVENTORY.json")


def sizes(root, corpus):
    """(SAQ1 entry bytes, SAQ2 entry bytes, FP32 database bytes, SAQ2 database bytes)."""
    one, two = inventory(root, corpus, 1), inventory(root, corpus, 2)
    c = two["fixed_capacity"]
    assert one["L"] == two["L"] == L and one["fixed_capacity"] == c
    for tag in ("pub_s1", "leg_s1", "leg_s2", "leg_s3"):
        for inv, bits in ((one, 1), (two, 2)):
            codec = raw.load(Path(root) / raw.SEEDS3 / "work/builds" / corpus / tag / "codecs" / f"{raw.CAP}__saq_b{bits}.codec.json")
            assert codec["packed_record_bytes_with_ID"] == inv["packed_record_bytes_with_ID"] and codec["plan"] == inv["plan"]
            assert codec["N"] == inv["N"]
    return (one["packed_record_bytes_with_ID"], two["packed_record_bytes_with_ID"],
            L * (4 + c * FP32_ENTRY), L * (4 + c * two["packed_record_bytes_with_ID"]))


def expected(root):
    rows = [("Corpus", ["SAQ1/2", "FP32", "SAQ2", "FP32/SAQ2"])]              # header: the column order assumed below
    for corpus in raw.CORPORA:
        e1, e2, fp32, saq2 = sizes(root, corpus)
        rows.append((raw.LABEL[corpus], [[e1, e2], fp32 / GIB, saq2 / GIB, fp32 / saq2]))
    return rows
