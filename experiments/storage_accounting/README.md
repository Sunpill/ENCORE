# Size of the first-stage database: entry bytes and capacity-padded cluster database

Written for the artifact release; it is not part of any measured pipeline. Every statement below points at a file of
this repository, or says that it rests on a record of the run that is not included.

## What this is

How large one first-stage entry and the whole first-stage PIR database of ENCORE are, with SAQ1, SAQ2 and FP32
entries, on the six BEIR corpora. An entry holds the SAQ codes of one document, its estimator factors and a 4-byte
document identifier (FP32: 768 four-byte floats and the identifier, 3,076 bytes). The database has one record per
cluster, every record padded to c = ceil(1.5 N / 4096) entries. The sizes are computed from the codec inventories
that the 2026-09-16 campaign wrote after encoding every document; nothing here is a timing.

## Paper items

| Item | File in this folder | Key |
|---|---|---|
| Table S11 (`table_storage.tex`), entry bytes SAQ1/SAQ2 | `results/codecs/<corpus>/b{1,2}_INVENTORY.json` | `packed_record_bytes_with_ID` |
| Table S11, cluster database FP32 and SAQ2 (GiB), reduction | same | `fixed_capacity` (c); formulas below |
| Abstract, Sections 1, 6.2, 8: "12.6--13.0 times smaller"; Section 6.2: "236--244 bytes ... against 3,076 for FP32" | same | via `tools/claims/quality.py` |
| As-run route from the inventories to the printed table | `results/analysis/<corpus>/quality_and_bytes.csv` -> `results/table_data.json` (`fresh.<corpus>.storage[]`) | `record_bytes`, `fp32_padded_embedding_db_bytes`, `embedding_db_bytes`, `actual_embedding_db_compression` |

Module: `tools/tables/table_storage.py`. The same SAQ2 database sizes are the ENCORE column of Table S10.

Formulas (as in `src/analyze_quality.py`, which adds a 4-byte length to each of the 4,096 cluster records):

```
FP32 database = 4096 * (4 + c * 3076) bytes
SAQ2 database = 4096 * (4 + c * entry bytes of SAQ2)
reduction     = (4 + c * 3076) / (4 + c * entry bytes of SAQ2)
```

`run_study.py` writes the same sizes without the 4-byte record length (`padded_saq_database_bytes`,
`padded_fp32_database_bytes` in the inventories); both give the printed two-decimal values.

## Variants

- Build: the one build of the 2026-09-16 campaign (first build of `../quality_three_seeds`). Entry sizes and c do not
  depend on the build: c depends on N only, and the SAQ1 and SAQ2 codecs of the four builds `pub_s1`, `leg_s1`,
  `leg_s2`, `leg_s3` of `../quality_three_seeds` have the entry sizes and segment plans of these inventories
  (asserted by `tools/tables/table_storage.py`).
- SAQ (commit and correction as in `../quality_three_seeds`), nominal 0.5, 1, 1.5, 2, 3, 4 bits per dimension (one
  inventory each; Table S11 uses 1 and 2). The segment plan is chosen per corpus: for SAQ2 it is
  `[[64,5],[192,3],[256,2],[256,0]]` (244 bytes with the identifier) on five corpora and `[[64,5],[384,3],[320,0]]`
  (236 bytes) on DBpedia (`plan`, `sections` in the inventory).
- c: 982, 1,917, 3,238, 1,984, 1,984, 1,698 (NQ, HotpotQA, MS MARCO, FEVER, Climate-FEVER, DBpedia).
- Sizes before PBC replication and before PIR encoding; document text is a separate database (`text_db_bytes`,
  N x 2,048 bytes).

## Inputs

- The SAQ codes of the campaign (written and deleted on the server; the inventories record their sizes and hashes),
  produced from the FP32 embeddings, centroids and assignment described in `../quality_three_seeds`.

## How it ran

1. 2026-09-16: `src/run_quality_campaign.py` (plan `src/campaign_PLAN.json`) ran `run_study.py` of
   `../quality_three_seeds/src/quality_source` per corpus; the commands it ran and their exit codes are in
   `logs/campaign_commands/<corpus>.jsonl`. `run_study.py` wrote `b<bits>_INVENTORY.json` into the codec folder of
   its run after encoding (copies in `results/codecs/<corpus>/`).
2. 2026-09-16: `src/analyze_quality.py` (analysis run `analysis_run_1789488748`) wrote
   `results/analysis/<corpus>/quality_and_bytes.csv` with the byte accounting above, per bit budget.
3. 2026-09-22: `src/r32_extract.py` wrote `results/r32_extract.json` (the R = 32 results of the first build and the
   selection of p); `src/refresh_table_data.py` wrote `results/table_data.json`, keeping the storage rows of the
   previous table data, which come from `quality_and_bytes.csv` (phase A2; source path and sha256 recorded in each
   row); `src/build_tables.py` wrote the storage table from `table_data.json`. Labels, corpus names and float placement
   of the printed table were edited by hand afterwards; the numbers were not.

## Outputs

- `results/codecs/<corpus>/b<bits>_INVENTORY.json`: SAQ commit, N, D, L, nominal and actual average code bits, plan,
  sections, `native_record_bytes`, `packed_record_bytes_with_ID`, `document_ID_bytes`, `fixed_capacity`, padded
  database sizes, round-trip and estimator checks, public parameter bytes.
- `results/analysis/<corpus>/quality_and_bytes.csv`, `COMPLETE.json`: per phase, p and bit budget at R = 256 (the
  setting of that time), the byte accounting and the quality of that setting.
- `results/table_data.json`: the data file of the generated tables of 2026-09-22 (`fresh.<corpus>.storage[]`).
- `results/r32_extract.json`: as written by `r32_extract.py`; its `datasets.<corpus>.selection` records the
  choice of p on the first build.
- `logs/campaign_commands/<corpus>.jsonl`: commands of the campaign with start, end and exit code.

## Checks made during the run

- Every inventory records `serialized_all_bytes_equal` true, `packed_roundtrip_mismatches` 0 and
  `reloaded_estimator_max_error` 0 (codes written, packed, read back and checked).
- `r32_extract.py` recomputes every mean from the per-query records and stops on a difference above 1e-9.

## Known limits

- Computed sizes of a serialized layout, not sizes of files on disk, and not the size of a downloadable index.
- One build; entry sizes do not change between builds (above).
- The quality columns of `quality_and_bytes.csv` belong to the settings of 2026-09-16 (R = 256, the p of each row)
  and are not results of the paper.

## Not included

- The SAQ codes and parameters (`*.packed.bin`, `*.parameters.bin`): 0.23 to 3.9 GB per corpus and bit budget
  (`packed_file_bytes` of the 36 inventories); regenerated by `run_study.py` from the inputs of
  `../quality_three_seeds`.
