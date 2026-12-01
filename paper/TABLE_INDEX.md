# Tables and figures of the paper

`tables/*.tex` are the tables as printed in the manuscript (LaTeX comments removed), at the commit named in
`MANUSCRIPT_COMMIT.txt`. Table numbers are those of that manuscript; tables S1 to S21 are in its supplementary
material. For each table, `tools/tables/<file_stem>.py` recomputes the cells from the raw files of the experiment
folders listed here, and `python tools/check_paper_numbers.py --only <file_stem>` compares them. Two tables are
recomputed by two modules each, one for the text columns and one for the cross-modal columns (Wiki6M, AToMiC); give
both names to check the whole table (each module reports the cells it leaves to the other as not covered by it):

```bash
python tools/check_paper_numbers.py --only table_baselines_new table_baselines_new_crossmodal     # Table 3
python tools/check_paper_numbers.py --only table_baselines_768 table_baselines_768_crossmodal     # Table S12
```

Running the tool without `--only` checks every table and every in-text number.

| No. | File in `tables/` | Content | Experiment folder(s) |
|---|---|---|---|
| 1 | `tab_previous.tex` | Private retrieval protocols in the literature (no measurement) | none |
| 2 | `table_quality.tex` | nDCG@10 of ENCORE at the selected p and R = 32 | `quality_three_seeds`, `miracl` |
| 3 | `table_baselines_new.tex` (modules `table_baselines_new`, `table_baselines_new_crossmodal`) | Retrieval quality of all systems on nine workloads | `baselines_tiptoe`, `baselines_pacmann`, `baselines_pillar`, `miracl`, `wiki6m_infoseek`, `atomic`, `quality_three_seeds` |
| 4 | `table_swap_cost.tex` | Cost per search, all systems on one PIR backend | `pir_cost_same_backend`, `tiptoe_first_stage_cost` |
| 5 | `table_atomic.tex` | Text-to-image retrieval on AToMiC | `atomic` |
| 6 | `table_native_new.tex` | ColBERTv2 pipeline nDCG@10 | `colbertv2_private`, `quality_three_seeds` |
| 7 | `table_cost.tex` | Per-bucket means on NQ | `pir_buckets_nq` |
| 8 | `table_download.tex` | Break-even between downloading the index and searching privately | `index_download_and_scaling`, `pir_cost_same_backend`, `tiptoe_first_stage_cost` |
| S1 | `table_sweeps_all.tex` | Cluster-probe sweep at full precision | `quality_three_seeds` |
| S2 | `table_bits_full.tex` | Precision sweep, 0.5 to 4 bits | `quality_three_seeds`, `bit_sweep_full_split` |
| S3 | `table_r_full.tex` | SAQ2 across probe and candidate budgets | `quality_three_seeds` |
| S4 | `table_r_budget.tex` | Candidate budget 256 against 32 at p = 128 | `quality_three_seeds` |
| S5 | `table_ce_ladder.tex` | Reranker sizes: quality, CPU and GPU time | `reranker_ladder` |
| S6 | `table_mrr_ablation.tex` | MRR@10 and the effect of the cross-encoder | `quality_three_seeds` |
| S7 | `table_precision_intervals.tex` | nDCG differences between precisions | `quality_three_seeds`, `bit_sweep_full_split` |
| S8 | `table_fullsplit.tex` | All 26,438 evaluation queries | `bit_sweep_full_split` |
| S9 | `table_development_inline.tex` (inline in the supplement text) | Separate development / test selection | `dev_test_selection` |
| S10 | `table_native_storage.tex` | Stored volumes of ColBERTv2 against ENCORE | `colbertv2_private`, `storage_accounting` |
| S11 | `table_storage.tex` | Entry sizes and padded first-stage database | `storage_accounting` |
| S12 | `table_baselines_768.tex` (modules `table_baselines_768`, `table_baselines_768_crossmodal`) | 768-dimensional PACMANN and PILLAR | `baselines_pacmann`, `baselines_pillar`, `wiki6m_infoseek` |
| S13 | `table_lateon.tex` | LateOn against ENCORE | `lateon`, `quality_three_seeds` |
| S14 | `table_ragtime.tex` | Released RAGtime-PIANO backend | `ragtime_piano` |
| S15 | `table_baseline_traffic_new.tex` | NQ communication, online / precomputable / epoch | `communication_as_designed` |
| S16 | `table_comm_all.tex` | Communication on seven workloads, as designed | `communication_as_designed` |
| S17 | `table_comm_select.tex` | Communication and client storage as designed, three corpora | `communication_as_designed`, `baselines_pillar` |
| S18 | `table_swap_buckets.tex` | Per-bucket InsPIRe measurements, NQ / MS MARCO / MIRACL | `pir_cost_same_backend` |
| S19 | `table_warm_pir.tex` | Warm per-bucket measurements on NQ, two core settings | `pir_buckets_nq` |
| S20 | `table_swap_buckets_more.tex` | Per-bucket InsPIRe measurements, four more corpora | `pir_cost_same_backend` |
| S21 | `table_swap_all.tex` | Cost per search on seven text corpora | `pir_cost_same_backend` |

| Figure | Content | Where |
|---|---|---|
| 1, S2 | Example AToMiC queries with each system's top image | `experiments/atomic/figure/` (identifiers and source URLs of the displayed images; the image files are not redistributed) |
| 2, 3, S1 | Protocol definitions | no measurement |
| 4 | Quality trade-offs: probes, precision, ANN recall | `figures/quality_tradeoffs.pdf`; data and script in `experiments/quality_three_seeds/figure/`; `tools/figures/fig4_quality_tradeoffs.py` rebuilds the plotted series from the raw results |
