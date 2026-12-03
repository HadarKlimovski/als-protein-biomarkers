# Circulating protein profiling identifies prognostic biomarkers in ALS — analysis code

Code for main Figures 2–6 (Figure 1 is a study schematic and has no code). Python
scripts run the per-protein Cox screens and draw the figures; the R pipeline
(`R_pipeline/`) runs the bootstrap stability selection (Figure 3) and the prediction
models (Figure 4); `figure_5/gsea/` runs the pathway enrichment.

No data are included. Patient-level data from the Tel Aviv and Oxford cohorts are
available from the corresponding authors on reasonable request. UK Biobank data
(Figure 6) are available to approved researchers through the UK Biobank access
procedure.

## Layout

| Folder | Figure | Scripts (run in this order) |
|---|---|---|
| `figure_2/` | 2 — protein–survival screen in Tel Aviv and Oxford: age- and sex-adjusted volcanos, pooled HR, unadjusted vs adjusted | `unadjusted_screen/`: `cox_univariate_unadj_TLV351.py` (Tel Aviv) · `cox_univariate_unadj_OXF.py` (Oxford, run at Oxford) · `recompute_oxford_fdr_overlap630.py` (BH over the 630 shared proteins); these feed panel d. Then `cox_univariate_adj2_age_sex.py` (Tel Aviv) · `cox_univariate_adj_OXF.py` (Oxford, run at Oxford) · `volcano_fig2_adjusted.py`, `pooled_hr_forest_tlv_oxford.py`, `slope_unadj_vs_adj2_630.py` (panels) · `_assemble_fig2_revision.py` (figure). `unadjusted_screen/` also holds the plotting scripts for the unadjusted volcanos and HR correlation (`volcano_tlv_revision.py`, `volcano_oxford_overlap630.py`, `hr_correlation_tlv_oxford.py`, `_assemble_fig1_revision.py`) |
| `figure_3/` | 3 — bootstrap stability selection | `R_pipeline/11_bootstrap_stability.R` (analysis, both cohorts) · `stability_fig_20261109.py` (figure) |
| `figure_4/` | 4 — internal and external validation of the three-protein model | `R_pipeline/03_impute.R` · `04_prediction_cv.R` · `13_protein_shuffle.R` · `make_frozen_model.R` → `05_external_validation.R` (analysis) · `plot_figure_4_new.py` (figure) |
| `figure_5/` | 5 — cross-cohort pathway enrichment | `gsea/gsea_tel_oxf.R` (fgsea, Tel Aviv and Oxford, from the Cox screen output) · `gsea/gsea_shf.R` (Sheffield: Cox screen + fgsea) · `build_fig_pathway_enrichment_original_layout.py` (panel tables from the fgsea output) · `plot_figure_5_final_data.py` + `assemble_figure_5.py` (figure) |
| `figure_6/` | 6 — UK Biobank: case vs control levels and pre-diagnosis trajectories | `make_stats_table.py` (diagnosis comparisons) · `plot_four_proteins_vs_hc.py` (panel a) · `prediagnosis_changepoint_perm.py` (changepoint model, permutation test) · `make_prediagnosis_table.py` · `plot_prediagnosis_four.py` (panel b) · `case_control_de.py` · `plot_tertile_boxes.py` (panel c) · `make_supplementary_table.py` (supplementary table) · `assemble_figure_6.py` (figure; reuses `figure_5/assemble_figure_5.py`) |
| `R_pipeline/` | 3, 4 | numbered analysis scripts; `R/` shared helpers (`common.R`, `engine.R`, cohort loaders); `reference/` protein lists used to restrict each cohort to the shared panel |
| `style/` | all | `nature_medicine.mplstyle` |

## Paths

Python scripts read and write relative to a project root that mirrors the original
directory layout (`proteomics/revisions/...`). Set it before running:

```bash
export KLIMOVSKI_ROOT=/path/to/project      # default: current directory
export ARIAL_DIR=/path/to/arial/ttf          # optional; falls back to Helvetica/DejaVu Sans
export GSEA_ROOT=/path/to/gsea/project       # figure_5/build_fig_pathway_enrichment_original_layout.py only
export TEL_EXCLUDE=ID1,ID2                   # R pipeline: the 2 Tel Aviv patients excluded for unconfirmed sample identity (IDs on request)
```

R scripts take the data file on the command line, for example

```bash
Rscript R_pipeline/11_bootstrap_stability.R --cohort tel    --data tel_aviv.csv --boot 1000 --perms 100
Rscript R_pipeline/11_bootstrap_stability.R --cohort oxford --data oxford.csv   --boot 1000 --perms 100
```

Each R script documents its options and outputs in its header. Run
`Rscript R_pipeline/00_check_environment.R` first to list missing packages.

## Not included

- Figure 4: the export of the R results into the per-panel CSVs read by `plot_figure_4_new.py`
  (to be added).
- Figure 6: extraction of the UK Biobank Olink data into the per-participant tables
  read by the scripts (`disease_points.csv`, `prediagnosis_points.csv`, `de_points.csv`).
- `figure_5/gsea/` reads its inputs from a local `data/` folder: the gene-set file
  (MSigDB C2 CP:REACTOME + C5 GO:BP) and the per-cohort Cox results.

## Software

Python 3.9+: numpy, pandas, scipy, statsmodels, lifelines, scikit-learn,
matplotlib, seaborn, adjustText, pypdf, openpyxl.

R 4.3+: survival, flexsurv, fgsea, data.table, ggplot2, patchwork, scales, jsonlite,
digest, future, future.apply, parallelly, ragg, systemfonts.

## Licence

MIT — see `LICENSE`.
