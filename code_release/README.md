# Circulating protein profiling identifies prognostic biomarkers in ALS — analysis code

Analysis code for main Figures 2–6 (Figure 1 is a study schematic). Python scripts
run the per-protein Cox screens, the pooled hazard ratios and the UK Biobank
comparisons; the R scripts in `figure_3/` and `figure_4/` run the bootstrap stability selection
and the prediction models (shared helpers in `R_helpers/`); `figure_5/gsea/` runs the pathway
enrichment. Plotting-only code is not included; a few scripts that compute reported
statistics also draw the corresponding panel.

No data are included. Patient-level data from the Tel Aviv and Oxford cohorts are
available from the corresponding authors on reasonable request. UK Biobank data
(Figure 6) are available to approved researchers through the UK Biobank access
procedure.

## Layout

| Folder | Figure | Scripts (run in this order) |
|---|---|---|
| `figure_2/` | 2 — protein–survival screen, Tel Aviv and Oxford | `unadjusted_screen/cox_univariate_unadj_TLV351.py` (Tel Aviv) · `unadjusted_screen/cox_univariate_unadj_OXF.py` (Oxford, run at Oxford) · `unadjusted_screen/recompute_oxford_fdr_overlap630.py` (BH over the 630 shared proteins) · `cox_univariate_adj2_age_sex.py` (Tel Aviv, age + sex) · `cox_univariate_adj_OXF.py` (Oxford, run at Oxford) · `volcano_fig2_adjusted.py` (BH over the 630 shared proteins) · `pooled_hr_forest_tlv_oxford.py` (fixed-effect inverse-variance pooled HR, Q, I²) |
| `figure_3/` | 3 — bootstrap stability selection | `11_bootstrap_stability.R` (both cohorts, with permutation null) |
| `figure_4/` | 4 — three-protein prediction model, internal and external validation | `03_impute.R` · `04_prediction_cv.R` · `13_protein_shuffle.R` · `07_prediction_extras.R --all-combos` (bootstrap CIs) · `make_frozen_model.R` → `05_external_validation.R` · `make_significance_table.R` → `make_fig4_combined.R` (panel tables) |
| `figure_5/` | 5 — cross-cohort pathway enrichment | `gsea/gsea_tel_oxf.R` (fgsea, Tel Aviv and Oxford, from the Cox screen output) · `gsea/gsea_shf.R` (Sheffield: Cox screen + fgsea) · `build_fig_pathway_enrichment_original_layout.py` (NES correlation, immune vs non-immune Fisher tests) |
| `figure_6/` | 6 — UK Biobank | `make_stats_table.py` (diagnosis comparisons) · `plot_four_proteins_vs_hc.py` (each diagnosis vs healthy controls, Welch t, BH) · `prediagnosis_changepoint_perm.py` (pre-diagnosis changepoint model, permutation test) · `make_prediagnosis_table.py` · `case_control_de.py` (case-control differences) · `make_supplementary_table.py` |
| `R_helpers/` | 3, 4 | shared R helpers used by the `figure_3/` and `figure_4/` scripts: `R/` (`common.R`, `engine.R`, cohort loaders), `reference/` (protein lists that restrict each cohort to the shared panel), `00_check_environment.R` |
| `style/` | — | matplotlib style used by the scripts that also draw a panel |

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
Rscript figure_3/11_bootstrap_stability.R --cohort tel    --data tel_aviv.csv --boot 1000 --perms 100
Rscript figure_3/11_bootstrap_stability.R --cohort oxford --data oxford.csv   --boot 1000 --perms 100
```

Each R script documents its options and outputs in its header. Run
`Rscript R_helpers/00_check_environment.R` first to list missing packages.

## Not included

- Figure 6: extraction of the UK Biobank Olink data into the per-participant tables
  read by the scripts (`disease_points.csv`, `prediagnosis_points.csv`, `de_points.csv`).
- `figure_5/gsea/` reads its inputs from a local `data/` folder: the gene-set file
  (MSigDB C2 CP:REACTOME + C5 GO:BP) and the per-cohort Cox results.

## Software

Python 3.9+: numpy, pandas, scipy, statsmodels, lifelines, scikit-learn,
matplotlib, openpyxl.

R 4.3+: survival, flexsurv, fgsea, data.table, ggplot2, patchwork, scales, jsonlite,
digest, future, future.apply, parallelly, ragg, systemfonts.

## Licence

MIT — see `LICENSE`.
