# find this folder: Rscript (--file), RStudio "Source" (source() keeps the path), RStudio editor, else the working directory
source(file.path((function() { a <- commandArgs(FALSE); f <- sub("^--file=", "", a[grepl("^--file=", a)]); if (length(f)) return(dirname(normalizePath(f[1]))); for (i in rev(seq_len(sys.nframe()))) { o <- sys.frame(i)$ofile; if (!is.null(o)) return(dirname(normalizePath(o))) }; if (requireNamespace("rstudioapi", quietly = TRUE) && rstudioapi::isAvailable()) { p <- rstudioapi::getSourceEditorContext()$path; if (nzchar(p)) return(dirname(normalizePath(p))) }; getwd() })(), "..", "R_helpers", "R", "common.R"))
# 07_prediction_extras.R
# ======================
# What I do
#   I compute the prediction analyses the reviewers asked for that the main cross-validation (04) does not give, all
#   from out-of-fold (OOF) predictions that I generate here with cv_spline (the main spline model of R/common.R,
#   --repeats x --folds, seed --seed; one fold matrix per data mode, shared by every model, anchor and imputation).
#   Port of spline_pipeline/oxford_revision/04_prediction_extras_oxford.py (parts 12, 15, 16), tel/12_prediction_extras.py
#   and tel/14_extras_figures.py.
#     Models   Clinical: complete case clin_vars(args) (age at onset, sex, bulbar onset, delay, ALSFRS-R slope, C9);
#              imputed data clin_vars(args, imputed = TRUE) (the same + FVC). Every table has a clinical_vars column.
#              Clinical + GSN + IGFBP2;  Clinical + GSN + IGFBP2 + MEGF10
#              Clinical + NfL;  Clinical + GSN + IGFBP2 + NfL          (only where NfL exists; not in Tel Aviv)
#     Anchors  sampling (time from blood sampling) and onset (time from symptom onset); trained and evaluated on that time
#     Data     the versions in --versions, in that order (decision 2026-10-17): complete case (mode cc: participants
#              with every input of every model) and the imputed versions of 03_impute.R, mode mi_<variant>:
#              mi_fvc_no_outcome (only participants with an observed ALSFRS-R slope; FVC imputed, slope never imputed),
#              mi_no_outcome (all participants; FVC and slope imputed) and, if selected, mi_with_outcome (outcome in
#              the imputation model; sensitivity only). Labels come from VARIANT_LABEL in R/common.R. Every imputed
#              dataset is run on the same folds and the OOF linear predictors and predicted survival probabilities are
#              AVERAGED over the imputations; everything below is computed once on the averaged scores. Within a
#              dataset the OOF predictions are averaged over the CV repeats.
#              Each model is imputed only with what it uses (decision 2026-10-17): I route every model through
#              imputed_variant_for(). In a version without the outcome the Clinical model reads the protein-free twin
#              clin_<variant> (same imputation index and participants), every model with proteins or NfL the parent
#              variant, so the gains stay paired.
#   Then, for every data mode and anchor:
#     1  bootstrap 95% CIs (--boot, participants resampled) for C, AUC_h and Brier_h at HORIZONS, IBS (6-36 months),
#        calibration slope, CITL at 12/24, and the paired gains of every model over Clinical (with a two-sided
#        bootstrap p). Model refitting is NOT inside the bootstrap: the intervals hold the OOF scores fixed, so they
#        describe the sampling variability of the evaluation, not of the model fitting.
#     2  calibration: CITL and calibration slope (in 1) and calibration curves (deciles of predicted risk, observed
#        Kaplan-Meier risk with 95% CI) at 12 and 24 months for each model
#     3  decision curves (Kaplan-Meier net benefit, Vickers & Elkin 2006; Vickers et al. 2008 for censored data) at
#        --dca-horizons (12, 24) for thresholds 0.05-0.70, treat all / treat none, and bootstrap CIs on the net-benefit
#        gain over Clinical at thresholds 0.2, 0.3, 0.4, 0.5. The use case is TRIAL ENRICHMENT: "treat" means "enrol in
#        a trial that needs participants who will reach the endpoint", the threshold is the death risk above which
#        a participant is enrolled.
#     4  threshold sensitivity (thresholds 0.1-0.7: share selected, death rate among the selected, net-benefit gain
#        with CI) and the equal-fraction comparison (top 50 / 33 / 25 / 10% by predicted risk: death rate among the
#        selected by each model and the difference with CI)
#     5  subgroups: sex, age (cohort median split), bulbar vs limb onset, ALSFRS-R slope (cohort median split), centre
#        (only when at least 2 centres have >= 20 participants and >= 5 deaths). Subgroups use the OBSERVED value
#        (imputed values never define a subgroup; participants with a missing value are left out of that subgroup and
#        counted). C and AUC(24) per level with bootstrap CIs, gains over Clinical, and a Cox interaction test (the
#        standardised OOF score x subgroup, likelihood-ratio test). Cells with < 20 participants or < 5 deaths: "too few".
#     6  Kaplan-Meier curves by tertile of the OOF score with 95% bands, numbers at risk, deaths and log-rank p; the
#        figure is a 2 x 3 grid per anchor: top Clinical, + GSN + IGFBP2, + GSN + IGFBP2 + MEGF10; bottom the same
#        with NfL (bottom row only where NfL exists)
#     7  forest figures: gains over Clinical (C, AUC, Brier, IBS; median absolute error in its own panel below),
#        subgroup gains
#
# Reviewer points
#   --nfl-bench (2026-11-17, R4.5): adds NfL alone, GSN + IGFBP2 + MEGF10 alone and both, without the clinical variables,
#   and paired bootstrap contrasts (kind "contrast" in bootstrap_ci.csv): proteins alone vs NfL alone, clinical + proteins vs
#   clinical + NfL, proteins on top of NfL alone, NfL on top of proteins alone, clinical on top of NfL alone, and the full
#   model vs clinical + NfL, clinical + proteins and proteins + NfL.
#   Reviewers 2 and 4: confidence intervals, decision curves, calibration, subgroups; reviewer 4 minor point F:
#   Kaplan-Meier curves with numbers at risk.
#
# Usage
#   Rscript 07_prediction_extras.R --data <file> [--cohort oxford|tel] [--outdir results] [--private private]
#                                  [--jobs 4] [--boot 1000] [--repeats 5] [--folds 20] [--seed 2026]
#                                  [--dca-horizons 12,24] [--km-xmax 120]
#                                  [--versions complete,imp_fvc_no_outcome,imp_no_outcome] [--model main|odds] [--quick]
#   --quick: 2 x 5 folds, 50 bootstraps. The imputed versions need 03_impute.R (a missing version is skipped with a
#   message; a missing or mismatched protein-free twin stops the script).
#
# Outputs (results/<cohort>/07_prediction_extras/, aggregate only; counts 1-4 written as "<5")
#   oof_info.csv               participants, deaths, imputations, fits and failed fits per mode / anchor / model
#   cv_per_seed_summary.csv    the usual per-seed CV metrics of these runs (context; pooled over imputations)
#   bootstrap_ci.csv           estimates, bootstrap 95% CIs, gains over Clinical with p
#   calibration_deciles.csv    calibration curves at 12 and 24 months
#   dca_curves.csv, dca_gain.csv     net-benefit curves; gains at 0.2-0.5 with CI
#   threshold_sweep.csv, equal_fraction.csv
#   subgroups.csv              subgroup C / AUC(24), gains, interaction p
#   km_tertiles.csv            numbers at risk, deaths and KM survival by tertile at the table times; log-rank p
#   fig_<name>_<mode>.png/.pdf for the modes cc, mi_fvc_no_outcome and mi_no_outcome (FIG_MODES; never with_outcome):
#                              gain_forest, calibration, dca, threshold, subgroup_forest, km
#   failures.csv               every failed fit / test (never dropped silently)
#   report.txt
#   private/<cohort>/07_prediction_extras/oof_<mode>_<anchor>.rds/.csv   OOF scores, ONE ROW PER PARTICIPANT: never share
#
# Assumptions
#   Standard columns from load_cohort(); imputed frames from 03_impute.R for the same file (matched by id). Analysis
#   set: event known, time from sampling and from onset > 0; the fvc_no_outcome version holds only those of them with
#   an observed ALSFRS-R slope (the rest are counted as left out by design).

suppressPackageStartupMessages({
  library(ggplot2)
  library(patchwork)
})
source(file.path(ROOT, "R", "engine.R"))

args <- parse_args(c(STD_ARGS, list(boot = 1000, repeats = 5, folds = 20, dca_horizons = "12,24", km_xmax = 120,
                                    min_n = 20, min_events = 5)),
                   flags = c("quick", "all_combos", "nfl_bench"))
if (isTRUE(args$quick)) {
  args$boot <- 50
  args$repeats <- 2
  args$folds <- 5
}
t_start <- Sys.time()
res <- load_cohort(args)
engine_plan(args$jobs)
od <- out_dir(args, "07_prediction_extras")
pdir <- priv_dir(args, "07_prediction_extras")
spec <- model_spec(args)
clin <- clin_vars(args)
clin_imp <- clin_vars(args, imputed = TRUE)
GRID <- seq(6, 36, by = 1)                       # prediction grid (IBS); HORIZONS are on it
DCA_H <- as.numeric(strsplit(args$dca_horizons, ",")[[1]])
if (!all(c(HORIZONS, DCA_H, 12, 24) %in% GRID)) stop("--dca-horizons must lie in 6..36 months", call. = FALSE)
PTS <- round(seq(0.05, 0.70, by = 0.01), 2)
NB_PTS <- c(0.2, 0.3, 0.4, 0.5)
SWEEP_PTS <- round(seq(0.1, 0.7, by = 0.1), 2)
FRACS <- c(0.5, 0.33, 0.25, 0.10)
B <- args$boot
B_SUB <- max(B %/% 2, min(200, B))             # subgroups and decision-curve gains, as in the Python scripts
FIG_MODES <- c("cc", "mi_fvc_no_outcome", "mi_no_outcome")   # decision 2026-10-17: figures only for versions WITHOUT the outcome
# data modes: cc = complete case, mi_<variant> = imputed version <variant>; run in the settings order (versions_sel)
mode_of_version <- function(v) ifelse(v == "complete", "cc", sub("^imp_", "mi_", v))
mode_variant <- function(mode) sub("^mi_", "", mode)
MODES_RUN <- unname(mode_of_version(versions_sel(args)))
MODE_LABEL <- c(cc = "complete case", setNames(unname(VARIANT_LABEL[ALL_IMPUTED_VARIANTS]), paste0("mi_", ALL_IMPUTED_VARIANTS)))
MODE_LABEL <- MODE_LABEL[c(MODES_RUN, setdiff(names(MODE_LABEL), MODES_RUN))]      # settings order first
if (anyNA(MODE_LABEL)) stop("VARIANT_LABEL in R/common.R lacks a label for an imputed variant", call. = FALSE)
ANCHORS <- anchors_sel(args)
ALAB <- c(sampling = "From sampling", onset = "From onset")

say("")
say("== 07_prediction_extras: CIs, calibration, decision curves, subgroups, KM by risk tertile ==")
say(sprintf("cohort %s; CV %d x %d folds, seed %d; spline model '%s' (scale %s, k = %d, knots %s, ridge %g); bootstrap %d (subgroups and decision-curve gains %d); jobs %d%s",
            args$cohort, args$repeats, args$folds, args$seed, if (nzchar(args$model)) args$model else "main", spec$scale, spec$k,
            spec$knot_rule, spec$penalizer, B, B_SUB, args$jobs, if (isTRUE(args$quick)) " (--quick)" else ""))
say("The bootstrap resamples participants with the OOF scores held fixed: model refitting is not inside the bootstrap.")
say("Decision curves: the use case is trial enrichment (enrol participants whose predicted risk of death by the horizon is above the threshold).")

say_table <- function(df, digits = 3) {
  df <- as.data.frame(df)
  for (j in seq_along(df)) if (is.numeric(df[[j]])) df[[j]] <- round(df[[j]], digits)
  for (l in utils::capture.output(print(df, row.names = FALSE))) say("  ", l)
}
par_map <- function(X, FUN) {
  if (args$jobs > 1 && length(X) > 1) future.apply::future_lapply(X, FUN, future.seed = TRUE) else lapply(X, FUN)
}
chunks <- function(n, k) {
  k <- max(1, min(n, k))
  if (k == 1) return(list(seq_len(n)))
  unname(split(seq_len(n), cut(seq_len(n), k, labels = FALSE)))
}
# run FUN(idx) for every column of the index matrix, in parallel chunks; returns a list in column order
boot_apply <- function(idx, FUN) {
  unlist(par_map(chunks(ncol(idx), max(1, args$jobs)), function(js) lapply(js, function(j) FUN(idx[, j]))), recursive = FALSE)
}
boot_idx <- function(n, B, seed) {
  m <- .with_seed(seed, replicate(B, sample.int(n, n, replace = TRUE)))
  if (!is.matrix(m)) m <- matrix(m, nrow = n)
  m
}
q_lo <- function(v) if (sum(is.finite(v)) >= 10) unname(stats::quantile(v, 0.025, na.rm = TRUE)) else NA_real_
q_hi <- function(v) if (sum(is.finite(v)) >= 10) unname(stats::quantile(v, 0.975, na.rm = TRUE)) else NA_real_
p_boot <- function(v) {
  v <- v[is.finite(v)]
  if (length(v) < 10) return(NA_real_)
  min(1, 2 * min(mean(v <= 0), mean(v >= 0)))
}
FAIL <- list()
write_tab <- function(df, path, count_cols) {
  if (!is.null(df) && "mode" %in% names(df) && nrow(df)) df$clinical_vars <- unname(CLINSET[df$mode])
  write_agg(df, path, count_cols = count_cols)
}
bind <- function(L) { if (!length(L)) return(NULL); nm <- unique(unlist(lapply(L, names)))
  do.call(rbind, lapply(L, function(z) { for (k in setdiff(nm, names(z))) z[[k]] <- NA; z[, nm] })) }
fail <- function(...) FAIL[[length(FAIL) + 1]] <<- data.frame(..., stringsAsFactors = FALSE)

# ── models ──────────────────────────────────────────────────────────────────────────────────────────────────────────
base <- res$base
has_nfl <- NFL %in% names(base) && any(!is.na(base[[NFL]]))
models_for <- function(cl) {
  M <- list(clin = cl, gi = c(cl, "GSN", "IGFBP2"), gim = c(cl, "GSN", "IGFBP2", "MEGF10"))
  if (has_nfl) M <- c(M, list(nfl = c(cl, NFL), gin = c(cl, "GSN", "IGFBP2", NFL), ginm = c(cl, "GSN", "IGFBP2", "MEGF10", NFL)))
  # --all-combos (decision 2026-11-11): every single protein and every pair as well (bootstrap CIs for all combinations)
  if (isTRUE(args$all_combos)) M <- c(M, list(g = c(cl, "GSN"), i = c(cl, "IGFBP2"), m = c(cl, "MEGF10"),
                                               gm = c(cl, "GSN", "MEGF10"), im = c(cl, "IGFBP2", "MEGF10")))
  if (isTRUE(args$all_combos) && has_nfl) M <- c(M, list(gn = c(cl, "GSN", NFL), in_ = c(cl, "IGFBP2", NFL), mn = c(cl, "MEGF10", NFL),
                                                        gmn = c(cl, "GSN", "MEGF10", NFL), imn = c(cl, "IGFBP2", "MEGF10", NFL)))
  # --nfl-bench (decision 2026-11-17, R4.5 "NfL alone"): NfL alone, the three proteins alone and both, WITHOUT the clinical
  # variables, plus the paired contrasts in CONTRASTS below (only where NfL exists)
  if (isTRUE(args$nfl_bench) && has_nfl) M <- c(M, list(n0 = NFL, p0 = c("GSN", "IGFBP2", "MEGF10"), pn0 = c("GSN", "IGFBP2", "MEGF10", NFL)))
  M
}
MODELS <- models_for(clin)            # complete case
MODELS_MI <- models_for(clin_imp)     # imputed data (clinical set + FVC)
models_of <- function(mode) if (mode == "cc") MODELS else MODELS_MI
CLINSET <- setNames(ifelse(names(MODE_LABEL) == "cc", paste(clin, collapse = " + "), paste(clin_imp, collapse = " + ")), names(MODE_LABEL))
if (!has_nfl)
  say("NfL (", NFL, ") is not available in this cohort: the NfL models are skipped")
MLAB <- c(clin = "Clinical", gi = "Clinical + GSN + IGFBP2", gim = "Clinical + GSN + IGFBP2 + MEGF10", nfl = "Clinical + NfL",
          gin = "Clinical + GSN + IGFBP2 + NfL", ginm = "Clinical + GSN + IGFBP2 + MEGF10 + NfL", g = "Clinical + GSN", i = "Clinical + IGFBP2",
          m = "Clinical + MEGF10", gm = "Clinical + GSN + MEGF10", im = "Clinical + IGFBP2 + MEGF10", gn = "Clinical + GSN + NfL",
          in_ = "Clinical + IGFBP2 + NfL", mn = "Clinical + MEGF10 + NfL", gmn = "Clinical + GSN + MEGF10 + NfL", imn = "Clinical + IGFBP2 + MEGF10 + NfL",
          n0 = "NfL alone", p0 = "GSN + IGFBP2 + MEGF10 alone", pn0 = "GSN + IGFBP2 + MEGF10 + NfL (no clinical)")[names(MODELS)]
MSHORT <- c(clin = "Clinical", gi = "+ GSN, IGFBP2", gim = "+ GSN, IGFBP2, MEGF10", nfl = "+ NfL", gin = "+ GSN, IGFBP2, NfL",
            ginm = "+ GSN, IGFBP2, MEGF10, NfL", g = "+ GSN", i = "+ IGFBP2", m = "+ MEGF10", gm = "+ GSN, MEGF10", im = "+ IGFBP2, MEGF10", gn = "+ GSN, NfL", in_ = "+ IGFBP2, NfL", mn = "+ MEGF10, NfL",
            gmn = "+ GSN, MEGF10, NfL", imn = "+ IGFBP2, MEGF10, NfL", n0 = "NfL only", p0 = "3 proteins only", pn0 = "3 proteins + NfL only")[names(MODELS)]
MCOL <- c(clin = PAL$clin, gi = PAL$prot, gim = "#2A6F80", nfl = PAL$grey, gin = PAL$mid, ginm = "#9A6A1F", g = "#7FB3C8", i = "#7F9FC8", m = "#8C8CB8", gm = "#4E8FA8", im = "#5F7FA8", gn = "#B08A4E", in_ = "#A8945E", mn = "#9C8C70", gmn = "#B07A3E", imn = "#A07E50", n0 = "#8A8A8A", p0 = "#3F8FA6", pn0 = "#7A5A2A")[names(MODELS)]
OTHERS <- setdiff(names(MODELS), "clin")
# --nfl-bench contrasts: c(first, second), reported as first minus second
CONTRASTS <- list(c("p0", "n0"), c("gim", "nfl"), c("pn0", "n0"), c("pn0", "p0"), c("nfl", "n0"), c("ginm", "nfl"), c("ginm", "gim"), c("ginm", "pn0"))
say("clinical set: complete case ", CLINSET[["cc"]], "; imputed ", CLINSET[["mi_no_outcome"]])
say("models (complete case; imputed add FVC to the clinical set): ", paste(sprintf("%s = %s", names(MODELS), vapply(MODELS, paste, "", collapse = " + ")), collapse = "; "))

# ── data ────────────────────────────────────────────────────────────────────────────────────────────────────────────
ok_out <- !is.na(base$event) & !is.na(base$time_samp) & base$time_samp > 0 & !is.na(base$time_onset) & base$time_onset > 0
bv <- base[ok_out, , drop = FALSE]
rownames(bv) <- NULL
say(sprintf("analysis set: %d of %d participants (event known, time from sampling and from onset > 0); %d deaths",
            nrow(bv), nrow(base), sum(bv$event == 1)))
need_of <- function(mode) unique(c("id", "time_samp", "time_onset", "event", unlist(models_of(mode))))
modes <- MODES_RUN
FR <- list()
FRC <- list()          # protein-free twin frames (imputed versions without the outcome), row-aligned with FR
slope_obs <- !is.na(bv$slope)                    # the fvc_no_outcome subset of 03_impute.R
for (mode in modes) {
  if (mode == "cc") {
    fr <- list(bv[stats::complete.cases(bv[, need_of(mode)]), need_of(mode), drop = FALSE])
  } else {
    pv <- mode_variant(mode)
    x <- tryCatch(load_imputed(args, pv), error = function(err) err)
    if (inherits(x, "error")) {
      say("NOTE: ", MODE_LABEL[[mode]], " skipped: ", conditionMessage(x))
      next
    }
    # participants of the analysis set in this version; fvc_no_outcome holds only those with an observed slope
    miss <- is.na(match(bv$id, x[[1]]$id))
    by_design <- if (pv == "fvc_no_outcome") miss & !slope_obs else rep(FALSE, length(miss))
    if (any(by_design))
      say(sprintf("%s: %s participants without an observed ALSFRS-R slope are not in this version (by design)", MODE_LABEL[[mode]],
                  sup(sum(by_design))))
    if (any(miss & !by_design))
      say(sprintf("NOTE: %s: %s participants of the analysis set are unexpectedly not in the imputed frames (03_impute.R run on another file?); left out",
                  MODE_LABEL[[mode]], sup(sum(miss & !by_design))))
    ids <- bv$id[!miss]
    fr <- lapply(x, function(f) f[match(ids, f$id), need_of(mode), drop = FALSE])
    ok <- Reduce(`&`, lapply(fr, function(f) stats::complete.cases(f)))
    # decision 2026-10-17: each model is imputed only with what it uses. In a version without the outcome the Clinical
    # model reads the protein-free twin (same imputation index, same participants), the models with proteins / NfL the parent.
    cv_ <- imputed_variant_for(pv, has_proteins = FALSE)
    if (cv_ != pv) {
      xc <- tryCatch(load_imputed(args, cv_), error = function(err) err)
      if (inherits(xc, "error"))
        stop("the protein-free imputation ", cv_, " (", imputed_dir(args, cv_), ") is missing: re-run 03_impute.R", call. = FALSE)
      if (length(xc) != length(x) || !identical(sort(xc[[1]]$id), sort(x[[1]]$id)))
        stop("the imputations ", pv, " and ", cv_, " differ in number or participants: re-run 03_impute.R", call. = FALSE)
      need_c <- unique(c("id", "time_samp", "time_onset", "event", models_of(mode)$clin))
      frc <- lapply(xc, function(f) f[match(ids, f$id), need_c, drop = FALSE])
      ok <- ok & Reduce(`&`, lapply(frc, function(f) stats::complete.cases(f)))
      FRC[[mode]] <- lapply(frc, function(f) { f <- f[ok, , drop = FALSE]; rownames(f) <- NULL; f })
    }
    if (sum(!ok)) say(sprintf("NOTE: %s: %s participants still have a missing input after imputation; left out",
                              MODE_LABEL[[mode]], sup(sum(!ok))))
    fr <- lapply(fr, function(f) f[ok, , drop = FALSE])
  }
  fr <- lapply(fr, function(f) { rownames(f) <- NULL; f })
  n <- nrow(fr[[1]])
  ev <- sum(fr[[1]]$event)
  if (n < 30 || ev < 10 || n < 2 * args$folds) {
    say(sprintf("NOTE: %s: only %s participants / %s deaths; skipped", MODE_LABEL[[mode]], sup(n), sup(ev)))
    next
  }
  FR[[mode]] <- fr
  say(sprintf("%-22s %s participants, %s deaths, %d dataset(s)%s", MODE_LABEL[[mode]], sup(n), sup(ev), length(fr),
              if (mode == "cc") sprintf(" (%s left out for a missing model input)", sup(nrow(bv) - n)) else ""))
}
if (!length(FR)) stop("no data mode could be analysed", call. = FALSE)

# observed subgroup variables, by id
SUBV <- bv[, intersect(c("id", "sex_female", "age_samp", "bulbar", "slope", "centre"), names(bv)), drop = FALSE]

# ── 0 OOF predictions ───────────────────────────────────────────────────────────────────────────────────────────────
OOF <- list()
info_rows <- list()
seed_rows <- list()
for (mode in names(FR)) {
  fr <- FR[[mode]]
  n <- nrow(fr[[1]])
  foldmat <- make_folds(n, args$folds, args$repeats, args$seed)
  frc <- FRC[[mode]]
  if (!is.null(frc)) {
    if (!identical(frc[[1]]$id, fr[[1]]$id) || !identical(frc[[1]]$event, fr[[1]]$event))
      stop("the protein-free and parent imputed frames are not aligned", call. = FALSE)
    say(sprintf("[%s] the Clinical model reads imputation %s; the protein / NfL models %s", MODE_LABEL[[mode]],
                imputed_variant_for(mode_variant(mode), FALSE), imputed_variant_for(mode_variant(mode), TRUE)))
  }
  tasks <- expand.grid(model = names(MODELS), anchor = ANCHORS, imp = seq_along(fr), stringsAsFactors = FALSE)
  t0 <- Sys.time()
  out <- unlist(par_map(chunks(nrow(tasks), max(1, args$jobs)), function(js) lapply(js, function(k) {
    d <- if (tasks$model[k] == "clin" && !is.null(frc)) frc[[tasks$imp[k]]] else fr[[tasks$imp[k]]]
    r <- tryCatch(cv_spline(d, models_of(mode)[[tasks$model[k]]], time_col_for(tasks$anchor[k]), folds = foldmat, seed = args$seed, jobs = 1,
                            horizons = GRID, k = spec$k, scale = spec$scale, knot_rule = spec$knot_rule,
                            penalizer = spec$penalizer, ibs_grid = NULL),
                  error = function(err) err)
    if (inherits(r, "error")) return(list(task = k, error = conditionMessage(r)))
    list(task = k, oof = r$oof, per_seed = r$per_seed, failures = r$failures, n_fits = r$info$n_fits)
  })), recursive = FALSE)
  say(sprintf("[%s] %d CV runs (%d models x %d anchors x %d datasets) in %.1f s", MODE_LABEL[[mode]], nrow(tasks), length(MODELS),
              length(ANCHORS), length(fr), as.numeric(difftime(Sys.time(), t0, units = "secs"))))
  for (anchor in ANCHORS) {
    o <- list(id = fr[[1]]$id, t = fr[[1]][[time_col_for(anchor)]], e = fr[[1]]$event, lp = list(), S = list())
    keep <- rep(TRUE, n)
    for (m in names(MODELS)) {
      ks <- which(tasks$model == m & tasks$anchor == anchor)
      rr <- out[match(ks, vapply(out, `[[`, 0, "task"))]
      errs <- Filter(function(x) !is.null(x$error), rr)
      for (x in errs) {
        fail(part = "oof", mode = mode, anchor = anchor, model = m, imp = tasks$imp[x$task], stage = "cv", n = 1, error = x$error)
        say("ERROR [", mode, ", ", anchor, ", ", m, ", imputation ", tasks$imp[x$task], "]: ", x$error)
      }
      if (length(errs)) stop("a CV run failed (see above); fix it before reading any extra", call. = FALSE)
      nf <- 0
      for (x in rr) if (!is.null(x$failures) && nrow(x$failures)) {
        agg <- stats::aggregate(list(n = rep(1, nrow(x$failures))), list(stage = x$failures$stage, error = x$failures$error), sum)
        nf <- nf + sum(agg$n[agg$stage == "fit"])
        fail(part = "oof", mode = mode, anchor = anchor, model = m, imp = tasks$imp[x$task], agg)
      }
      lpm <- sapply(rr, function(x) x$oof$lp)
      if (!is.matrix(lpm)) lpm <- matrix(lpm, nrow = n)
      o$lp[[m]] <- rowMeans(lpm)                     # NA if any imputation has no prediction for this person
      o$S[[m]] <- Reduce(`+`, lapply(rr, function(x) as.matrix(x$oof[, paste0("S_", GRID)]))) / length(rr)
      keep <- keep & !is.na(o$lp[[m]]) & stats::complete.cases(o$S[[m]])
      ps <- do.call(rbind, lapply(rr, function(x) cbind(imp = tasks$imp[x$task], x$per_seed)))
      pl <- pool_metrics_mi(split(ps, ps$imp), metrics = intersect(c("C", "AUC_12", "AUC_24", "Brier_12", "Brier_24", "CalSlope", "CITL_24"),
                                                                    names(ps)))
      seed_rows[[length(seed_rows) + 1]] <- data.frame(mode = mode, anchor = anchor, model = m, pl, stringsAsFactors = FALSE)
      info_rows[[length(info_rows) + 1]] <- data.frame(mode = mode, anchor = anchor, model = m, label = MLAB[[m]],
                                                       imputation = if (mode == "cc") "none" else
                                                         imputed_variant_for(mode_variant(mode), m != "clin"), n = n,
                                                       events = sum(o$e), n_imp = length(fr), fits = sum(vapply(rr, `[[`, 0, "n_fits")),
                                                       failed_fits = nf, stringsAsFactors = FALSE)
    }
    if (!all(keep)) {
      say(sprintf("  [%s, %s] %s participants have no OOF prediction in some model (all fits for them failed): left out",
                  mode, anchor, sup(sum(!keep))))
      fail(part = "oof", mode = mode, anchor = anchor, model = "all", imp = NA, stage = "no prediction", n = sum(!keep), error = "")
      o$id <- o$id[keep]; o$t <- o$t[keep]; o$e <- o$e[keep]
      for (m in names(MODELS)) {
        o$lp[[m]] <- o$lp[[m]][keep]
        o$S[[m]] <- o$S[[m]][keep, , drop = FALSE]
      }
    }
    o$sub <- SUBV[match(o$id, SUBV$id), , drop = FALSE]
    OOF[[mode]][[anchor]] <- o
    # patient-level: private only
    saveRDS(o, file.path(pdir, sprintf("oof_%s_%s.rds", mode, anchor)))
    pt <- data.frame(id = o$id, time = o$t, event = o$e)
    for (m in names(MODELS)) {
      pt[[paste0("lp_", m)]] <- o$lp[[m]]
      for (h in HORIZONS) pt[[sprintf("S%d_%s", h, m)]] <- o$S[[m]][, match(h, GRID)]
    }
    utils::write.csv(pt, file.path(pdir, sprintf("oof_%s_%s.csv", mode, anchor)), row.names = FALSE)
  }
}
info <- do.call(rbind, info_rows)
write_tab(info, file.path(od, "oof_info.csv"), count_cols = c("n", "events", "failed_fits"))
write_tab(do.call(rbind, seed_rows), file.path(od, "cv_per_seed_summary.csv"), count_cols = character())
say("OOF scores (one row per participant) written to ", pdir, " only: never share that folder")
if (sum(info$failed_fits)) say(sprintf("failed model fits: %d of %d (failures.csv)", sum(info$failed_fits), sum(info$fits))) else
  say(sprintf("all %d model fits converged", sum(info$fits)))

# ── metric helpers ──────────────────────────────────────────────────────────────────────────────────────────────────
gcol <- function(h) match(h, GRID)
km_at <- function(t, e, h) {
  if (!length(t)) return(NA_real_)
  km <- .km_curve(t, e)
  .step_at(km$time, km$surv, h)
}
MET <- c("C", paste0("AUC_", HORIZONS), paste0("Brier_", HORIZONS), "IBS", "MAE", "CalSlope", "CalSlope_cox", "CITL_12", "CITL_24")
model_metrics <- function(t, e, lp, S) {
  out <- setNames(rep(NA_real_, length(MET)), MET)
  if (sum(e) < 5) return(out)
  out["C"] <- c_harrell(t, e, lp)
  for (h in HORIZONS) {
    out[paste0("AUC_", h)] <- auc_uno(t, e, t, e, lp, h)
    out[paste0("Brier_", h)] <- brier_ipcw(t, e, S[, gcol(h)], h)
  }
  out["IBS"] <- integrated_brier(t, e, S, GRID)
  out["MAE"] <- mae_months(t, e, lp, t, e, lp)   # months; tertile medians from the same (resampled) OOF scores
  out["CalSlope"] <- as.numeric(calib_slope_rp(t, e, lp, scale = spec$scale, k = spec$k))
  out["CalSlope_cox"] <- calib_slope(t, e, lp)
  out["CITL_12"] <- citl(t, e, S[, gcol(12)], 12)
  out["CITL_24"] <- citl(t, e, S[, gcol(24)], 24)
  out
}
all_metrics <- function(o, idx) sapply(names(MODELS), function(m) model_metrics(o$t[idx], o$e[idx], o$lp[[m]][idx], o$S[[m]][idx, , drop = FALSE]))
net_benefit <- function(t, e, risk, h, pts) {
  n <- length(t)
  vapply(pts, function(pt) {
    sel <- risk >= pt
    ns <- sum(sel)
    if (ns < 10) return(NA_real_)
    s <- km_at(t[sel], e[sel], h)
    ns / n * (1 - s) - ns / n * s * pt / (1 - pt)
  }, numeric(1))
}
death_rate_sel <- function(t, e, sel, h) if (sum(sel) < 5) NA_real_ else 1 - km_at(t[sel], e[sel], h)
top_fraction <- function(risk, frac) {
  k <- max(round(frac * length(risk)), 1)
  risk >= sort(risk, decreasing = TRUE)[k]
}
sub_metrics <- function(o, idx) unlist(lapply(names(MODELS), function(m) {
  t <- o$t[idx]; e <- o$e[idx]; lp <- o$lp[[m]][idx]
  setNames(c(if (sum(e) >= 2) c_harrell(t, e, lp) else NA_real_, auc_uno(t, e, t, e, lp, 24)), paste0(c("C_", "AUC24_"), m))
}))

BOOT <- list(); CAL <- list(); DCA <- list(); DCAG <- list(); SW <- list(); EF <- list(); SG <- list(); KMT <- list()

for (mode in names(OOF)) for (anchor in ANCHORS) {
  o <- OOF[[mode]][[anchor]]
  n <- length(o$t)
  tag <- sprintf("[%s, %s]", MODE_LABEL[[mode]], anchor)
  say("")
  say(sprintf("===== %s: n = %s, deaths = %s =====", tag, sup(n), sup(sum(o$e))))
  say("  clinical set: ", CLINSET[[mode]])
  say("  observed death risk (KM) by ", paste(sprintf("%d mo %.3f", HORIZONS, 1 - vapply(HORIZONS, function(h) km_at(o$t, o$e, h), 0)), collapse = ", "))

  # 1 bootstrap CIs
  t0 <- Sys.time()
  est <- all_metrics(o, seq_len(n))
  bi <- boot_idx(n, B, args$seed + 1)
  bt <- boot_apply(bi, function(ix) all_metrics(o, ix))
  rows <- list()
  for (mt in MET) {
    hib <- !(startsWith(mt, "Brier") || mt %in% c("IBS", "MAE"))
    for (m in names(MODELS)) {
      v <- vapply(bt, function(b) b[mt, m], 0)
      rows[[length(rows) + 1]] <- data.frame(mode = mode, anchor = anchor, model = m, label = MLAB[[m]], kind = "value", metric = mt,
                                             higher_is_better = if (mt %in% c("CalSlope", "CalSlope_cox", "CITL_12", "CITL_24")) NA else hib,
                                             estimate = est[mt, m], lo = q_lo(v), hi = q_hi(v), p_boot = NA_real_, n_boot_ok = sum(is.finite(v)))
    }
    if (!mt %in% c("CalSlope", "CalSlope_cox", "CITL_12", "CITL_24")) for (m in OTHERS) {
      v <- vapply(bt, function(b) b[mt, m] - b[mt, "clin"], 0)
      rows[[length(rows) + 1]] <- data.frame(mode = mode, anchor = anchor, model = m, label = paste(MLAB[[m]], "minus Clinical"),
                                             kind = "gain", metric = mt, higher_is_better = hib, estimate = est[mt, m] - est[mt, "clin"],
                                             lo = q_lo(v), hi = q_hi(v), p_boot = p_boot(v), n_boot_ok = sum(is.finite(v)))
    }
    # --all-combos: models with NfL also against clinical + NfL (kind "gain_vs_nfl"), so the proteins' gain on top of NfL
    if (isTRUE(args$all_combos) && "nfl" %in% names(MODELS) && !mt %in% c("CalSlope", "CalSlope_cox", "CITL_12", "CITL_24"))
      for (m in setdiff(names(MODELS)[vapply(MODELS, function(f) NFL %in% f, logical(1))], "nfl")) {
        v <- vapply(bt, function(b) b[mt, m] - b[mt, "nfl"], 0)
        rows[[length(rows) + 1]] <- data.frame(mode = mode, anchor = anchor, model = m, label = paste(MLAB[[m]], "minus Clinical + NfL"),
                                               kind = "gain_vs_nfl", metric = mt, higher_is_better = hib, estimate = est[mt, m] - est[mt, "nfl"],
                                               lo = q_lo(v), hi = q_hi(v), p_boot = p_boot(v), n_boot_ok = sum(is.finite(v)))
      }
    # --nfl-bench: paired head-to-head contrasts (kind "contrast"; estimate = first minus second, same resamples)
    if (isTRUE(args$nfl_bench) && !mt %in% c("CalSlope", "CalSlope_cox", "CITL_12", "CITL_24"))
      for (cp in CONTRASTS) if (all(cp %in% names(MODELS))) {
        v <- vapply(bt, function(b) b[mt, cp[1]] - b[mt, cp[2]], 0)
        rows[[length(rows) + 1]] <- data.frame(mode = mode, anchor = anchor, model = cp[1], label = paste(MLAB[[cp[1]]], "minus", MLAB[[cp[2]]]),
                                               kind = "contrast", metric = mt, higher_is_better = hib, estimate = est[mt, cp[1]] - est[mt, cp[2]],
                                               lo = q_lo(v), hi = q_hi(v), p_boot = p_boot(v), n_boot_ok = sum(is.finite(v)))
      }
  }
  bo <- do.call(rbind, rows)
  BOOT[[length(BOOT) + 1]] <- bo
  x <- bo[bo$metric %in% c("C", "AUC_24", "IBS", "CalSlope", "CITL_24"), ]
  x$txt <- ifelse(is.na(x$estimate), "", sprintf("%.3f [%.3f, %.3f]%s", x$estimate, x$lo, x$hi,
                                                 ifelse(is.na(x$p_boot), "", sprintf(" p=%.3f", x$p_boot))))
  w <- stats::reshape(x[, c("label", "metric", "txt")], idvar = "label", timevar = "metric", direction = "wide")
  names(w) <- sub("^txt\\.", "", names(w))
  say(sprintf("  1 bootstrap 95%% CIs (%d resamples, %.0f s):", B, as.numeric(difftime(Sys.time(), t0, units = "secs"))))
  say_table(w)

  # 2 calibration curves (deciles)
  for (m in names(MODELS)) for (h in c(12, 24)) {
    risk <- 1 - o$S[[m]][, gcol(h)]
    ng <- if (n >= 100) 10 else 5
    g <- cut(rank(risk, ties.method = "first"), ng, labels = FALSE)
    for (k in seq_len(ng)) {
      s <- g == k
      km <- summary(survival::survfit(survival::Surv(o$t[s], o$e[s]) ~ 1), times = h, extend = TRUE)
      CAL[[length(CAL) + 1]] <- data.frame(mode = mode, anchor = anchor, model = m, horizon = h, group = k, n = sum(s), events = sum(o$e[s]),
                                           predicted_risk = mean(risk[s]), observed_risk = 1 - km$surv, observed_lo = 1 - km$upper,
                                           observed_hi = 1 - km$lower)
    }
  }

  # 3 decision curves
  bi2 <- boot_idx(n, B_SUB, args$seed + 2)
  for (h in DCA_H) {
    s_all <- km_at(o$t, o$e, h)
    risk <- lapply(o$S, function(S) 1 - S[, gcol(h)])
    nb <- sapply(names(MODELS), function(m) net_benefit(o$t, o$e, risk[[m]], h, PTS))
    DCA[[length(DCA) + 1]] <- data.frame(mode = mode, anchor = anchor, horizon = h, threshold = PTS,
                                         treat_all = (1 - s_all) - s_all * PTS / (1 - PTS), treat_none = 0,
                                         setNames(as.data.frame(nb), paste0("nb_", names(MODELS))))
    est_g <- sapply(OTHERS, function(m) net_benefit(o$t, o$e, risk[[m]], h, NB_PTS) - net_benefit(o$t, o$e, risk$clin, h, NB_PTS))
    if (!is.matrix(est_g)) est_g <- matrix(est_g, nrow = length(NB_PTS), dimnames = list(NULL, OTHERS))
    bg <- boot_apply(bi2, function(ix) {
      base_nb <- net_benefit(o$t[ix], o$e[ix], risk$clin[ix], h, NB_PTS)
      sapply(OTHERS, function(m) net_benefit(o$t[ix], o$e[ix], risk[[m]][ix], h, NB_PTS) - base_nb)
    })
    for (m in OTHERS) for (j in seq_along(NB_PTS)) {
      v <- vapply(bg, function(b) matrix(b, nrow = length(NB_PTS), dimnames = list(NULL, OTHERS))[j, m], 0)
      DCAG[[length(DCAG) + 1]] <- data.frame(mode = mode, anchor = anchor, horizon = h, threshold = NB_PTS[j], model = m,
                                             comparison = paste(MLAB[[m]], "minus Clinical"), nb_gain = est_g[j, m],
                                             per_100 = 100 * est_g[j, m], lo_per_100 = 100 * q_lo(v), hi_per_100 = 100 * q_hi(v),
                                             n_boot_ok = sum(is.finite(v)))
    }
  }
  dg <- do.call(rbind, Filter(function(z) z$mode[1] == mode && z$anchor[1] == anchor, DCAG))
  say("  3 net-benefit gain over Clinical per 100 participants (trial enrichment), bootstrap 95% CI:")
  dg$txt <- ifelse(is.na(dg$per_100), "n/a", sprintf("%+.1f [%+.1f, %+.1f]", dg$per_100, dg$lo_per_100, dg$hi_per_100))
  w <- stats::reshape(dg[, c("horizon", "model", "threshold", "txt")], idvar = c("horizon", "model"), timevar = "threshold", direction = "wide")
  names(w) <- sub("^txt\\.", "pt ", names(w))
  say_table(w)

  # 4 threshold sensitivity and equal fraction (bootstrap B)
  bi3 <- boot_idx(n, B, args$seed + 3)
  for (h in DCA_H) {
    risk <- lapply(o$S, function(S) 1 - S[, gcol(h)])
    base_rate <- 1 - km_at(o$t, o$e, h)
    bs <- boot_apply(bi3, function(ix) {
      t <- o$t[ix]; e <- o$e[ix]
      cn <- net_benefit(t, e, risk$clin[ix], h, SWEEP_PTS)
      cf <- vapply(FRACS, function(f) death_rate_sel(t, e, top_fraction(risk$clin[ix], f), h), 0)
      lapply(setNames(OTHERS, OTHERS), function(m) list(
        nb = net_benefit(t, e, risk[[m]][ix], h, SWEEP_PTS) - cn,
        fr = vapply(FRACS, function(f) death_rate_sel(t, e, top_fraction(risk[[m]][ix], f), h), 0) - cf))
    })
    for (m in OTHERS) {
      est_nb <- net_benefit(o$t, o$e, risk[[m]], h, SWEEP_PTS) - net_benefit(o$t, o$e, risk$clin, h, SWEEP_PTS)
      for (j in seq_along(SWEEP_PTS)) {
        pt <- SWEEP_PTS[j]
        v <- vapply(bs, function(b) b[[m]]$nb[j], 0)
        sc <- risk$clin >= pt
        sm <- risk[[m]] >= pt
        SW[[length(SW) + 1]] <- data.frame(
          mode = mode, anchor = anchor, horizon = h, model = m, threshold = pt, death_rate_all = base_rate,
          n_selected_clin = sum(sc), pct_selected_clin = if (sum(sc) %in% 1:4) NA else 100 * mean(sc),
          n_selected_model = sum(sm), pct_selected_model = if (sum(sm) %in% 1:4) NA else 100 * mean(sm),
          death_rate_sel_clin = death_rate_sel(o$t, o$e, sc, h), death_rate_sel_model = death_rate_sel(o$t, o$e, sm, h),
          nb_gain_per_100 = 100 * est_nb[j], lo = if (sum(is.finite(v)) > 20) 100 * q_lo(v) else NA,
          hi = if (sum(is.finite(v)) > 20) 100 * q_hi(v) else NA)
      }
      for (j in seq_along(FRACS)) {
        dc <- death_rate_sel(o$t, o$e, top_fraction(risk$clin, FRACS[j]), h)
        dm <- death_rate_sel(o$t, o$e, top_fraction(risk[[m]], FRACS[j]), h)
        v <- vapply(bs, function(b) b[[m]]$fr[j], 0)
        EF[[length(EF) + 1]] <- data.frame(mode = mode, anchor = anchor, horizon = h, model = m, fraction_selected = FRACS[j],
                                           death_rate_all = base_rate, death_rate_clin = dc, death_rate_model = dm, diff = dm - dc,
                                           lo = q_lo(v), hi = q_hi(v), n_boot_ok = sum(is.finite(v)))
      }
    }
  }
  ef <- do.call(rbind, Filter(function(z) z$mode[1] == mode && z$anchor[1] == anchor, EF))
  say("  4 equal-fraction comparison: death rate among the top x% by predicted risk, model minus Clinical (percentage points):")
  ef$txt <- sprintf("%+.1f [%+.1f, %+.1f]", 100 * ef$diff, 100 * ef$lo, 100 * ef$hi)
  w <- stats::reshape(ef[, c("horizon", "model", "fraction_selected", "txt")], idvar = c("horizon", "model"), timevar = "fraction_selected",
                      direction = "wide")
  names(w) <- sub("^txt\\.", "top ", names(w))
  say_table(w)

  # 5 subgroups (observed values only)
  sv <- o$sub
  defs <- list()
  defs[["Sex"]] <- list(var = sv$sex_female, levels = list("Male" = sv$sex_female == 0, "Female" = sv$sex_female == 1))
  am <- stats::median(sv$age_samp, na.rm = TRUE)
  defs[["Age at sampling"]] <- list(var = sv$age_samp, levels = setNames(list(sv$age_samp < am, sv$age_samp >= am),
                                                                         c(sprintf("< median (%.0f y)", am), "≥ median")))
  if (any(!is.na(sv$bulbar)))
    defs[["Onset site"]] <- list(var = sv$bulbar, levels = list("Limb / other" = sv$bulbar == 0, "Bulbar" = sv$bulbar == 1))
  if (any(!is.na(sv$slope))) {
    sm <- stats::median(sv$slope, na.rm = TRUE)
    defs[["ALSFRS-R slope"]] <- list(var = sv$slope, levels = setNames(list(sv$slope < sm, sv$slope >= sm),
                                                                       c(sprintf("< median (%.2f/mo)", sm), "≥ median")))
  }
  if ("centre" %in% names(sv)) {
    ce <- sv$centre
    cs <- sort(unique(ce[!is.na(ce)]))
    big <- cs[vapply(cs, function(c) sum(ce == c, na.rm = TRUE) >= args$min_n && sum(o$e[ce == c & !is.na(ce)]) >= args$min_events, TRUE)]
    if (length(big) >= 2) {
      defs[["Centre"]] <- list(var = ifelse(ce %in% big, ce, NA), levels = setNames(lapply(big, function(c) !is.na(ce) & ce == c), big))
      if (length(big) < length(cs)) say(sprintf("  centre: %d centre(s) with too few participants are left out of the centre subgroup", length(cs) - length(big)))
    } else if (length(cs) > 1) say("  centre: fewer than 2 centres with enough participants; no centre subgroup")
  }
  bi4 <- boot_idx(n, B_SUB, args$seed + 4)
  groups <- c(list(list(sub = "Overall", level = "All participants", mask = rep(TRUE, n))),
              unlist(lapply(names(defs), function(dn) lapply(names(defs[[dn]]$levels), function(ln)
                list(sub = dn, level = ln, mask = !is.na(defs[[dn]]$levels[[ln]]) & defs[[dn]]$levels[[ln]]))), recursive = FALSE))
  # interaction tests: LR test of score x subgroup in a Cox model (rows with a known subgroup)
  pint <- list()
  for (dn in names(defs)) {
    lv <- defs[[dn]]$levels
    gv <- rep(NA_character_, n)
    for (ln in names(lv)) gv[!is.na(lv[[ln]]) & lv[[ln]]] <- ln
    rows_k <- !is.na(gv)
    enough <- all(vapply(names(lv), function(ln) sum(gv == ln, na.rm = TRUE) >= args$min_n &&
                           sum(o$e[which(gv == ln)]) >= args$min_events, TRUE))
    for (m in names(MODELS)) {
      if (!enough) { pint[[dn]][[m]] <- c(p = NA, note = "too few"); next }
      z <- o$lp[[m]][rows_k]
      dd <- data.frame(t = o$t[rows_k], e = o$e[rows_k], z = (z - mean(z)) / stats::sd(z), g = factor(gv[rows_k]))
      r <- tryCatch({
        f0 <- survival::coxph(survival::Surv(t, e) ~ z + g, data = dd)
        f1 <- survival::coxph(survival::Surv(t, e) ~ z * g, data = dd)
        stats::pchisq(2 * (f1$loglik[2] - f0$loglik[2]), df = nlevels(dd$g) - 1, lower.tail = FALSE)
      }, error = function(err) err, warning = function(w) w)
      if (inherits(r, "condition")) {
        fail(part = "subgroups", mode = mode, anchor = anchor, model = m, imp = NA, stage = paste("interaction test", dn), n = 1,
             error = conditionMessage(r))
        pint[[dn]][[m]] <- c(p = NA, note = paste("interaction test failed:", conditionMessage(r)))
      } else pint[[dn]][[m]] <- c(p = r, note = "")
    }
  }
  for (gk in groups) {
    ids <- which(gk$mask)
    ev <- sum(o$e[ids])
    row <- data.frame(mode = mode, anchor = anchor, subgroup = gk$sub, level = gk$level, n = length(ids), events = ev, note = "",
                      stringsAsFactors = FALSE)
    if (length(ids) < args$min_n || ev < args$min_events) {
      row$note <- sprintf("too few (n < %d or deaths < %d)", args$min_n, args$min_events)
      SG[[length(SG) + 1]] <- row
      next
    }
    os <- list(t = o$t[ids], e = o$e[ids], lp = lapply(o$lp, `[`, ids))
    e0 <- sub_metrics(os, seq_along(ids))
    bix <- boot_idx(length(ids), B_SUB, args$seed + 5)
    bs <- boot_apply(bix, function(ix) sub_metrics(os, ix))
    bs <- do.call(rbind, bs)
    for (m in names(MODELS)) for (mt in c("C", "AUC24")) {
      k <- paste0(mt, "_", m)
      row[[k]] <- e0[[k]]; row[[paste0(k, "_lo")]] <- q_lo(bs[, k]); row[[paste0(k, "_hi")]] <- q_hi(bs[, k])
    }
    for (m in OTHERS) for (mt in c("C", "AUC24")) {
      k <- paste0(mt, "_", m)
      kc <- paste0(mt, "_clin")
      v <- bs[, k] - bs[, kc]
      row[[paste0("d", k)]] <- e0[[k]] - e0[[kc]]; row[[paste0("d", k, "_lo")]] <- q_lo(v); row[[paste0("d", k, "_hi")]] <- q_hi(v)
    }
    if (gk$sub != "Overall") for (m in names(MODELS)) {
      row[[paste0("p_interaction_", m)]] <- as.numeric(pint[[gk$sub]][[m]][["p"]])
      if (nzchar(pint[[gk$sub]][[m]][["note"]]) && !nzchar(row$note)) row$note <- pint[[gk$sub]][[m]][["note"]]
    }
    SG[[length(SG) + 1]] <- row
  }
  for (dn in names(defs)) {
    nmiss <- sum(is.na(defs[[dn]]$var))
    if (nmiss) SG[[length(SG) + 1]] <- data.frame(mode = mode, anchor = anchor, subgroup = dn, level = "Unknown (left out)", n = nmiss,
                                                  events = sum(o$e[is.na(defs[[dn]]$var)]), note = "value not observed; not analysed")
  }
  sgm <- bind(Filter(function(z) z$mode[1] == mode && z$anchor[1] == anchor, SG))
  for (k in setdiff(c("C_clin", "C_gi", "dC_gi", "dC_gi_lo", "dC_gi_hi", "p_interaction_gi"), names(sgm))) sgm[[k]] <- NA
  sgm$n <- sup(sgm$n); sgm$events <- sup(sgm$events)
  say("  5 subgroups (C-index, Clinical + GSN + IGFBP2 vs Clinical; interaction = score x subgroup, LR test):")
  say_table(sgm[, c("subgroup", "level", "n", "events", "C_clin", "C_gi", "dC_gi", "dC_gi_lo", "dC_gi_hi", "p_interaction_gi", "note")])

  # 6 KM by tertile (table rows; the figure is drawn below)
  xmax <- min(args$km_xmax, ceiling(max(o$t) / 12) * 12)
  step <- if (xmax > 72) 24 else 12
  ticks <- seq(0, xmax, by = step)
  for (m in names(MODELS)) {
    lp <- o$lp[[m]]
    cuts <- stats::quantile(lp, c(1 / 3, 2 / 3), type = 7, names = FALSE)
    tert <- factor(1 + (lp > cuts[1]) + (lp > cuts[2]), 1:3, c("Low", "Intermediate", "High"))
    lr <- tryCatch({
      sd <- survival::survdiff(survival::Surv(o$t, o$e) ~ tert)
      stats::pchisq(sd$chisq, df = length(sd$n) - 1, lower.tail = FALSE)
    }, error = function(err) { fail(part = "km", mode = mode, anchor = anchor, model = m, imp = NA, stage = "log-rank", n = 1,
                                    error = conditionMessage(err)); NA_real_ })
    for (tl in levels(tert)) {
      s <- tert == tl
      sf <- summary(survival::survfit(survival::Surv(o$t[s], o$e[s]) ~ 1), times = ticks, extend = TRUE)
      KMT[[length(KMT) + 1]] <- data.frame(mode = mode, anchor = anchor, model = m, tertile = tl, n_tertile = sum(s), deaths_tertile = sum(o$e[s]),
                                           time = sf$time, n_at_risk = sf$n.risk, deaths_by_time = cumsum(sf$n.event), surv = sf$surv,
                                           lower = sf$lower, upper = sf$upper, logrank_p = lr)
    }
  }
}

# ── write tables ────────────────────────────────────────────────────────────────────────────────────────────────────
BOOTd <- bind(BOOT); CALd <- bind(CAL); DCAd <- bind(DCA); DCAGd <- bind(DCAG); SWd <- bind(SW); EFd <- bind(EF); SGd <- bind(SG); KMTd <- bind(KMT)
write_tab(BOOTd, file.path(od, "bootstrap_ci.csv"), count_cols = character())
write_tab(CALd, file.path(od, "calibration_deciles.csv"), count_cols = c("n", "events"))
write_tab(DCAd, file.path(od, "dca_curves.csv"), count_cols = character())
write_tab(DCAGd, file.path(od, "dca_gain.csv"), count_cols = character())
write_tab(SWd, file.path(od, "threshold_sweep.csv"), count_cols = c("n_selected_clin", "n_selected_model"))
write_tab(EFd, file.path(od, "equal_fraction.csv"), count_cols = character())
write_tab(SGd, file.path(od, "subgroups.csv"), count_cols = c("n", "events"))
write_tab(KMTd, file.path(od, "km_tertiles.csv"), count_cols = c("n_tertile", "deaths_tertile", "n_at_risk", "deaths_by_time"))
FL <- bind(FAIL)
if (is.null(FL)) FL <- data.frame(part = character(), mode = character(), anchor = character(), model = character(), imp = integer(),
                                  stage = character(), n = integer(), error = character())
write_tab(FL, file.path(od, "failures.csv"), count_cols = character())

# ── figures ─────────────────────────────────────────────────────────────────────────────────────────────────────────
fig_try <- function(name, expr) {
  r <- tryCatch({ expr; NULL }, error = function(err) err)
  if (!is.null(r)) {
    say("ERROR: figure ", name, " failed: ", conditionMessage(r))
    fail(part = "figure", mode = NA, anchor = NA, model = NA, imp = NA, stage = name, n = 1, error = conditionMessage(r))
  }
}
mcol <- setNames(MCOL, MSHORT)
for (mode in intersect(FIG_MODES, names(OOF))) {
  mt <- sub(" \\((.*)\\)$", ", \\1", MODE_LABEL[[mode]])     # titles put the label in parentheses: avoid nesting them
  sfx <- paste0("_", mode)

  fig_try("gain_forest", {
    g <- BOOTd[BOOTd$mode == mode & BOOTd$kind == "gain" & BOOTd$metric %in% c("C", "AUC_12", "AUC_24", "Brier_24", "IBS", "MAE"), ]
    g$panel <- factor(ifelse(g$metric == "MAE", "Median absolute error (months)", "Discrimination and prediction error"),
                      levels = c("Discrimination and prediction error", "Median absolute error (months)"))
    g$metric <- factor(c(C = "C-index", AUC_12 = "AUC 12 mo", AUC_24 = "AUC 24 mo", Brier_24 = "Brier 24 mo (lower is better)",
                         IBS = "IBS 6-36 mo (lower is better)", MAE = "MAE (lower is better)")[g$metric],
                       levels = rev(c("C-index", "AUC 12 mo", "AUC 24 mo", "Brier 24 mo (lower is better)", "IBS 6-36 mo (lower is better)",
                                      "MAE (lower is better)")))
    g$model <- factor(unname(MSHORT[g$model]), levels = rev(unname(MSHORT[OTHERS])))
    g$anchor <- factor(ALAB[g$anchor], levels = ALAB)
    g$est_ <- g$estimate
    forest <- function(d, xlab, title = NULL) {
      ggplot(d, aes(estimate, metric, colour = model)) +
        geom_vline(xintercept = 0, linetype = "dashed", colour = PAL$null, linewidth = 0.4) +
        geom_linerange(aes(xmin = ifelse(is.na(lo), est_, lo), xmax = ifelse(is.na(hi), est_, hi)), linewidth = 0.5,
                       position = position_dodge(width = 0.7)) +
        geom_point(size = 1.6, position = position_dodge(width = 0.7)) +
        facet_wrap(~anchor, nrow = 1) +
        scale_colour_manual(values = mcol, name = NULL, breaks = unname(MSHORT[OTHERS])) +
        labs(x = xlab, y = NULL, title = title) +
        theme_paper(8)
    }
    p_top <- forest(g[g$panel != "Median absolute error (months)", ], "Gain over the clinical model (bootstrap 95% CI, OOF scores fixed)",
                    sprintf("Gain over the clinical model (%s)", mt))
    p_mae <- forest(g[g$panel == "Median absolute error (months)", ], "Change in median absolute error, months (deaths only; negative = better)") +
      theme(strip.text = element_blank())
    p <- (p_top / p_mae) + patchwork::plot_layout(heights = c(5, 1.2), guides = "collect") & theme(legend.position = "bottom")
    save_plot(p, file.path(od, paste0("fig_gain_forest", sfx)), width = 8, height = 1.9 + 0.45 * 6 * max(1, length(OTHERS) / 2))
  })

  fig_try("calibration", {
    cd <- CALd[CALd$mode == mode, ]
    cd$model <- factor(unname(MSHORT[cd$model]), levels = unname(MSHORT))
    cd$panel <- factor(paste0(ALAB[cd$anchor], ", ", cd$horizon, " months"),
                       levels = paste0(rep(ALAB, each = 2), ", ", c(12, 24), " months"))
    p <- ggplot(cd, aes(predicted_risk, observed_risk, colour = model)) +
      geom_abline(slope = 1, intercept = 0, linetype = "dashed", colour = PAL$null, linewidth = 0.4) +
      geom_line(linewidth = 0.4) + geom_point(size = 1) +
      facet_grid(model ~ panel) +
      scale_colour_manual(values = mcol, guide = "none") +
      coord_equal(xlim = c(0, 1), ylim = c(0, 1)) +
      geom_linerange(aes(ymin = pmax(observed_lo, 0), ymax = pmin(observed_hi, 1)), linewidth = 0.3, alpha = 0.5) +
      scale_x_continuous(breaks = c(0, 0.5, 1), labels = c("0", "0.5", "1")) + scale_y_continuous(breaks = c(0, 0.5, 1), labels = c("0", "0.5", "1")) +
      labs(x = "Predicted risk of death (OOF)", y = "Observed risk (Kaplan-Meier, 95% CI)",
           title = sprintf("Calibration by decile of predicted risk (%s)", mt)) +
      theme_paper(7.5) + theme(strip.text.y = element_text(angle = 0, hjust = 0))
    save_plot(p, file.path(od, paste0("fig_calibration", sfx)), width = 8.4, height = 1.75 * length(MODELS) + 0.8)
  })

  fig_try("dca", {
    dd <- DCAd[DCAd$mode == mode, ]
    long <- do.call(rbind, lapply(c("treat_all", "treat_none", paste0("nb_", names(MODELS))), function(k)
      data.frame(anchor = dd$anchor, horizon = dd$horizon, threshold = dd$threshold, curve = k, nb = dd[[k]])))
    lab <- c(treat_all = "Enrol all", treat_none = "Enrol none", setNames(MSHORT, paste0("nb_", names(MODELS))))
    long$curve <- factor(lab[long$curve], levels = lab)
    long$panel <- factor(paste0(ALAB[long$anchor], ", death by ", long$horizon, " months"),
                         levels = paste0(rep(ALAB, each = length(DCA_H)), ", death by ", DCA_H, " months"))
    long <- long[!is.na(long$nb) & long$nb >= -0.05, ]
    cols <- c("Enrol all" = PAL$null, "Enrol none" = PAL$ink, mcol)
    p <- ggplot(long, aes(threshold, nb, colour = curve, linetype = curve)) +
      geom_line(linewidth = 0.55) +
      facet_wrap(~panel, nrow = 2, scales = "free_y") +
      scale_colour_manual(values = cols, name = NULL) +
      scale_linetype_manual(values = c("Enrol all" = "dashed", "Enrol none" = "dotted", setNames(rep("solid", length(MSHORT)), MSHORT)), name = NULL) +
      scale_x_continuous(limits = range(PTS)) +
      labs(x = "Threshold risk of death (enrol if predicted risk is above it)", y = "Net benefit (curves cut at -0.05; < 10 enrolled not shown)",
           title = sprintf("Decision curves for trial enrichment (%s)", mt)) +
      theme_paper(8) + theme(legend.position = "bottom")
    save_plot(p, file.path(od, paste0("fig_dca", sfx)), width = 8, height = 6.2)
  })

  fig_try("threshold", {
    a <- SWd[SWd$mode == mode, ]
    b <- EFd[EFd$mode == mode, ]
    a$panel <- factor(paste0(ALAB[a$anchor], ", ", a$horizon, " mo"), levels = paste0(rep(ALAB, each = length(DCA_H)), ", ", DCA_H, " mo"))
    b$panel <- factor(paste0(ALAB[b$anchor], ", ", b$horizon, " mo"), levels = levels(a$panel))
    a$model <- factor(unname(MSHORT[a$model]), levels = unname(MSHORT[OTHERS])); b$model <- factor(unname(MSHORT[b$model]), levels = unname(MSHORT[OTHERS]))
    a <- a[!is.na(a$nb_gain_per_100), ]; b <- b[!is.na(b$diff), ]
    b$frac <- factor(sprintf("top %d%%", round(100 * b$fraction_selected)), levels = sprintf("top %d%%", round(100 * FRACS)))
    pd <- position_dodge(width = 0.06)
    p1 <- ggplot(a, aes(threshold, nb_gain_per_100, colour = model)) +
      geom_hline(yintercept = 0, linetype = "dashed", colour = PAL$null, linewidth = 0.4) +
      geom_linerange(aes(ymin = ifelse(is.na(lo), nb_gain_per_100, lo), ymax = ifelse(is.na(hi), nb_gain_per_100, hi)), linewidth = 0.45, position = pd) + geom_point(size = 1.3, position = pd) +
      facet_wrap(~panel, nrow = 1) + scale_colour_manual(values = mcol, name = NULL) +
      scale_x_continuous(breaks = c(0.1, 0.3, 0.5, 0.7)) +
      labs(x = "Risk threshold", y = "Net-benefit gain\nper 100 participants", title = sprintf("Threshold sensitivity and equal-fraction comparison (%s)", mt)) +
      theme_paper(8) + theme(legend.position = "none")
    pd2 <- position_dodge(width = 0.6)
    p2 <- ggplot(b, aes(frac, 100 * diff, colour = model)) +
      geom_hline(yintercept = 0, linetype = "dashed", colour = PAL$null, linewidth = 0.4) +
      geom_linerange(aes(ymin = 100 * ifelse(is.na(lo), diff, lo), ymax = 100 * ifelse(is.na(hi), diff, hi)), linewidth = 0.45, position = pd2) + geom_point(size = 1.3, position = pd2) +
      facet_wrap(~panel, nrow = 1) + scale_colour_manual(values = mcol, name = NULL) +
      labs(x = "Participants selected by predicted risk", y = "Death rate among selected,\nmodel minus Clinical (points)") +
      theme_paper(8) + theme(legend.position = "bottom", axis.text.x = element_text(angle = 30, hjust = 1))
    save_plot(p1 / p2, file.path(od, paste0("fig_threshold", sfx)), width = 2.4 * nlevels(a$panel) + 1, height = 5.8)
  })

  fig_try("subgroup_forest", {
    s <- SGd[SGd$mode == mode & !is.na(SGd$dC_gi), ]
    s <- do.call(rbind, lapply(OTHERS, function(m) data.frame(anchor = s$anchor, row = ifelse(s$subgroup == "Overall", "All participants",
                                                                                          paste0(s$subgroup, ": ", s$level)),
                                                         n = s$n, model = m, est = s[[paste0("dC_", m)]], lo = s[[paste0("dC_", m, "_lo")]],
                                                         hi = s[[paste0("dC_", m, "_hi")]])))
    s$est_ <- s$est
    s$rowlab <- paste0(s$row, "  (n=", sup(s$n), ")")
    s$anchor <- factor(ALAB[s$anchor], levels = ALAB)
    s$model <- factor(unname(MSHORT[s$model]), levels = rev(unname(MSHORT[OTHERS])))
    ord <- unique(s$row)
    s$row <- factor(s$row, levels = rev(ord))
    p <- ggplot(s, aes(est, row, colour = model)) +
      geom_vline(xintercept = 0, linetype = "dashed", colour = PAL$null, linewidth = 0.4) +
      geom_linerange(aes(xmin = ifelse(is.na(lo), est_, lo), xmax = ifelse(is.na(hi), est_, hi)), linewidth = 0.45, position = position_dodge(width = 0.7)) +
      geom_point(size = 1.3, position = position_dodge(width = 0.7)) +
      facet_wrap(~anchor, nrow = 1) +
      scale_colour_manual(values = mcol, name = NULL, breaks = unname(MSHORT[OTHERS])) +
      labs(x = "Gain in C-index over the clinical model (bootstrap 95% CI)", y = NULL,
           title = sprintf("Subgroups (%s)", mt), caption = "Cells with < 20 participants or < 5 deaths are not shown (subgroups.csv).") +
      theme_paper(8) + theme(legend.position = "bottom", plot.caption = element_text(hjust = 0, colour = PAL$grey))
    save_plot(p, file.path(od, paste0("fig_subgroup_forest", sfx)), width = 8.4, height = 1.6 + 0.24 * length(ord) * max(1, length(OTHERS) / 1.5))
  })

  fig_try("km", {
    # top row: clinical, + GSN + IGFBP2, + GSN + IGFBP2 + MEGF10; bottom row: the same with NfL (where available)
    km_models <- intersect(c("clin", "gi", "gim", "nfl", "gin", "ginm"), names(MODELS))
    km_ncol <- min(3, length(km_models))
    TCOL <- c(Low = PAL$low, Intermediate = PAL$mid, High = PAL$high)
    panels <- list()
    for (anchor in ANCHORS) for (m in km_models) {
      o <- OOF[[mode]][[anchor]]
      lp <- o$lp[[m]]
      cuts <- stats::quantile(lp, c(1 / 3, 2 / 3), type = 7, names = FALSE)
      tert <- factor(1 + (lp > cuts[1]) + (lp > cuts[2]), 1:3, names(TCOL))
      xmax <- min(args$km_xmax, ceiling(max(o$t) / 12) * 12)
      step <- if (xmax > 72) 24 else 12
      ticks <- seq(0, xmax, by = step)
      cur <- list(); cens <- list()
      for (tl in names(TCOL)) {
        s <- tert == tl
        sf <- survival::survfit(survival::Surv(o$t[s], o$e[s]) ~ 1)
        tt <- c(0, sf$time); ss <- c(1, sf$surv); lo <- c(1, sf$lower); hi <- c(1, sf$upper)
        lo[is.na(lo)] <- ss[is.na(lo)]; hi[is.na(hi)] <- ss[is.na(hi)]   # no band where the CI is undefined (S = 0)
        keep <- tt <= xmax
        tt <- c(tt[keep], xmax); ss <- c(ss[keep], ss[keep][sum(keep)]); lo <- c(lo[keep], lo[keep][sum(keep)]); hi <- c(hi[keep], hi[keep][sum(keep)])
        k <- length(tt)
        # stepped ribbon: each value holds until the next time
        cur[[tl]] <- data.frame(tertile = tl, time = c(rbind(tt[-k], tt[-1])), surv = rep(ss[-k], each = 2), lo = rep(lo[-k], each = 2),
                                hi = rep(hi[-k], each = 2))
        ct <- o$t[s & o$e == 0 & o$t <= xmax]
        if (length(ct)) cens[[tl]] <- data.frame(tertile = tl, time = ct, surv = .step_at(sf$time, sf$surv, ct))
      }
      cur <- do.call(rbind, cur); cens <- do.call(rbind, cens)
      labs_t <- vapply(names(TCOL), function(tl) sprintf("%s (n=%s, deaths=%s)", tl, sup(sum(tert == tl)), sup(sum(o$e[tert == tl]))), "")
      sd <- survival::survdiff(survival::Surv(o$t, o$e) ~ tert)
      lrp <- stats::pchisq(sd$chisq, df = length(sd$n) - 1, lower.tail = FALSE)
      cur$tertile <- factor(cur$tertile, levels = names(TCOL))
      pm <- ggplot(cur, aes(time, surv, colour = tertile, fill = tertile)) +
        geom_ribbon(aes(ymin = lo, ymax = hi), alpha = 0.15, colour = NA) +
        geom_line(linewidth = 0.55) +
        scale_colour_manual(values = TCOL, labels = labs_t, name = NULL) + scale_fill_manual(values = TCOL, labels = labs_t, name = NULL) +
        scale_x_continuous(breaks = ticks, limits = c(0, xmax), expand = expansion(mult = c(0.05, 0.03))) +
        scale_y_continuous(limits = c(0, 1), breaks = c(0, 0.5, 1)) +
        labs(x = "Months", y = "Survival", title = sprintf("%s, %s", ALAB[[anchor]], MSHORT[[m]]),
             subtitle = if (is.na(lrp)) "log-rank p not available" else if (lrp < 1e-4) "log-rank p < 0.0001" else sprintf("log-rank p = %s", signif(lrp, 2))) +
        theme_paper(7.5) + theme(legend.position = c(0.98, 0.98), legend.justification = c(1, 1), legend.key.size = unit(0.6, "lines"),
                                 legend.background = element_blank(), plot.subtitle = element_text(colour = PAL$grey, size = 7))
      if (!is.null(cens)) {
        cens$tertile <- factor(cens$tertile, levels = names(TCOL))
        pm <- pm + geom_point(data = cens, aes(time, surv, colour = tertile), shape = 124, size = 1.2, inherit.aes = FALSE, show.legend = FALSE)
      }
      rt <- do.call(rbind, lapply(names(TCOL), function(tl) {
        s <- tert == tl
        sf <- summary(survival::survfit(survival::Surv(o$t[s], o$e[s]) ~ 1), times = ticks, extend = TRUE)
        data.frame(tertile = tl, time = sf$time, n = sup(sf$n.risk))
      }))
      rt$tertile <- factor(rt$tertile, levels = rev(names(TCOL)))
      ptab <- ggplot(rt, aes(time, tertile, label = n, colour = tertile)) +
        geom_text(size = 2.3, family = FONT, show.legend = FALSE) +
        scale_colour_manual(values = TCOL) +
        scale_x_continuous(breaks = ticks, limits = c(0, xmax), expand = expansion(mult = c(0.05, 0.03))) +
        coord_cartesian(clip = "off") +
        labs(x = NULL, y = NULL, subtitle = "Number at risk") +
        theme_paper(7) + theme(axis.line = element_blank(), axis.ticks = element_blank(), axis.text.x = element_blank(),
                               plot.subtitle = element_text(size = 6.5, colour = PAL$grey, margin = margin(0, 0, 1, 0)))
      panels[[length(panels) + 1]] <- pm / ptab + plot_layout(heights = c(4, 1.1))
    }
    p <- wrap_plots(panels, ncol = km_ncol) +
      plot_annotation(title = sprintf("Kaplan-Meier by tertile of the out-of-fold risk score (%s)", mt),
                      theme = theme(plot.title = element_text(family = FONT, face = "bold", size = 9)))
    save_plot(p, file.path(od, paste0("fig_km", sfx)), width = 3.4 * km_ncol, height = 4.6 * ceiling(length(panels) / km_ncol) + 0.4)
  })
}

say("")
say("Notes for the reader")
say("  * Every CI is a participant bootstrap of fixed OOF scores (averaged over CV repeats and, for imputed data, over")
say("    imputations); model refitting is not in the bootstrap, so the intervals are somewhat too narrow for a new cohort.")
say("  * Subgroups are defined by observed values only; the interaction p is a likelihood-ratio test of the standardised")
say("    OOF score x subgroup in a Cox model, so it asks whether the score's hazard ratio differs between subgroups.")
say("  * Decision curves are framed as trial enrichment: net benefit = deaths captured among the enrolled minus enrolled")
say("    survivors weighted by pt / (1 - pt), per participant screened (Kaplan-Meier for censoring).")
FL <- bind(FAIL)
if (!is.null(FL)) write_tab(FL, file.path(od, "failures.csv"), count_cols = character())
say(sprintf("failures recorded: %d (failures.csv)", if (is.null(FL)) 0 else nrow(FL)))
say(sprintf("07_prediction_extras finished in %.1f s", as.numeric(difftime(Sys.time(), t_start, units = "secs"))))
write_log(file.path(od, "report.txt"))
