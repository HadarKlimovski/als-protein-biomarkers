# find this folder: Rscript (--file), RStudio "Source" (source() keeps the path), RStudio editor, else the working directory
source(file.path((function() { a <- commandArgs(FALSE); f <- sub("^--file=", "", a[grepl("^--file=", a)]); if (length(f)) return(dirname(normalizePath(f[1]))); for (i in rev(seq_len(sys.nframe()))) { o <- sys.frame(i)$ofile; if (!is.null(o)) return(dirname(normalizePath(o))) }; if (requireNamespace("rstudioapi", quietly = TRUE) && rstudioapi::isAvailable()) { p <- rstudioapi::getSourceEditorContext()$path; if (nzchar(p)) return(dirname(normalizePath(p))) }; getwd() })(), "..", "R_helpers", "R", "common.R"))
# 05_external_validation.R
# ========================
# What I do
#   I validate the LOCKED Tel Aviv models in this cohort (Oxford). Everything about Tel Aviv comes from
#   reference/tel_frozen_models.json, written once on the Tel Aviv side by make_frozen_model.R before any Oxford outcome
#   was looked at: coefficients, spline baseline, training means and SDs, tertile cutoffs, apparent performance and the
#   baseline summaries. Nothing is refitted except where I say "recalibration". Per model set (complete case; imputed
#   per 03_impute.R variant) 12 frozen models: anchors sampling / onset x clinical set with / without the ALSFRS-R slope x configurations clinical, clinical + GSN + IGFBP2,
#   clinical + GSN + IGFBP2 + MEGF10. Each model is evaluated on its own time scale (time_samp or time_onset).
#
#   Scaling of the covariates (lp = sum beta * (x - mean) / SD; higher = higher risk)
#     locked      clinical covariates with the Tel Aviv mean and SD (the model exactly as fitted); proteins z-scored
#                 within this cohort, because Tel Aviv DIA-MS log2 intensities and Olink NPX share no scale. This
#                 assumes that the protein distribution (mean and SD on the latent scale) is the same in both cohorts.
#                 Primary analysis.
#     target_own  every covariate z-scored within this cohort (secondary; removes case-mix differences in the
#                 clinical covariates as well).
#   Absolute risk: S(h) = exp(-exp(s(log h; gamma) + lp)) with the Tel Aviv spline baseline (hazard scale).
#
#   For every frozen model, scaling and data version:
#     discrimination   Harrell's C and Uno's cumulative/dynamic AUC at every horizon in HORIZONS (NA when the horizon
#                      is beyond the follow-up), with percentile bootstrap 95% CIs (--boot, participants resampled; the
#                      within-cohort protein z-scoring is redone in every resample, the coefficients stay fixed)
#     calibration      of the locked absolute risk at every horizon: observed risk (1 - KM), mean predicted risk,
#                      O/E, calibration-in-the-large log(O/E), IPCW Brier score, Brier of the KM-only null prediction and
#                      scaled Brier (1 - Brier / null), the integrated Brier score (6-36 months), and the calibration
#                      slope (spline refit with lp as the only covariate; the Cox slope as the Python pipeline had it);
#                      bootstrap CIs for CITL, Brier and the calibration slope
#     recalibration    out of fold (--repeats x --folds, default 3 x 10, as transfer_recalibration.py): in each training
#                      part I keep the locked lp and re-estimate the spline baseline plus one slope on it (fit_fixed_lp,
#                      "recal_slope"), and the baseline alone with the slope fixed at 1 ("recal_baseline"); the held-out
#                      predictions are pooled per repeat, scored with the same metrics and averaged over repeats (the
#                      locked model needs no folds: it is not fitted here)
#     risk groups      Tel Aviv tertile cutoffs of the lp applied unchanged ("fixed (TEL tertiles)") versus this cohort's
#                      own tertiles: per group n, share, deaths, KM survival at 12 / 24 months, KM median, log-rank p,
#                      HR high vs low (95% CI), trend HR per group step; Tel Aviv in-sample rows from the JSON
#     calibration bins quintiles of predicted risk at 12 and 24 months: mean predicted vs observed KM risk (95% CI)
#   Data versions (--versions, settings.R; run in that order and labelled with VARIANT_LABEL from R/common.R). Each
#   version is scored with the locked models of the matching set in the JSON; a version whose set is not in the JSON is
#   skipped with a message:
#     complete             -> set complete_case: participants with every covariate of the anchor x clinical set (the
#                             same frame for all three configurations); CLIN: age_samp, sex_female, bulbar, delay, slope
#     imp_fvc_no_outcome   -> set imputed_fvc_no_outcome: only the participants with an observed ALSFRS-R slope; FVC
#                             imputed, slope never imputed
#     imp_no_outcome       -> set imputed_no_outcome: all participants; FVC and slope imputed
#     imp_with_outcome     -> set imputed_with_outcome: as no_outcome with the outcome in the imputation model
#                             (sensitivity; labelled as such)
#   For an imputed version (CLIN + fvc + c9, pooled over the Tel Aviv imputations) I compute the locked lp in every
#   imputed dataset of this cohort (proteins z-scored within each) and AVERAGE it over the imputations; every metric is
#   then computed on the averaged lp. Bootstrap CIs on the averaged lp reflect the sampling of participants, not the
#   imputation uncertainty.
#   Each model is imputed only with what it uses (decision 2026-10-17), with the same routing as make_frozen_model.R:
#   imputed_variant_for(variant, has_proteins). For a variant without the outcome the locked models WITHOUT proteins are
#   scored on its protein-free twin clin_<variant> (same participants, same imputation index), the models with proteins
#   on the variant itself; with_outcome is used for all its models. When the twin is missing only the protein-free
#   models are skipped (with a message to re-run 03_impute.R). If the routing here differs from the variant a model was
#   fitted on in the source cohort (fitted_on_imputation_variant in the JSON) I say so. The variant used for each row is
#   in the column imputation_used of the tables.
#   Cohort comparison: this cohort vs Tel Aviv, standardized mean differences (target - Tel Aviv) / pooled SD for the
#   comparison variables of the JSON, on all ALS participants and on the main-model subset (complete case, sampling
#   anchor, with slope), plus KM medians from onset and sampling and reverse-KM follow-up side by side.
#
# Reviewer points
#   Reviewer 4 point 8 (locked model, untouched external cohort, fixed coefficients / transformations / cutoffs);
#   reviewer 2 (are the risk tertiles portable or cohort-specific; calibration and recalibration); reviewer 1 point 2
#   and reviewer 2 (formal cohort comparison with standardized mean differences).
#
# Usage
#   Rscript 05_external_validation.R --data <oxford file> [--cohort oxford] [--outdir results] [--private private]
#                                    [--reference reference/tel_frozen_models.json] [--boot 1000] [--repeats 3]
#                                    [--folds 10] [--jobs 4] [--seed 2026] [--skip-imputed] [--quick]
#   --quick       50 bootstrap resamples, 1 recalibration repeat (a plumbing test)
#   --cohort tel  skipped (the source cohort) unless --force-self: then the locked model is applied to Tel Aviv itself
#                 as a check (the C-index must reproduce the apparent C-index in the JSON).
#
# Outputs (results/<cohort>/05_external_validation/, aggregate only; counts 1-4 as "<5", groups with < 5 deaths "too few")
#   frozen_models_used.csv       every frozen model in the JSON (set, n imputations pooled, imputation variant fitted on), features, Tel Aviv n / deaths, cutoffs, apparent C, JSON md5
#   performance_long.csv         every metric: data version x model x scaling x method (locked / recal_baseline /
#                                recal_slope) x horizon; estimate, bootstrap CI (locked) or SD over repeats (recal)
#   performance_summary.csv      one row per data version x model x scaling x method at MAIN_HORIZON, with the Tel Aviv
#                                apparent values next to them
#   risk_groups.csv              portable risk groups (fixed Tel Aviv vs own tertiles), Tel Aviv in-sample rows
#   calibration_bins.csv         quintiles of predicted risk at 12 / 24 months (locked and recal_slope)
#   cohort_comparison_smd.csv    Tel Aviv vs this cohort, all ALS and main-model subset
#   discrimination.png/.pdf      C and AUC(24) with 95% CI (complete case, locked) against the Tel Aviv apparent values
#   calibration.png/.pdf         predicted vs observed risk at 12 and 24 months (complete case, with slope)
#   km_locked_groups.png/.pdf    KM by the fixed Tel Aviv tertile groups (locked, complete case, with slope), numbers at risk
#   smd.png/.pdf                 forest-style SMD plot
#   failures.csv                 any model / data version that could not be evaluated (empty when none)
#   report.txt                   the full log
# No participant IDs and no participant-level rows are written.

suppressPackageStartupMessages({
  library(ggplot2)
  library(patchwork)
  library(jsonlite)
})
source(file.path(ROOT, "R", "engine.R"))
args <- parse_args(c(STD_ARGS, list(reference = "", boot = 1000, repeats = 3, folds = 10, risk_cuts = "0.4,0.7", risk_h = 24)),
                   flags = c("quick", "force_self", "skip_imputed"))
if (isTRUE(args$quick)) { args$boot <- 50; args$repeats <- 1 }
ref_path <- if (nzchar(args$reference)) args$reference else file.path(ROOT, "reference", "tel_frozen_models.json")
if (!file.exists(ref_path)) stop("frozen-model file not found: ", ref_path, " (written by make_frozen_model.R on the Tel Aviv side)", call. = FALSE)
ref <- read_json(ref_path, simplifyVector = TRUE)
if (!identical(ref$format, "frozen_models v1")) stop("unexpected format in ", ref_path, ": ", ref$format, call. = FALSE)
SRC <- ref$source_cohort
SELF <- tolower(args$cohort) == SRC
if (SELF && !isTRUE(args$force_self)) {
  say("05_external_validation: cohort '", args$cohort, "' is the source cohort of the frozen models; skipped (use --force-self for the self-check)")
  end_script(0, "05_external_validation: nothing to do for this cohort (see the message above)")
}
t_start <- Sys.time()
res <- load_cohort(args)
od <- out_dir(args, "05_external_validation")
SRC_LAB <- if (SRC == "tel") "Tel Aviv" else if (SRC == "oxford") "Oxford" else SRC
TGT_LAB <- if (tolower(args$cohort) == "oxford") "Oxford" else if (tolower(args$cohort) == "tel") "Tel Aviv" else args$cohort

say("")
say("== 05_external_validation: locked ", SRC_LAB, " models in ", TGT_LAB, if (SELF) " (SELF-CHECK on the source cohort)" else "", " ==")
say(sprintf("frozen models: %s (md5 %s), written %s from %s (md5 %s), %d models, spec '%s' (scale %s, k = %s)",
            normalizePath(ref_path), unname(tools::md5sum(ref_path)), ref$created, ref$input$file_name, ref$input$md5,
            length(ref$models), ref$settings$model, ref$settings$spec$scale, ref$settings$spec$k))
if (!isTRUE(all.equal(as.numeric(ref$settings$horizons), HORIZONS)))
  say("NOTE: the JSON was written with horizons ", paste(ref$settings$horizons, collapse = ", "), "; I evaluate at ", paste(HORIZONS, collapse = ", "))
if (nzchar(args$clin)) say("NOTE: --clin is ignored here; the covariates are those stored in the frozen models")
if (nzchar(args$model) && args$model != ref$settings$model)
  say("NOTE: --model ", args$model, " is ignored here; the frozen models are '", ref$settings$model, "'")
say(sprintf("bootstrap %d resamples, recalibration %d x %d-fold, seed %d, jobs %d%s", args$boot, args$repeats, args$folds,
            args$seed, args$jobs, if (isTRUE(args$quick)) " (--quick)" else ""))
say("scaling 'locked': clinical covariates with the ", SRC_LAB, " mean/SD, proteins z-scored within ", TGT_LAB,
    " (the platforms share no scale; this assumes equal protein distributions in both cohorts); 'target_own': all within ", TGT_LAB)

MODELS <- ref$models
for (nm in names(MODELS)) if (is.null(MODELS[[nm]]$set)) stop("model ", nm, " has no 'set': the JSON is from an older make_frozen_model.R; regenerate it", call. = FALSE)
SETS_IN_JSON <- unique(vapply(MODELS, `[[`, "", "set"))
models_of <- function(set) MODELS[vapply(MODELS, function(m) m$set == set, logical(1))]
CONFIG_ORDER <- c("clinical", "clin_GSN", "clin_IGFBP2", "clin_MEGF10", "clin_GSN_IGFBP2", "clin_GSN_IGFBP2_MEGF10")
CONFIG_LABEL <- c(clinical = "Clinical", clin_GSN = "Clinical + GSN", clin_IGFBP2 = "Clinical + IGFBP2", clin_MEGF10 = "Clinical + MEGF10",
                  clin_GSN_IGFBP2 = "Clinical + GSN + IGFBP2", clin_GSN_IGFBP2_MEGF10 = "Clinical + GSN + IGFBP2 + MEGF10")
SET_LABEL <- c(with_slope = "with ALSFRS-R slope", no_slope = "without slope")
ANCHOR_LABEL <- c(sampling = "From sampling", onset = "From onset")
IBS_GRID <- seq(6, 36, by = 1)
RISK_CUTS <- as.numeric(split_arg(args$risk_cuts)); RISK_H <- as.numeric(args$risk_h)
if (!RISK_H %in% HORIZONS) stop("--risk-h must be one of ", paste(HORIZONS, collapse = ", "), call. = FALSE)
SPEC <- ref$settings$spec
MIN_EVENTS <- 5
TOO_FEW <- "too few"
failures <- list()
fail <- function(where, msg) {
  failures[[length(failures) + 1]] <<- data.frame(where = where, error = msg, stringsAsFactors = FALSE)
  say("FAILED ", where, ": ", msg)
}

# ── helpers ──────────────────────────────────────────────────────────────────────────────────────────────────────────
km_at <- function(t, e, h) { k <- .km_curve(t, e); .step_at(k$time, k$surv, h) }
surv_lp <- function(fit, lp, h) {
  sh <- drop(.rp_basis(log(h), fit$knots)$B %*% fit$gamma)
  eta <- outer(lp, sh, "+")
  S <- if (fit$scale == "odds") stats::plogis(-eta) else exp(-exp(eta))
  colnames(S) <- paste0("S_", h)
  S
}
r3 <- function(x, d = 3) ifelse(is.finite(x), round(x, d), NA)
fmt_p <- function(p) ifelse(is.na(p), NA_character_, formatC(p, digits = 3, format = "g"))

# scorer: a function of row indices (NULL = all) returning the lp averaged over the frames (one frame = complete case,
# several = imputations). Within-target z-scoring (proteins under 'locked', everything under 'target_own') uses the
# rows given, so a bootstrap resample is standardised on itself.
make_scorer <- function(m, Xs, scaling) {
  feats <- m$features
  beta <- as.numeric(m$fit$beta)
  mu0 <- as.numeric(m$fit$mu)
  sd0 <- as.numeric(m$fit$sd)
  own <- if (scaling == "target_own") rep(TRUE, length(feats)) else unlist(m$feature_type[feats]) == "protein"
  Xs <- lapply(Xs, function(X) X[, feats, drop = FALSE])
  force(own)
  function(ix = NULL) {
    lps <- vapply(Xs, function(X) {
      if (!is.null(ix)) X <- X[ix, , drop = FALSE]
      mu <- mu0
      sd <- sd0
      if (any(own)) {
        mu[own] <- colMeans(X[, own, drop = FALSE])
        sd[own] <- apply(X[, own, drop = FALSE], 2, stats::sd)
        if (any(!(sd[own] > 0))) stop("no variation in ", paste(feats[own][!(sd[own] > 0)], collapse = ", "), " within the target")
      }
      drop(sweep(sweep(X, 2, mu), 2, sd, "/") %*% beta)
    }, numeric(if (is.null(ix)) nrow(Xs[[1]]) else length(ix)))
    if (is.matrix(lps)) rowMeans(lps) else lps
  }
}

# every metric for one set of predictions (named numeric vector)
point_metrics <- function(t, e, lp, S, Sgrid = NULL, slopes = TRUE) {
  out <- c(C = c_harrell(t, e, lp))
  km <- .km_curve(t, e)
  for (j in seq_along(HORIZONS)) {
    h <- HORIZONS[j]
    out[paste0("AUC_", h)] <- auc_uno(t, e, t, e, lp, h, cap = FALSE)
    O <- if (h > max(t)) NA_real_ else 1 - .step_at(km$time, km$surv, h)
    E <- 1 - mean(S[, j])
    out[paste0("O_", h)] <- O
    out[paste0("E_", h)] <- E
    out[paste0("OE_", h)] <- if (is.na(O) || E <= 0) NA_real_ else O / E
    out[paste0("CITL_", h)] <- if (is.na(O) || O <= 0 || E <= 0) NA_real_ else log(O / E)
    b <- brier_ipcw(t, e, S[, j], h)
    b0 <- if (is.na(O)) NA_real_ else brier_ipcw(t, e, rep(1 - O, length(t)), h)
    out[paste0("Brier_", h)] <- b
    out[paste0("BrierNull_", h)] <- b0
    out[paste0("BrierScaled_", h)] <- if (is.na(b) || is.na(b0) || b0 <= 0) NA_real_ else 1 - b / b0
  }
  out["IBS"] <- if (is.null(Sgrid)) NA_real_ else integrated_brier(t, e, Sgrid, IBS_GRID)
  if (slopes) {
    out["CalSlope"] <- as.numeric(calib_slope_rp(t, e, lp, SPEC$scale, SPEC$k))
    out["CalSlope_cox"] <- calib_slope(t, e, lp)
  }
  out
}
BOOT_METRICS <- c("C", paste0("AUC_", HORIZONS), paste0("CITL_", HORIZONS), paste0("Brier_", HORIZONS), "IBS", "CalSlope")

# percentile bootstrap: the same resamples (seeded per frame) for every model and scaling of a frame
boot_ci <- function(sc, fit, t, e, IDX, jobs) {
  B <- nrow(IDX)
  chunks <- split(seq_len(B), rep_len(seq_len(max(1, jobs)), B))
  one_chunk <- function(bs) t(vapply(bs, function(b) {
    ix <- IDX[b, ]
    tb <- t[ix]; eb <- e[ix]
    if (sum(eb) < 2) return(setNames(rep(NA_real_, length(BOOT_METRICS)), BOOT_METRICS))
    lp <- tryCatch(sc(ix), error = function(err) NULL)
    if (is.null(lp)) return(setNames(rep(NA_real_, length(BOOT_METRICS)), BOOT_METRICS))
    pm <- point_metrics(tb, eb, lp, surv_lp(fit, lp, HORIZONS), surv_lp(fit, lp, IBS_GRID), slopes = FALSE)
    pm["CalSlope"] <- as.numeric(calib_slope_rp(tb, eb, lp, SPEC$scale, SPEC$k))
    pm[BOOT_METRICS]
  }, numeric(length(BOOT_METRICS))))
  M <- do.call(rbind, .run_tasks(chunks, one_chunk, jobs))
  out <- data.frame(metric = BOOT_METRICS,
             lo = apply(M, 2, function(x) if (sum(!is.na(x)) >= 20) stats::quantile(x, 0.025, na.rm = TRUE, names = FALSE) else NA_real_),
             hi = apply(M, 2, function(x) if (sum(!is.na(x)) >= 20) stats::quantile(x, 0.975, na.rm = TRUE, names = FALSE) else NA_real_),
             n_boot = colSums(!is.na(M)), row.names = NULL)
  attr(out, "M") <- M
  out
}

# out-of-fold recalibration of the locked lp: baseline + slope ("recal_slope") and baseline only ("recal_baseline")
recalibrate <- function(t, e, lp, folds) {
  allh <- c(HORIZONS, IBS_GRID)
  per_rep <- list(recal_slope = list(), recal_baseline = list())
  S_mean <- list(recal_slope = matrix(0, length(t), length(HORIZONS)), recal_baseline = matrix(0, length(t), length(HORIZONS)))
  n_ok <- c(recal_slope = 0, recal_baseline = 0)
  nfail <- c(recal_slope = 0, recal_baseline = 0)
  slopes <- numeric()
  for (r in seq_len(ncol(folds))) {
    for (meth in names(per_rep)) {
      lp_o <- rep(NA_real_, length(t))
      S_o <- matrix(NA_real_, length(t), length(allh))
      for (f in sort(unique(folds[, r]))) {
        te <- which(folds[, r] == f)
        tr <- which(folds[, r] != f)
        fit <- fit_fixed_lp(data.frame(t = t[tr], e = e[tr]), lp[tr], "t", event_col = "e",
                            slope = if (meth == "recal_slope") "estimate" else "fixed",
                            k = SPEC$k, scale = SPEC$scale, knot_rule = SPEC$knot_rule)
        if (!fit$ok) { nfail[meth] <- nfail[meth] + 1; next }
        if (meth == "recal_slope") slopes <- c(slopes, unname(fit$beta))
        p <- predict_spline(fit, lp[te], allh)
        lp_o[te] <- p$lp
        S_o[te, ] <- p$S
      }
      ok <- !is.na(lp_o)
      if (sum(ok) < 10) next
      S_mean[[meth]][ok, ] <- S_mean[[meth]][ok, ] + S_o[ok, seq_along(HORIZONS)]
      n_ok[meth] <- n_ok[meth] + 1
      per_rep[[meth]][[r]] <- point_metrics(t[ok], e[ok], lp_o[ok], S_o[ok, seq_along(HORIZONS), drop = FALSE],
                                            S_o[ok, length(HORIZONS) + seq_along(IBS_GRID), drop = FALSE])
    }
  }
  out <- lapply(names(per_rep), function(meth) {
    M <- do.call(rbind, per_rep[[meth]])
    if (is.null(M)) return(NULL)
    data.frame(method = meth, metric = colnames(M), estimate = colMeans(M, na.rm = TRUE),
               sd_repeats = if (nrow(M) > 1) apply(M, 2, stats::sd, na.rm = TRUE) else NA_real_,
               n_repeats = colSums(!is.na(M)), failed_fold_fits = nfail[[meth]], row.names = NULL)
  })
  S_avg <- lapply(names(S_mean), function(mm) S_mean[[mm]] / max(1, n_ok[[mm]]))
  names(S_avg) <- names(S_mean)
  list(table = do.call(rbind, out), S = S_avg, fold_slopes = slopes)
}

# risk-group summaries (grp 0 = low, 1 = mid, 2 = high); identical to make_frozen_model.R
group_stats <- function(t, e, grp) {
  ov <- list(logrank_p = NA_real_, trend_hr = NA_real_, trend_p = NA_real_, hr_hl = NA_real_, hr_lo = NA_real_, hr_hi = NA_real_)
  notes <- character()
  if (length(unique(grp)) > 1 && sum(e) > 0) {
    sd_ <- survival::survdiff(survival::Surv(t, e) ~ factor(grp))
    ov$logrank_p <- stats::pchisq(sd_$chisq, length(sd_$n) - 1, lower.tail = FALSE)
    ct <- tryCatch(survival::coxph(survival::Surv(t, e) ~ grp), error = function(err) err)
    if (inherits(ct, "error")) notes <- c(notes, paste("trend Cox failed:", conditionMessage(ct))) else {
      ov$trend_hr <- exp(unname(stats::coef(ct)))
      ov$trend_p <- unname(summary(ct)$coefficients[1, "Pr(>|z|)"])
    }
  } else notes <- c(notes, "log-rank and trend not estimable (one group only or no deaths)")
  m <- grp %in% c(0, 2)
  if (length(unique(grp[m])) == 2 && sum(e[m]) > 0) {
    hi <- as.numeric(grp[m] == 2)
    ch <- tryCatch(survival::coxph(survival::Surv(t[m], e[m]) ~ hi), error = function(err) err)
    if (inherits(ch, "error")) notes <- c(notes, paste("high-vs-low Cox failed:", conditionMessage(ch))) else {
      ov$hr_hl <- exp(unname(stats::coef(ch)))
      ci <- exp(suppressMessages(stats::confint(ch)))
      ov$hr_lo <- ci[1, 1]; ov$hr_hi <- ci[1, 2]
    }
  } else notes <- c(notes, "high-vs-low HR not estimable (an extreme group is empty or has no deaths)")
  groups <- lapply(0:2, function(g) {
    w <- grp == g
    if (!any(w)) return(list(group = c("Low", "Mid", "High")[g + 1], n = 0L, events = 0L, surv12 = NA_real_,
                             surv24 = NA_real_, km_median = NA_real_, km_median_reached = FALSE))
    med <- .km_median(t[w], e[w])
    list(group = c("Low", "Mid", "High")[g + 1], n = sum(w), events = as.integer(sum(e[w])),
         surv12 = km_at(t[w], e[w], 12), surv24 = km_at(t[w], e[w], 24), km_median = if (is.finite(med)) med else NA_real_,
         km_median_reached = is.finite(med))
  })
  list(groups = groups, overall = ov, notes = notes)
}

# output rows with the suppression rules (n / events 1-4 -> "<5" by write_agg; any group with < 5 deaths -> its
# survival and the comparison statistics are withheld as "too few")
release_groups <- function(st, cuts, info, n_total) {
  gs <- st$groups
  if (is.data.frame(gs)) gs <- lapply(seq_len(nrow(gs)), function(i) as.list(gs[i, ]))
  few_any <- any(vapply(gs, function(g) g$events < MIN_EVENTS, logical(1)))
  ov <- st$overall
  notes <- c(st$notes, if (few_any) "a group has < 5 deaths: group and comparison statistics withheld")
  do.call(rbind, lapply(gs, function(g) {
    few <- g$events < MIN_EVENTS
    med <- if (isTRUE(g$km_median_reached)) sprintf("%.1f", g$km_median) else if (g$n > 0) "not reached" else NA
    cbind(info, data.frame(
      group = g$group, n = g$n, share = if (g$n > 0 && g$n < 5) "<5" else sprintf("%.3f", g$n / n_total), events = g$events,
      surv12 = if (few) TOO_FEW else sprintf("%.3f", g$surv12), surv24 = if (few) TOO_FEW else sprintf("%.3f", g$surv24),
      km_median_months = if (few) TOO_FEW else med,
      cut_lo = round(cuts[1], 4), cut_hi = round(cuts[2], 4),
      logrank_p = if (few_any) TOO_FEW else fmt_p(ov$logrank_p),
      trend_hr_per_step = if (few_any) TOO_FEW else sprintf("%.2f", ov$trend_hr),
      trend_p = if (few_any) TOO_FEW else fmt_p(ov$trend_p),
      hr_high_vs_low = if (few_any) TOO_FEW else sprintf("%.2f", ov$hr_hl),
      hr_high_vs_low_lo = if (few_any) TOO_FEW else sprintf("%.2f", ov$hr_lo),
      hr_high_vs_low_hi = if (few_any) TOO_FEW else sprintf("%.2f", ov$hr_hi),
      note = paste(notes, collapse = "; "), stringsAsFactors = FALSE))
  }))
}

# calibration bins: quintiles of predicted risk at h
cal_bins <- function(t, e, S, h, info, nbin = 5) {
  risk <- 1 - S[, paste0("S_", h)]
  br <- unique(stats::quantile(risk, seq(0, 1, length.out = nbin + 1), type = 7, names = FALSE))
  if (length(br) < 3) return(NULL)
  b <- cut(risk, br, include.lowest = TRUE, labels = FALSE)
  do.call(rbind, lapply(sort(unique(b)), function(k) {
    w <- b == k
    d_h <- sum(e[w] == 1 & t[w] <= h)
    obs <- lo <- hi <- NA_real_
    if (max(t[w]) >= h) {
      f <- survival::survfit(survival::Surv(t[w], e[w]) ~ 1, conf.type = "log-log")
      s <- summary(f, times = h, extend = TRUE)
      obs <- 1 - s$surv; lo <- 1 - s$upper; hi <- 1 - s$lower
    }
    few <- d_h > 0 && d_h < MIN_EVENTS
    cbind(info, data.frame(horizon = h, bin = k, n = sum(w), deaths_by_h = d_h, mean_predicted_risk = mean(risk[w]),
                           observed_risk = if (few) NA else obs, observed_lo = if (few) NA else lo,
                           observed_hi = if (few) NA else hi,
                           note = if (few) "1-4 deaths by the horizon: observed risk withheld" else if (is.na(obs)) "no follow-up to the horizon" else "",
                           stringsAsFactors = FALSE))
  }))
}

# ── frozen models used ───────────────────────────────────────────────────────────────────────────────────────────────
fm <- do.call(rbind, lapply(MODELS, function(m) data.frame(
  model_id = m$id, set = m$set, n_imputations = m$n_imputations,
  fitted_on_imputation_variant = if (is.null(m$fitted_on_imputation_variant)) NA_character_ else m$fitted_on_imputation_variant,
  anchor = m$anchor, time_col = m$time_col, clinical_set = m$clinical_set, config = m$config,
  features = paste(m$features, collapse = " + "),
  proteins_scaled_in_target = paste(m$features[unlist(m$feature_type[m$features]) == "protein"], collapse = " + "),
  source_n = m$n, source_events = m$events, source_cut_lo = m$tertile_cutoffs[1], source_cut_hi = m$tertile_cutoffs[2],
  source_apparent_C = m$apparent$C, source_apparent_AUC_24 = m$apparent$AUC[m$apparent$horizons == MAIN_HORIZON],
  beta_per_sd = paste(sprintf("%s %.4f", m$features, as.numeric(m$fit$beta)), collapse = "; "),
  json_md5 = unname(tools::md5sum(ref_path)), stringsAsFactors = FALSE)))
write_agg(fm, file.path(od, "frozen_models_used.csv"), count_cols = character())
say("\nfrozen models (features as stored; ", SRC_LAB, " apparent C):")
for (i in seq_len(nrow(fm))) say(sprintf("  %-66s %-70s C %.4f", fm$model_id[i], fm$features[i], fm$source_apparent_C[i]))
VERSIONS <- versions_sel(args)                                       # run order (settings / --versions)
SET_OF <- function(ver) if (ver == "complete") "complete_case" else paste0("imputed_", sub("^imp_", "", ver))
VERSION_LAB <- function(ver) if (ver == "complete") "complete case" else VARIANT_LABEL[[sub("^imp_", "", ver)]]
say("data versions (in this order): ", paste(sprintf("%s (%s)", VERSIONS, vapply(VERSIONS, VERSION_LAB, "")), collapse = "; "))
for (ver in VERSIONS) if (!SET_OF(ver) %in% SETS_IN_JSON)
  say("NOTE: the JSON has no locked models of set '", SET_OF(ver), "' (", SRC_LAB, " data of that version were not available ",
      "when it was written); version '", ver, "' is skipped")
for (a in setdiff(anchors_sel(args), unique(vapply(MODELS, `[[`, "", "anchor"))))
  say("NOTE: the JSON has no locked models for the anchor '", a, "'; it is skipped")

# ── data versions ────────────────────────────────────────────────────────────────────────────────────────────────────
base <- res$base
feat_all <- unique(unlist(lapply(MODELS, `[[`, "features")))   # every set; the imputed sets add fvc
miss <- setdiff(feat_all, names(base))
if (length(miss)) stop("covariates of the frozen models missing from the ", TGT_LAB, " frame: ", paste(miss, collapse = ", "), call. = FALSE)
versions <- list()
if ("complete" %in% VERSIONS && "complete_case" %in% SETS_IN_JSON)
  versions$complete_case <- list(label = "complete case", frames = list(base), set = "complete_case", variant = NULL)
if (!isTRUE(args$skip_imputed)) {
  for (v in IMPUTED_VARIANTS) {     # the imputed versions of --versions, in that order (parse_args sets IMPUTED_VARIANTS)
    d <- imputed_dir(args, v)
    if (!paste0("imputed_", v) %in% SETS_IN_JSON) next      # noted above
    if (imputed_variant_for(v, has_proteins = TRUE) != v) {
      fail(paste0("imputed_", v), "imputed_variant_for() routes the protein models elsewhere; not handled here")
      next
    }
    if (!length(list.files(d, pattern = "^imp_[0-9]+\\.rds$"))) {
      say("imputed data '", v, "': not found in ", d, " (run 03_impute.R first); skipped")
      next
    }
    imp <- load_imputed(args, v)
    ids <- imp[[1]]$id
    if (v == "fvc_no_outcome" && anyNA(imp[[1]]$slope)) {
      fail(paste0("imputed_", v), "the imputed data include participants without an observed ALSFRS-R slope (an older 03_impute.R); re-run 03_impute.R; skipped")
      next
    }
    if (!all(ids %in% base$id) || any(vapply(imp, function(x) !identical(x$id, ids), logical(1)))) {
      fail(paste0("imputed_", v), "imputed datasets do not match this data file (participant IDs differ); skipped")
      next
    }
    fv <- unique(unlist(lapply(models_of(paste0("imputed_", v)), `[[`, "features")))
    if (length(setdiff(fv, names(imp[[1]])))) {
      fail(paste0("imputed_", v), paste("covariates not in the imputed data:", paste(setdiff(fv, names(imp[[1]])), collapse = ", ")))
      next
    }
    left <- vapply(imp, function(x) sum(is.na(as.matrix(x[, fv, drop = FALSE]))), numeric(1))
    if (any(left > 0)) {
      fail(paste0("imputed_", v), paste("covariates still missing after imputation:",
                                        paste(fv[colSums(is.na(imp[[1]][, fv, drop = FALSE])) > 0], collapse = ", ")))
      next
    }
    # decision 2026-10-17: each model is imputed only with what it uses. For a variant without the outcome, the locked
    # models WITHOUT proteins are scored on its protein-free twin (imputed_variant_for(v, FALSE) = clin_<v>, same
    # imputation index); models with proteins on v itself.
    frames_clin <- NULL
    cv <- imputed_variant_for(v, has_proteins = FALSE)
    if (cv != v) {
      dc <- imputed_dir(args, cv)
      if (!length(list.files(dc, pattern = "^imp_[0-9]+\\.rds$"))) {
        say("imputed data '", cv, "': not found in ", dc, "; the clinical (protein-free) locked models of '", v,
            "' are skipped: re-run 03_impute.R (it writes '", cv, "' together with '", v, "')")
      } else {
        impc <- load_imputed(args, cv)
        fc <- unique(unlist(lapply(models_of(paste0("imputed_", v)), function(m)
          if (!any(unlist(m$feature_type[m$features]) == "protein")) m$features)))
        if (length(impc) != length(imp) || any(vapply(impc, function(x) !identical(x$id, ids), logical(1)))) {
          fail(paste0("imputed_", cv), paste0("'", cv, "' does not match '", v, "' (number of imputations or participants differ); ",
                                              "its clinical models are skipped: re-run 03_impute.R"))
        } else if (length(setdiff(fc, names(impc[[1]]))) || any(vapply(impc, function(x) anyNA(x[, fc, drop = FALSE]), logical(1)))) {
          fail(paste0("imputed_", cv), "clinical covariates missing or still missing in the clinical-only imputations; its clinical models are skipped")
        } else frames_clin <- impc
      }
    }
    lab <- sprintf("%s [%s%s; lp averaged over %d imputations]", VARIANT_LABEL[[v]], v,
                   if (cv != v && !is.null(frames_clin)) paste0(", protein-free models on '", cv, "'") else
                     if (cv != v) paste0(", protein-free models skipped: no '", cv, "'") else "", length(imp))
    versions[[paste0("imputed_", v)]] <- list(label = lab, frames = imp, frames_clin = frames_clin, variant = v, clin_variant = cv,
                                              set = paste0("imputed_", v))
    say(sprintf("imputed data '%s' (%s): %d imputations, %d participants each; the locked lp is averaged over the imputations%s",
                v, VARIANT_LABEL[[v]], length(imp), nrow(imp[[1]]),
                if (!is.null(frames_clin)) sprintf("; models without proteins use '%s' (same imputation index)", cv) else
                  if (cv == v) "; all models on this variant" else ""))
  }
} else say("--skip-imputed: complete case only")
if (!length(versions)) stop("no data version can be evaluated (see the NOTE / FAILED lines above)", call. = FALSE)

engine_plan(args$jobs)

versions <- versions[intersect(vapply(VERSIONS, SET_OF, ""), names(versions))]   # run order from settings / --versions

# ── evaluate ─────────────────────────────────────────────────────────────────────────────────────────────────────────
perf_rows <- list(); gain_rows <- list(); km_rows <- list(); risk_rows <- list(); group_rows <- list(); bin_rows <- list(); km_panels <- list(); self_check <- list()
for (vk in names(versions)) {
  V <- versions[[vk]]
  MS <- models_of(V$set)       # complete case -> complete-case locked models; imputed -> the matching imputed-set models
  MS <- MS[vapply(MS, function(m) m$anchor %in% anchors_sel(args), logical(1))]   # anchors from settings
  if (!length(MS)) next
  say(sprintf("\n== %s: locked models of set '%s' (%s) ==", V$label, V$set,
              paste(unique(unlist(lapply(MS, function(m) setdiff(m$features, KEY_PROTEINS)))), collapse = ", ")))
  frame_keys <- unique(vapply(MS, function(m) paste(m$anchor, m$clinical_set, sep = "__"), ""))
  for (fk in frame_keys) {
    ms <- MS[vapply(MS, function(m) paste(m$anchor, m$clinical_set, sep = "__") == fk, logical(1))]
    ms <- ms[order(match(vapply(ms, `[[`, "", "config"), CONFIG_ORDER))]
    anchor <- ms[[1]]$anchor; cset <- ms[[1]]$clinical_set; tc <- ms[[1]]$time_col
    feats <- unique(unlist(lapply(ms, `[[`, "features")))
    # rows: outcome usable (and, complete case, every covariate of the frame observed)
    f1 <- V$frames[[1]]
    keep <- !is.na(f1[[tc]]) & !is.na(f1$event) & f1[[tc]] > 0
    if (vk == "complete_case") keep <- keep & stats::complete.cases(f1[, feats, drop = FALSE])
    frames <- lapply(V$frames, function(d) d[keep, , drop = FALSE])
    t <- frames[[1]][[tc]]; e <- frames[[1]]$event
    n_drop <- nrow(f1) - sum(keep)
    say(sprintf("\n[%s | %s | %s] time %s: %d participants, %s deaths (left out: %s of %d%s)", V$label, anchor, cset, tc,
                length(t), sup(sum(e)), sup(n_drop), nrow(f1),
                if (vk == "complete_case") ", missing outcome or covariates" else ", missing or non-positive time"))
    if (length(t) < 20 || sum(e) < 5) { fail(paste(vk, fk), "fewer than 20 participants or 5 deaths"); next }
    Xs <- lapply(frames, function(d) { X <- as.matrix(d[, feats, drop = FALSE]); storage.mode(X) <- "double"; X })
    feats_c <- setdiff(feats, KEY_PROTEINS)
    Xs_clin <- if (!is.null(V$frames_clin)) lapply(V$frames_clin, function(d) {
      X <- as.matrix(d[keep, feats_c, drop = FALSE]); storage.mode(X) <- "double"; X }) else NULL
    IDX <- .with_seed(args$seed, matrix(sample.int(length(t), length(t) * args$boot, replace = TRUE), args$boot, length(t)))
    folds <- make_folds(length(t), args$folds, args$repeats, args$seed)
    BM <- list()
    for (m in ms) {
      has_prot <- any(unlist(m$feature_type[m$features]) == "protein")
      used <- if (is.null(V$variant)) "observed data (complete case)" else imputed_variant_for(V$variant, has_prot)
      use_clin <- !is.null(V$variant) && used != V$variant
      if (use_clin && is.null(Xs_clin)) {
        say(sprintf("  %-24s skipped: no '%s' imputations for the protein-free model (re-run 03_impute.R)", m$config, used))
        next
      }
      if (!is.null(m$fitted_on_imputation_variant) && !identical(m$fitted_on_imputation_variant, used))
        say(sprintf("  %-24s NOTE: scored on '%s' here, but fitted on '%s' in %s (JSON from an older routing?)",
                    m$config, used, m$fitted_on_imputation_variant, SRC_LAB))
      Xm <- if (use_clin) Xs_clin else Xs
      if (use_clin) say(sprintf("  %-24s scored on the '%s' imputations", m$config, used))
      for (scaling in c("locked", "target_own")) {
        info <- data.frame(version = vk, model_id = m$id, anchor = anchor, clinical_set = cset, config = m$config, scaling = scaling,
                           imputation_used = used, stringsAsFactors = FALSE)
        where <- paste(vk, m$id, scaling)
        ok <- tryCatch({
          sc <- make_scorer(m, Xm, scaling)
          lp <- sc()
          S <- surv_lp(m$fit, lp, HORIZONS)
          Sg <- surv_lp(m$fit, lp, IBS_GRID)
          pm <- point_metrics(t, e, lp, S, Sg)
          bt <- boot_ci(sc, m$fit, t, e, IDX, args$jobs)
          BM[[paste(scaling, m$config, sep = "|")]] <- list(M = attr(bt, "M"), pm = pm, used = used)
          locked_tab <- data.frame(method = "locked", metric = names(pm), estimate = unname(pm), stringsAsFactors = FALSE)
          j <- match(locked_tab$metric, bt$metric)
          locked_tab$lo <- bt$lo[j]; locked_tab$hi <- bt$hi[j]; locked_tab$n_boot <- bt$n_boot[j]
          rc <- recalibrate(t, e, lp, folds)
          perf_rows[[length(perf_rows) + 1]] <- cbind(info, n = length(t), events = sum(e),
                                                      rbind(cbind(locked_tab, sd_repeats = NA_real_, n_repeats = NA_integer_, failed_fold_fits = NA_integer_),
                                                            cbind(rc$table[, c("method", "metric", "estimate")], lo = NA_real_, hi = NA_real_,
                                                                  n_boot = NA_integer_, rc$table[, c("sd_repeats", "n_repeats", "failed_fold_fits")])))
          if (scaling == "locked") {
            say(sprintf("  %-24s C %.3f [%.3f, %.3f] (%s apparent %.3f); AUC(24) %.3f; CITL(24) %.3f; CalSlope %.2f; recal slope (folds) median %.2f",
                        m$config, pm[["C"]], bt$lo[bt$metric == "C"], bt$hi[bt$metric == "C"], SRC_LAB, m$apparent$C,
                        pm[["AUC_24"]], pm[["CITL_24"]], pm[["CalSlope"]], stats::median(rc$fold_slopes)))
            say(sprintf("  %-24s lp in %s: mean %.3f, SD %.3f (%s: mean %.3f, SD %.3f)", "", TGT_LAB, mean(lp), stats::sd(lp),
                        SRC_LAB, m$lp_summary$mean, m$lp_summary$sd))
            if (SELF) self_check[[paste(vk, m$id)]] <- c(C_here = pm[["C"]], C_json = m$apparent$C)
          }
          # risk groups
          own_cuts <- stats::quantile(lp, c(1 / 3, 2 / 3), type = 7, names = FALSE)
          # risk groups: source tertile cutoffs of the lp (fixed), this cohort's own tertiles (own), and fixed thresholds of
          # the predicted risk of death by RISK_H months (risk; added 2026-11-12, --risk-cuts, default 40% and 70% at 24 months)
          for (ct in c("fixed", "own", "risk")) {
            if (ct == "risk") {
              cuts <- RISK_CUTS
              pr <- 1 - S[, paste0("S_", RISK_H)]
              grp <- as.integer(pr >= cuts[1]) + as.integer(pr >= cuts[2])
            } else {
              cuts <- if (ct == "fixed") as.numeric(m$tertile_cutoffs) else own_cuts
              grp <- as.integer(lp > cuts[1]) + as.integer(lp > cuts[2])
            }
            if (length(unique(grp)) < 2) next
            st <- group_stats(t, e, grp)
            gi <- cbind(data.frame(cohort = TGT_LAB), info,
                        data.frame(cutoffs = if (ct == "fixed") paste0("fixed (", SRC_LAB, " tertiles)") else if (ct == "own")
                          paste0("own (", TGT_LAB, " tertiles)") else sprintf("fixed predicted %d-month risk %s", RISK_H,
                          paste0(100 * cuts, "%", collapse = " / "))))
            group_rows[[length(group_rows) + 1]] <- release_groups(st, cuts, gi, length(t))
            # KM curves per risk group for the figure (added 2026-11-12): aggregate step coordinates and numbers at risk
            if (scaling == "locked" && cset == "with_slope" && m$config %in% c("clinical", "clin_GSN_IGFBP2_MEGF10")) {
              for (g in sort(unique(grp))) {
                kf <- survival::survfit(survival::Surv(t[grp == g], e[grp == g]) ~ 1, conf.type = "log-log")
                ks <- summary(kf, censored = TRUE)
                km_rows[[length(km_rows) + 1]] <- data.frame(version = vk, config = m$config, cutoffs = ct, group = g,
                  time = c(0, ks$time), surv = c(1, ks$surv), lower = c(1, ks$lower), upper = c(1, ks$upper), stringsAsFactors = FALSE)
                ar <- summary(kf, times = seq(0, 60, 12), extend = TRUE)
                risk_rows[[length(risk_rows) + 1]] <- data.frame(version = vk, config = m$config, cutoffs = ct, group = g,
                  time = seq(0, 60, 12), n_risk = ar$n.risk, stringsAsFactors = FALSE)
              }
            }
            if (ct == "fixed" && scaling == "locked") {
              ns <- vapply(st$groups, function(g) g$n, numeric(1)); ds <- vapply(st$groups, function(g) g$events, numeric(1))
              say(sprintf("  %-24s fixed %s tertiles: n %s, deaths %s; HR high vs low %s", "", SRC_LAB,
                          paste(sup(ns), collapse = "/"), paste(sup(ds), collapse = "/"),
                          if (any(ds < MIN_EVENTS)) TOO_FEW else sprintf("%.2f (%.2f-%.2f)", st$overall$hr_hl, st$overall$hr_lo, st$overall$hr_hi)))
              if (vk == "complete_case" && cset == "with_slope")
                km_panels[[length(km_panels) + 1]] <- list(anchor = anchor, config = m$config, t = t, e = e, grp = grp, st = st)
            }
          }
          if (scaling == "locked") for (h in c(12, 24)) {
            bin_rows[[length(bin_rows) + 1]] <- cal_bins(t, e, S, h, cbind(info, method = "locked"))
            Sr <- rc$S$recal_slope
            colnames(Sr) <- paste0("S_", HORIZONS)
            bin_rows[[length(bin_rows) + 1]] <- cal_bins(t, e, Sr, h, cbind(info, method = "recal_slope"))
          }
          TRUE
        }, error = function(err) { fail(where, conditionMessage(err)); FALSE })
      }
    }
    # paired gain over the locked clinical model: the same bootstrap resamples for every model of this frame (added 2026-11-12)
    for (scaling in c("locked", "target_own")) {
      b0 <- BM[[paste(scaling, "clinical", sep = "|")]]
      if (is.null(b0)) next
      for (cn in setdiff(CONFIG_ORDER, "clinical")) {
        b1 <- BM[[paste(scaling, cn, sep = "|")]]
        if (is.null(b1)) next
        for (mt in intersect(c("C", paste0("AUC_", HORIZONS), "IBS"), BOOT_METRICS)) {
          g <- b1$M[, mt] - b0$M[, mt]; g <- g[is.finite(g)]
          gain_rows[[length(gain_rows) + 1]] <- data.frame(version = vk, anchor = anchor, clinical_set = cset, scaling = scaling,
            config = cn, metric = mt, clinical = b0$pm[[mt]], with_proteins = b1$pm[[mt]], gain = b1$pm[[mt]] - b0$pm[[mt]],
            lo = if (length(g) >= 20) stats::quantile(g, 0.025, names = FALSE) else NA_real_,
            hi = if (length(g) >= 20) stats::quantile(g, 0.975, names = FALSE) else NA_real_,
            p_boot = if (length(g) >= 20) min(1, 2 * min(mean(g <= 0), mean(g >= 0))) else NA_real_, n_boot = length(g),
            n = length(t), events = sum(e), stringsAsFactors = FALSE)
        }
      }
    }
  }
}
if (length(km_rows)) {
  utils::write.csv(do.call(rbind, km_rows), file.path(od, "km_curves.csv"), row.names = FALSE)
  write_agg(do.call(rbind, risk_rows), file.path(od, "km_at_risk.csv"), count_cols = "n_risk")
}
if (length(gain_rows)) write_agg(do.call(rbind, gain_rows), file.path(od, "gain_paired_bootstrap.csv"), count_cols = c("n", "events"))

# ── tables ───────────────────────────────────────────────────────────────────────────────────────────────────────────
if (!length(perf_rows)) stop("nothing could be evaluated (see the FAILED lines above)", call. = FALSE)
P <- do.call(rbind, perf_rows)
P$horizon <- suppressWarnings(as.numeric(sub("^.*_", "", P$metric)))
P$horizon[!grepl("_[0-9]+$", P$metric)] <- NA
P$metric_base <- sub("_[0-9]+$", "", P$metric)
P <- P[, c("version", "imputation_used", "model_id", "anchor", "clinical_set", "config", "scaling", "method", "metric_base", "horizon", "metric", "estimate",
           "lo", "hi", "n_boot", "sd_repeats", "n_repeats", "failed_fold_fits", "n", "events")]
names(P)[names(P) == "metric_base"] <- "measure"
P <- P[order(match(P$version, names(versions)), P$anchor != "sampling", P$clinical_set != "with_slope",
             match(P$config, CONFIG_ORDER), P$scaling != "locked", match(P$method, c("locked", "recal_baseline", "recal_slope"))), ]
for (cc in c("estimate", "lo", "hi", "sd_repeats")) P[[cc]] <- signif(P[[cc]], 5)
write_agg(P, file.path(od, "performance_long.csv"), count_cols = c("n", "events"))

# summary at the main horizon
key <- c("C", paste0(c("AUC_", "O_", "E_", "CITL_", "Brier_", "BrierScaled_"), MAIN_HORIZON), "IBS", "CalSlope", "CalSlope_cox")
fmt_ci <- function(est, lo, hi) ifelse(is.na(est), NA, ifelse(is.na(lo), sprintf("%.3f", est), sprintf("%.3f [%.3f, %.3f]", est, lo, hi)))
KEYC <- c("version", "model_id", "scaling", "method")
S1 <- unique(P[, c("version", "imputation_used", "model_id", "anchor", "clinical_set", "config", "scaling", "method", "n", "events")])
for (k in key) {
  sub_ <- P[P$metric == k, ]
  idx <- match(do.call(paste, S1[, KEYC]), do.call(paste, sub_[, KEYC]))
  S1[[k]] <- fmt_ci(sub_$estimate[idx], sub_$lo[idx], sub_$hi[idx])
}
mid <- S1$model_id
S1$source_apparent_C <- round(vapply(mid, function(id) MODELS[[id]]$apparent$C, numeric(1)), 4)
S1$source_apparent_AUC <- round(vapply(mid, function(id) MODELS[[id]]$apparent$AUC[MODELS[[id]]$apparent$horizons == MAIN_HORIZON], numeric(1)), 4)
names(S1)[names(S1) == "source_apparent_AUC"] <- paste0("source_apparent_AUC_", MAIN_HORIZON)
rownames(S1) <- NULL
write_agg(S1, file.path(od, "performance_summary.csv"), count_cols = c("n", "events"))

# risk groups, with the source in-sample rows from the JSON
G <- do.call(rbind, group_rows)
src_rows <- do.call(rbind, lapply(MODELS, function(m) {
  gi <- data.frame(cohort = paste0(SRC_LAB, " (in-sample, from the JSON)"), version = paste0("source: ", m$set), model_id = m$id, anchor = m$anchor,
                   clinical_set = m$clinical_set, config = m$config, scaling = "as fitted",
                   imputation_used = if (is.null(m$fitted_on_imputation_variant)) NA_character_ else m$fitted_on_imputation_variant,
                   cutoffs = paste0(SRC_LAB, " tertiles"))
  release_groups(m$groups, as.numeric(m$tertile_cutoffs), gi, m$n)
}))
G <- rbind(src_rows, G)
rownames(G) <- NULL
write_agg(G, file.path(od, "risk_groups.csv"), count_cols = c("n", "events"))
CB <- do.call(rbind, bin_rows)
if (!is.null(CB)) {
  for (cc in c("mean_predicted_risk", "observed_risk", "observed_lo", "observed_hi")) CB[[cc]] <- round(CB[[cc]], 4)
  write_agg(CB, file.path(od, "calibration_bins.csv"), count_cols = c("n", "deaths_by_h"))
}
FL <- if (length(failures)) do.call(rbind, failures) else data.frame(where = character(), error = character())
write_agg(FL, file.path(od, "failures.csv"), count_cols = character())

# ── cohort comparison ────────────────────────────────────────────────────────────────────────────────────────────────
km_med_ci <- function(t, e) {
  f <- survival::survfit(survival::Surv(t, e) ~ 1, conf.type = "log-log")
  q <- summary(f)$table
  c(median = unname(q["median"]), lo = unname(q["0.95LCL"]), hi = unname(q["0.95UCL"]))
}
describe_var <- function(d, v) {
  if (v$kind %in% c("km", "followup")) {
    ok <- !is.na(d[[v$time]]) & !is.na(d$event) & d[[v$time]] > 0
    tt <- d[[v$time]][ok]; ee <- d$event[ok]
    if (v$kind == "followup") ee <- 1 - ee
    if (sum(ok) < 5) return(list(kind = v$kind, n = sum(ok), median = NA, lo = NA, hi = NA))
    m <- km_med_ci(tt, ee)
    return(list(kind = v$kind, n = sum(ok), median = m[["median"]], lo = m[["lo"]], hi = m[["hi"]]))
  }
  x <- d[[v$var]]
  x <- x[!is.na(x)]
  if (v$kind == "bin") return(list(kind = "bin", n = length(x), n_pos = sum(x == 1), mean = if (length(x)) mean(x == 1) else NA,
                                   sd = if (length(x) > 1) stats::sd(as.numeric(x == 1)) else NA))
  if (length(x) < 5) return(list(kind = "cont", n = length(x), mean = NA, sd = NA, median = NA, q25 = NA, q75 = NA))
  q <- stats::quantile(x, c(0.25, 0.5, 0.75), type = 7, names = FALSE)
  list(kind = "cont", n = length(x), mean = mean(x), sd = stats::sd(x), median = q[2], q25 = q[1], q75 = q[3])
}
smd <- function(s, g, kind) {
  if (is.null(s$mean) || is.null(g$mean) || is.na(s$mean) || is.na(g$mean)) return(NA_real_)
  sp <- if (kind == "bin") sqrt((s$mean * (1 - s$mean) + g$mean * (1 - g$mean)) / 2) else sqrt((s$sd^2 + g$sd^2) / 2)
  if (!is.finite(sp) || sp <= 0) NA_real_ else (g$mean - s$mean) / sp
}
show_val <- function(z) {
  if (is.null(z$n) || z$n == 0) return("no values")
  switch(z$kind,
         cont = if (is.na(z$median)) "n<5" else sprintf("%.2f (SD %.2f); median %.2f [%.2f, %.2f]", z$mean, z$sd, z$median, z$q25, z$q75),
         bin = if (z$n_pos > 0 && z$n_pos < 5) sprintf("<5 of %d", z$n) else sprintf("%d of %d (%.1f%%)", z$n_pos, z$n, 100 * z$mean),
         if (is.na(z$median)) "median not reached" else sprintf("%.1f (95%% CI %s-%s)", z$median, sprintf("%.1f", z$lo),
                                                               ifelse(is.na(z$hi), "NR", sprintf("%.1f", z$hi))))
}
cc_ids <- {
  ms <- MODELS[[paste("complete_case", "sampling", "with_slope", "clinical", sep = "__")]]
  if (is.null(ms)) {
    say("NOTE: the JSON has no complete-case sampling model; the main-model subset uses its clinical set (",
        paste(ref$settings$clin_vars, collapse = ", "), ") + key proteins, time from sampling")
    ms <- list(features = as.character(ref$settings$clin_vars), time_col = "time_samp")
  }
  f <- complete_frame(base, c(ms$features, KEY_PROTEINS), ms$time_col)
  f$id
}
cmp_frames <- list(all = base, model = base[base$id %in% cc_ids, , drop = FALSE])
frame_lab <- c(all = "all ALS", model = "main-model subset")
cmp <- list()
for (fr in names(cmp_frames)) {
  sv <- ref$baseline[[fr]]$variables
  for (vn in names(sv)) {
    s <- sv[[vn]]
    v <- list(var = vn, kind = s$kind, time = s$time)
    g <- describe_var(cmp_frames[[fr]], v)
    cmp[[length(cmp) + 1]] <- data.frame(
      frame = frame_lab[[fr]], variable = vn, label = s$label, kind = s$kind,
      n_source = s$n, source_value = show_val(s), n_target = g$n, target_value = show_val(g),
      source_mean = if (!is.null(s$mean)) s$mean else NA, source_sd = if (!is.null(s$sd)) s$sd else NA,
      target_mean = if (!is.null(g$mean) && !(s$kind == "bin" && g$n_pos > 0 && g$n_pos < 5)) g$mean else NA,
      target_sd = if (!is.null(g$sd) && s$kind == "cont") g$sd else NA,
      smd_target_minus_source = if (s$kind %in% c("cont", "bin")) smd(s, g, s$kind) else NA_real_,
      stringsAsFactors = FALSE)
  }
}
CMP <- do.call(rbind, cmp)
CMP$reading <- ifelse(is.na(CMP$smd_target_minus_source), "",
                      ifelse(abs(CMP$smd_target_minus_source) < 0.1, "balanced (|SMD| < 0.1)",
                             ifelse(abs(CMP$smd_target_minus_source) <= 0.2, "moderate (0.1-0.2)", "clear difference (> 0.2)")))
for (cc in c("source_mean", "source_sd", "target_mean", "target_sd", "smd_target_minus_source")) CMP[[cc]] <- round(CMP[[cc]], 4)
src_tag <- tolower(gsub(" ", "_", SRC_LAB))
tgt_tag <- if (SELF) paste0(src_tag, "_self") else tolower(gsub(" ", "_", TGT_LAB))
names(CMP) <- sub("source", src_tag, sub("target", tgt_tag, names(CMP)))
smd_col <- grep("^smd_", names(CMP), value = TRUE)
write_agg(CMP, file.path(od, "cohort_comparison_smd.csv"), count_cols = grep("^n_", names(CMP), value = TRUE))
say(sprintf("\ncohort comparison: SMD = (%s - %s) / pooled SD", TGT_LAB, SRC_LAB))
for (i in seq_len(nrow(CMP))) say(sprintf("  %-18s %-58s %-46s | %-46s %s", CMP$frame[i], substr(CMP$label[i], 1, 58),
                                          substr(CMP[i, 6], 1, 46), substr(CMP[i, 8], 1, 46),
                                          ifelse(is.na(CMP[[smd_col]][i]), "", sprintf("SMD %.2f", CMP[[smd_col]][i]))))

# ── figures ──────────────────────────────────────────────────────────────────────────────────────────────────────────
cfg_f <- function(x) factor(CONFIG_LABEL[x], levels = CONFIG_LABEL)
# discrimination
dd <- P[P$version == "complete_case" & P$scaling == "locked" & P$method == "locked" & P$metric %in% c("C", paste0("AUC_", MAIN_HORIZON)), ]
if (nrow(dd)) {
  dd$src <- vapply(seq_len(nrow(dd)), function(i) {
    m <- MODELS[[dd$model_id[i]]]
    if (dd$metric[i] == "C") m$apparent$C else m$apparent$AUC[m$apparent$horizons == MAIN_HORIZON]
  }, numeric(1))
  dd$cfg <- cfg_f(dd$config)
  dd$panel <- factor(paste0(ANCHOR_LABEL[dd$anchor], ", ", SET_LABEL[dd$clinical_set]),
                     levels = as.vector(outer(ANCHOR_LABEL, SET_LABEL, paste, sep = ", ")))
  dd$metric_lab <- factor(ifelse(dd$metric == "C", "Harrell's C", paste0("AUC at ", MAIN_HORIZON, " months")),
                          levels = c("Harrell's C", paste0("AUC at ", MAIN_HORIZON, " months")))
  pd <- ggplot(dd, aes(y = cfg)) +
    geom_vline(xintercept = 0.5, colour = PAL$null, linewidth = 0.3, linetype = "dashed") +
    geom_errorbar(aes(xmin = lo, xmax = hi), width = 0.2, orientation = "y", colour = PAL$prot, linewidth = 0.5) +
    geom_point(aes(x = estimate, shape = paste0(TGT_LAB, ", locked (95% CI)")), colour = PAL$prot, size = 1.8) +
    geom_point(aes(x = src, shape = paste0(SRC_LAB, ", apparent")), colour = PAL$ink, size = 1.8) +
    scale_shape_manual(values = setNames(c(16, 5), c(paste0(TGT_LAB, ", locked (95% CI)"), paste0(SRC_LAB, ", apparent"))), name = NULL) +
    scale_y_discrete(limits = rev(levels(dd$cfg))) +
    facet_grid(panel ~ metric_lab, scales = "free_x") +
    labs(x = NULL, y = NULL, title = paste0("Locked ", SRC_LAB, " models in ", TGT_LAB, " (complete case)")) +
    theme_paper() + theme(legend.position = "bottom", strip.text.y = element_text(angle = 0, hjust = 0))
  save_plot(pd, file.path(od, "discrimination"), width = 8.2, height = 5.6)
}

# calibration (complete case, with slope)
if (!is.null(CB)) {
  cb <- CB[CB$version == "complete_case" & CB$clinical_set == "with_slope" & !is.na(CB$observed_risk), ]
  if (nrow(cb)) {
    cb$cfg <- cfg_f(cb$config)
    cb$anc <- factor(ANCHOR_LABEL[cb$anchor], levels = ANCHOR_LABEL)
    cb$h <- factor(paste(cb$horizon, "months"), levels = c("12 months", "24 months"))
    cb$meth <- factor(ifelse(cb$method == "locked", "Locked", "Recalibrated (out of fold)"), levels = c("Locked", "Recalibrated (out of fold)"))
    lim <- c(-0.01, min(1, max(c(cb$mean_predicted_risk, cb$observed_hi), na.rm = TRUE) * 1.05 + 0.01))
    cb$x <- cb$mean_predicted_risk + ifelse(cb$method == "locked", -0.004, 0.004)   # small offset so the two methods do not overlap
    pc <- ggplot(cb, aes(x, observed_risk, colour = h, shape = meth)) +
      geom_abline(slope = 1, intercept = 0, colour = PAL$null, linewidth = 0.4, linetype = "dashed") +
      geom_linerange(aes(ymin = observed_lo, ymax = observed_hi), linewidth = 0.35, alpha = 0.7) +
      geom_point(size = 1.7) +
      scale_colour_manual(values = c("12 months" = PAL$prot, "24 months" = PAL$clin), name = NULL) +
      scale_shape_manual(values = c("Locked" = 16, "Recalibrated (out of fold)" = 2), name = NULL) +
      scale_x_continuous(limits = lim, labels = scales::percent) + scale_y_continuous(limits = lim, labels = scales::percent) +
      coord_equal() + facet_grid(anc ~ cfg) +
      labs(x = "Mean predicted risk of death (quintile)", y = "Observed risk (1 - Kaplan-Meier, 95% CI)",
           title = paste0("Calibration of the locked ", SRC_LAB, " models in ", TGT_LAB, " (complete case, with ALSFRS-R slope)"),
           subtitle = "Quintiles of predicted risk; quintiles with 1-4 deaths by the horizon or without follow-up to it are not shown") +
      theme_paper() + theme(legend.position = "bottom", plot.subtitle = element_text(size = 7.5, colour = PAL$grey))
    save_plot(pc, file.path(od, "calibration"), width = 8.2, height = 6.2)
  } else say("calibration figure not drawn: no bin with an observed risk")
}

# KM by the fixed source tertile groups, with numbers at risk
GROUPS <- c("Low", "Mid", "High")
GCOL <- c(Low = PAL$low, Mid = PAL$mid, High = PAL$high)
km_panel <- function(p) {
  xmax <- min(120, max(24, ceiling(stats::quantile(p$t, 0.95, names = FALSE) / 12) * 12))
  brk <- seq(0, xmax, by = if (xmax > 72) 24 else 12)
  curves <- list(); risk <- list(); labs_ <- character()
  for (gi in 0:2) {
    g <- GROUPS[gi + 1]
    w <- p$grp == gi
    gs <- p$st$groups[[gi + 1]]
    labs_[g] <- if (gs$n == 0) sprintf("%s: n = 0", g) else if (gs$events < MIN_EVENTS) sprintf("%s: n = %s, too few deaths", g, sup(gs$n)) else
      sprintf("%s: n = %s, deaths %s", g, sup(gs$n), sup(gs$events))
    if (gs$n > 0) risk[[g]] <- data.frame(time = brk, group = g, n = vapply(brk, function(x) sum(p$t[w] >= x), numeric(1)))
    if (gs$events < MIN_EVENTS) next
    f <- survival::survfit(survival::Surv(p$t[w], p$e[w]) ~ 1)
    cd <- data.frame(time = c(0, f$time), surv = c(1, f$surv), nrisk = c(sum(w), f$n.risk), group = g)
    curves[[g]] <- cd[cd$nrisk >= 5 & cd$time <= xmax, ]
  }
  cd <- do.call(rbind, curves)
  rk <- do.call(rbind, risk)
  rk$lab <- sup(rk$n)
  rk$group <- factor(rk$group, levels = rev(GROUPS))
  few <- any(vapply(p$st$groups, function(g) g$events < MIN_EVENTS, logical(1)))
  hr <- if (few || is.na(p$st$overall$hr_hl)) "HR high vs low: too few deaths" else
    sprintf("HR high vs low %.2f (%.2f-%.2f)", p$st$overall$hr_hl, p$st$overall$hr_lo, p$st$overall$hr_hi)
  pk <- ggplot() + scale_colour_manual(values = GCOL, breaks = GROUPS, labels = unname(labs_[GROUPS]), drop = FALSE, name = NULL) +
    scale_x_continuous(breaks = brk, limits = c(0, xmax), expand = expansion(mult = c(0.04, 0.02))) +
    scale_y_continuous(limits = c(0, 1), labels = scales::percent, expand = c(0, 0.01)) +
    labs(x = paste("Months", tolower(ANCHOR_LABEL[[p$anchor]])), y = "Survival", title = CONFIG_LABEL[[p$config]], subtitle = hr) +
    theme_paper(8) + theme(legend.position = "inside", legend.position.inside = c(0.99, 0.99), legend.justification = c(1, 1), legend.key.size = unit(0.6, "lines"),
                           legend.background = element_blank(), legend.text = element_text(size = 6.5),
                           plot.subtitle = element_text(size = 7, colour = PAL$grey), plot.title = element_text(size = 8))
  if (!is.null(cd)) {
    cd$group <- factor(cd$group, levels = GROUPS)
    pk <- pk + geom_step(data = cd, aes(time, surv, colour = group), linewidth = 0.55)
  }
  pk <- pk + geom_blank(data = data.frame(time = 0, surv = 0, group = factor(GROUPS, levels = GROUPS)), aes(time, surv, colour = group))
  pr <- ggplot(rk, aes(time, group, label = lab, colour = group)) + geom_text(size = 2.2, family = FONT, show.legend = FALSE) +
    scale_colour_manual(values = GCOL) +
    scale_x_continuous(breaks = brk, limits = c(0, xmax), expand = expansion(mult = c(0.04, 0.02))) +
    labs(x = NULL, y = NULL, title = "Number at risk") + theme_paper(7.5) +
    theme(axis.line = element_blank(), axis.ticks = element_blank(), axis.text.x = element_blank(),
          plot.title = element_text(size = 7, face = "plain"))
  pk / pr + plot_layout(heights = c(4, 1.15))
}
if (length(km_panels)) {
  km_panels <- km_panels[order(vapply(km_panels, function(p) p$anchor != "sampling", logical(1)),
                               vapply(km_panels, function(p) match(p$config, CONFIG_ORDER), numeric(1)))]
  pl <- lapply(km_panels, km_panel)
  pk <- wrap_plots(pl, ncol = 3) + plot_annotation(
    title = paste0("Locked ", SRC_LAB, " models, fixed ", SRC_LAB, " tertile cutoffs, ", TGT_LAB, " (complete case, with ALSFRS-R slope)"),
    subtitle = "Top row: time from sampling; bottom row: time from onset. Numbers at risk below each panel; curves end when fewer than 5 remain at risk.",
    theme = theme_paper() + theme(plot.subtitle = element_text(size = 7.5, colour = PAL$grey)))
  save_plot(pk, file.path(od, "km_locked_groups"), width = 10.5, height = 3.6 * ceiling(length(pl) / 3) + 0.6)
}

# SMD forest
sm <- CMP[!is.na(CMP[[smd_col]]), ]
if (nrow(sm)) {
  lab_order <- unique(CMP$label[CMP$kind %in% c("cont", "bin")])
  sm$lab <- factor(sm$label, levels = rev(lab_order))
  sm$frame <- factor(sm$frame, levels = c("all ALS", "main-model subset"))
  xr <- max(0.5, ceiling(max(abs(sm[[smd_col]])) * 10 + 1) / 10)
  ps <- ggplot(sm, aes(.data[[smd_col]], lab, colour = frame, shape = frame)) +
    annotate("rect", xmin = -0.1, xmax = 0.1, ymin = -Inf, ymax = Inf, fill = PAL$null, alpha = 0.18) +
    geom_vline(xintercept = 0, colour = PAL$ink, linewidth = 0.3) +
    geom_vline(xintercept = c(-0.2, 0.2), colour = PAL$null, linewidth = 0.3, linetype = "dashed") +
    geom_point(size = 2, position = position_dodge(width = 0.5)) +
    scale_colour_manual(values = c("all ALS" = PAL$blue, "main-model subset" = PAL$red), name = NULL) +
    scale_shape_manual(values = c("all ALS" = 16, "main-model subset" = 17), name = NULL) +
    scale_x_continuous(limits = c(-xr, xr)) +
    labs(x = sprintf("Standardized mean difference (%s - %s)", TGT_LAB, SRC_LAB), y = NULL,
         title = paste0(TGT_LAB, " vs ", SRC_LAB, ": baseline characteristics"),
         subtitle = "Shaded: |SMD| < 0.1; dashed: |SMD| = 0.2") +
    theme_paper() + theme(legend.position = "bottom", plot.subtitle = element_text(size = 7.5, colour = PAL$grey))
  save_plot(ps, file.path(od, "smd"), width = 6.8, height = 3.8)
}

# ── self-check, report ───────────────────────────────────────────────────────────────────────────────────────────────
if (SELF) {
  sc_ <- do.call(rbind, self_check)
  d <- max(abs(sc_[, "C_here"] - sc_[, "C_json"]))
  say(sprintf("\nSELF-CHECK on %s: locked C-index vs the apparent C-index in the JSON, %d models, largest difference %.2g -> %s",
              SRC_LAB, nrow(sc_), d, if (d < 1e-8) "reproduced" else "NOT reproduced"))
  if (d >= 1e-8) fail("self-check", sprintf("the locked model does not reproduce the apparent C-index (difference %.3g)", d))
}
say(sprintf("\n%d failure(s)%s", length(failures), if (length(failures)) ": see failures.csv" else ""))
say(sprintf("finished in %.1f min; outputs in %s", as.numeric(difftime(Sys.time(), t_start, units = "mins")), normalizePath(od)))
write_log(file.path(od, "report.txt"))
engine_plan(1)
if (SELF && length(failures)) end_script(1)
