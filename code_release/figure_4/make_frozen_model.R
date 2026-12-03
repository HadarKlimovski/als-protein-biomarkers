# find this folder: Rscript (--file), RStudio "Source" (source() keeps the path), RStudio editor, else the working directory
source(file.path((function() { a <- commandArgs(FALSE); f <- sub("^--file=", "", a[grepl("^--file=", a)]); if (length(f)) return(dirname(normalizePath(f[1]))); for (i in rev(seq_len(sys.nframe()))) { o <- sys.frame(i)$ofile; if (!is.null(o)) return(dirname(normalizePath(o))) }; if (requireNamespace("rstudioapi", quietly = TRUE) && rstudioapi::isAvailable()) { p <- rstudioapi::getSourceEditorContext()$path; if (nzchar(p)) return(dirname(normalizePath(p))) }; getwd() })(), "..", "R_helpers", "R", "common.R"))
# make_frozen_model.R
# ===================
# What I do
#   I lock the Tel Aviv prediction models before anyone looks at the Oxford outcomes. I fit the main spline model
#   (model_spec(): proportional hazards, 1 internal knot at the lifelines percentiles, ridge 0.01) on ALL Tel Aviv
#   participants with complete data, and I write everything Oxford needs into one small JSON file of aggregate numbers:
#   reference/tel_frozen_models.json. 05_external_validation.R reads it on the Oxford side; Oxford data never leave
#   Oxford and Tel Aviv patient rows never leave Sheffield.
#
#   Model sets (one per data version of --versions; R/common.R, decision 2026-10-17)
#     complete_case          the primary locked models: clin_vars(args) (age_samp, sex_female, bulbar, delay, slope),
#                            fitted on the participants complete for the clinical set and all three key proteins. I always
#                            write this set (05 needs it for the cohort comparison), also when "complete" is not in
#                            --versions; I say so when that happens.
#     imputed_<variant>      the imputed-set models: clin_vars(args, imputed = TRUE) (the same + fvc + c9), for every
#                            imputed version in --versions (IMPUTED_VARIANTS, in that order) whose 03_impute.R output is in
#                            private/<cohort>/imputed/ (skipped with a note otherwise):
#                              imputed_fvc_no_outcome  only the participants with an observed ALSFRS-R slope; FVC imputed,
#                                                      slope never imputed (03_impute.R writes only those participants)
#                              imputed_no_outcome      all participants; FVC and slope imputed
#                              imputed_with_outcome    as no_outcome with the outcome in the imputation model (sensitivity)
#                            Pooling: the model is fitted on each imputed dataset and the coefficients are pooled by
#                            Rubin's rules for point estimates (the mean over imputations) on the RAW covariate scale
#                            (beta / SD and the intercept gamma0 - sum(beta * mean / SD)); the pooled model is then written
#                            back on the z-scale with the mean over imputations of the training means and SDs, so its
#                            linear predictor equals the mean of the per-imputation raw linear predictors. The spline
#                            knots depend only on the (never imputed) event times, so they are the same in every
#                            imputation (checked). Cutoffs and apparent performance use the lp averaged over imputations.
#                            Each model is imputed only with what it uses (decision 2026-10-17). I route every model with
#                            imputed_variant_for(variant, has_proteins): for a variant without the outcome (fvc_no_outcome,
#                            no_outcome) the models WITHOUT proteins are fitted on its protein-free twin clin_<variant>
#                            (same participants, same imputation index) and the models with proteins on the variant
#                            itself; with_outcome has no twin and is used for all its models. If the twin is missing I do
#                            not freeze those models and say so. Every model records the imputation variant it was fitted
#                            on (fitted_on_imputation_variant; "observed data (complete case)" for complete_case) and its
#                            data version (data_version: complete or imp_<variant>).
#   Within each set: anchors (--anchors) x 2 clinical sets x 3 configurations (12 frozen models with both anchors)
#     anchor     sampling (time from blood sampling, time_samp) and onset (time from symptom onset, time_onset)
#     clinical   with_slope = the set's clinical covariates; no_slope = the same without the ALSFRS-R slope
#     config     clinical; clinical + GSN + IGFBP2; clinical + GSN + IGFBP2 + MEGF10
#   All three configurations of one anchor x clinical set are fitted on the same participants, so they compare like
#   with like.
#
#   Per model the JSON holds: the frozen fit (freeze_fit(): knots, spline coefficients gamma, covariate coefficients
#   beta per training SD, training mean and SD per feature), the feature types (clinical / protein), the Tel Aviv
#   tertile cutoffs of the linear predictor (quantile type 7), the Tel Aviv apparent C-index and AUC(h), mean
#   predicted and Kaplan-Meier survival at every horizon, the mean / SD / quantiles of the linear predictor, n and
#   events, and the in-sample risk-group summary at the tertile cutoffs (n, deaths, KM survival at 12 / 24 months,
#   KM median, log-rank p, HR high vs low, trend HR).
#   Plus the Tel Aviv baseline summaries for the cohort comparison (all ALS and the main-model subset): age at onset,
#   age at sampling, female sex, bulbar onset, C9orf72, delay onset -> sampling, ALSFRS-R slope, ALSFRS-R total, FVC, observed time
#   from onset, deaths, KM median survival from onset and from sampling, reverse-KM follow-up from sampling.
#   Plus provenance: md5 / sha256 of the input file, md5 of the code that produced the file, git commit when one can
#   be read (pure R, no shell), R and package versions, date.
#
# Reviewer points
#   Reviewer 4 point 8 (a LOCKED model validated in an untouched external cohort: coefficients, transformations,
#   thresholds and cutoffs fixed before outcome access); reviewer 2 (are the risk tertiles portable?); reviewer 1
#   point 2 and reviewer 2 (formal cohort comparison: the Tel Aviv side of the standardized mean differences).
#
# Usage (run once, by Marcel, on the Tel Aviv data)
#   Rscript make_frozen_model.R --cohort tel --data ../spline_pipeline/tel/tel_aviv_cohort_353_raw.csv
#                               --anchors sampling,onset --versions complete,imp_fvc_no_outcome,imp_no_outcome,imp_with_outcome
#                               [--model main] [--clin ...] [--clin-imputed ...] [--private private]
#                               [--out reference/tel_frozen_models.json]
#   The imputed-set models need 03_impute.R to have been run for the same cohort, file and --versions (--private as
#   there). Oxford can only evaluate the anchors and versions that are in the JSON, so I write both anchors and every
#   version for the shipped file.
#   --quick only shortens nothing here (the whole run takes seconds); it is accepted for symmetry with the others.
#
# Outputs
#   reference/<cohort>_frozen_models.json   aggregate only (no IDs, no rows); it ships with the folder
#   The log is printed; nothing else is written.

suppressPackageStartupMessages(library(jsonlite))
source(file.path(ROOT, "R", "engine.R"))
args <- parse_args(c(STD_ARGS, list(out = "")), flags = c("quick"))
t_start <- Sys.time()
res <- load_cohort(args)
spec_name <- if (nzchar(args$model)) args$model else "main"
spec <- model_spec(args)
out_path <- if (nzchar(args$out)) args$out else file.path(ROOT, "reference", paste0(tolower(args$cohort), "_frozen_models.json"))
dir.create(dirname(out_path), recursive = TRUE, showWarnings = FALSE)
if (tolower(args$cohort) != "tel") say("NOTE: source cohort is '", args$cohort, "', not tel; the file is named after it")

say("")
say("== make_frozen_model: lock the ", args$cohort, " models for external validation ==")
say(sprintf("model spec '%s': scale %s, k = %d, knots %s, penalizer %g", spec_name, spec$scale, spec$k, spec$knot_rule, spec$penalizer))
base <- res$base
CLIN_USED <- clin_vars(args)
CLIN_IMP <- clin_vars(args, imputed = TRUE)
miss <- setdiff(c(CLIN_IMP, KEY_PROTEINS), names(base))
if (length(miss)) stop("columns not in the cohort frame: ", paste(miss, collapse = ", "), call. = FALSE)
say("complete-case clinical set: ", paste(CLIN_USED, collapse = ", "), "; imputed-set clinical set: ", paste(CLIN_IMP, collapse = ", "))
VERSIONS <- versions_sel(args)
ANCHORS <- anchors_sel(args)
say("versions: ", paste(VERSIONS, collapse = ", "), "; anchors: ", paste(ANCHORS, collapse = ", "))
if (!"complete" %in% VERSIONS) say("NOTE: 'complete' is not in --versions; I write the complete-case set anyway (05 needs it)")
if (!"sampling" %in% ANCHORS) stop("--anchors must include sampling (the main-model baseline summary uses that frame)", call. = FALSE)
if (!all(c("sampling", "onset") %in% ANCHORS))
  say("NOTE: only the anchor(s) ", paste(ANCHORS, collapse = ", "), " are frozen; Oxford cannot evaluate the other one with this file")
variants_for <- function(clin) list(with_slope = clin, no_slope = setdiff(clin, "slope"))
CONFIGS <- list(clinical = character(), clin_GSN = "GSN", clin_IGFBP2 = "IGFBP2", clin_MEGF10 = "MEGF10",   # singles added 2026-11-12
                clin_GSN_IGFBP2 = c("GSN", "IGFBP2"), clin_GSN_IGFBP2_MEGF10 = c("GSN", "IGFBP2", "MEGF10"))
CONFIG_LABEL <- c(clinical = "Clinical", clin_GSN = "Clinical + GSN", clin_IGFBP2 = "Clinical + IGFBP2", clin_MEGF10 = "Clinical + MEGF10",
                  clin_GSN_IGFBP2 = "Clinical + GSN + IGFBP2", clin_GSN_IGFBP2_MEGF10 = "Clinical + GSN + IGFBP2 + MEGF10")

# ── helpers ──────────────────────────────────────────────────────────────────────────────────────────────────────────
fin <- function(x) { x <- as.numeric(x); x[!is.finite(x)] <- NA; x }   # JSON: non-finite -> null (flagged separately)
km_at <- function(t, e, h) { k <- .km_curve(t, e); .step_at(k$time, k$surv, h) }

# risk groups (0 = low, 1 = mid, 2 = high): the same summaries as 05_external_validation.R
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
  }
  m <- grp %in% c(0, 2)
  if (length(unique(grp[m])) == 2 && sum(e[m]) > 0) {
    hi <- as.numeric(grp[m] == 2)
    ch <- tryCatch(survival::coxph(survival::Surv(t[m], e[m]) ~ hi), error = function(err) err)
    if (inherits(ch, "error")) notes <- c(notes, paste("high-vs-low Cox failed:", conditionMessage(ch))) else {
      ov$hr_hl <- exp(unname(stats::coef(ch)))
      ci <- exp(suppressMessages(stats::confint(ch)))
      ov$hr_lo <- ci[1, 1]; ov$hr_hi <- ci[1, 2]
    }
  }
  groups <- lapply(0:2, function(g) {
    w <- grp == g
    if (!any(w)) return(list(group = c("Low", "Mid", "High")[g + 1], n = 0L, events = 0L, surv12 = NA_real_,
                             surv24 = NA_real_, km_median = NA_real_, km_median_reached = FALSE))
    med <- .km_median(t[w], e[w])
    list(group = c("Low", "Mid", "High")[g + 1], n = sum(w), events = as.integer(sum(e[w])),
         surv12 = km_at(t[w], e[w], 12), surv24 = km_at(t[w], e[w], 24), km_median = fin(med),
         km_median_reached = is.finite(med))
  })
  list(groups = groups, overall = lapply(ov, fin), notes = notes)
}

# baseline summaries (cont: n, mean, SD, median, quartiles; bin: n, n_pos, proportion; km: KM median and 95% CI)
COMPARE_VARS <- list(
  list(var = "age_onset", label = "Age at onset (years)", kind = "cont"),
  list(var = "age_samp", label = "Age at sampling (years)", kind = "cont"),
  list(var = "sex_female", label = "Female sex", kind = "bin"),
  list(var = "bulbar", label = "Bulbar onset", kind = "bin"),
  list(var = "c9", label = "C9orf72 repeat expansion", kind = "bin"),
  list(var = "delay", label = "Delay onset to sampling (months)", kind = "cont"),
  list(var = "slope", label = "ALSFRS-R slope (points/month)", kind = "cont"),
  list(var = "alsfrs", label = "ALSFRS-R total at sampling", kind = "cont"),
  list(var = "fvc", label = "FVC (% predicted)", kind = "cont"),
  list(var = "time_onset", label = "Observed time from onset to death or censoring (months)", kind = "cont"),
  list(var = "event", label = "Died during follow-up", kind = "bin"),
  list(var = "km_onset", label = "KM median survival from onset (months)", kind = "km", time = "time_onset"),
  list(var = "km_sampling", label = "KM median survival from sampling (months)", kind = "km", time = "time_samp"),
  list(var = "followup", label = "Follow-up from sampling, reverse KM median (months)", kind = "followup", time = "time_samp"))

km_med_ci <- function(t, e) {
  f <- survival::survfit(survival::Surv(t, e) ~ 1, conf.type = "log-log")
  q <- summary(f)$table
  c(median = fin(q[["median"]]), lo = fin(q[["0.95LCL"]]), hi = fin(q[["0.95UCL"]]))
}
describe_var <- function(d, v) {
  if (v$kind %in% c("km", "followup")) {
    ok <- !is.na(d[[v$time]]) & !is.na(d$event) & d[[v$time]] > 0
    t <- d[[v$time]][ok]; e <- d$event[ok]
    if (v$kind == "followup") e <- 1 - e
    m <- km_med_ci(t, e)
    return(list(label = v$label, kind = v$kind, time = v$time, n = sum(ok), events = as.integer(sum(e)),
                median = m[["median"]], lo = m[["lo"]], hi = m[["hi"]]))
  }
  x <- d[[v$var]]
  x <- x[!is.na(x)]
  if (v$kind == "bin") return(list(label = v$label, kind = "bin", n = length(x), n_pos = as.integer(sum(x == 1)),
                                   mean = mean(x == 1), sd = stats::sd(as.numeric(x == 1))))
  q <- stats::quantile(x, c(0.25, 0.5, 0.75), type = 7, names = FALSE)
  list(label = v$label, kind = "cont", n = length(x), mean = mean(x), sd = stats::sd(x), median = q[2], q25 = q[1], q75 = q[3])
}

file_hash <- function(f) {
  out <- list(md5 = unname(tools::md5sum(f)))
  if (requireNamespace("digest", quietly = TRUE)) out$sha256 <- digest::digest(file = f, algo = "sha256")
  out
}
git_commit <- function(dir) {           # read .git/HEAD without a shell; NA when not a repository
  d <- normalizePath(dir)
  repeat {
    g <- file.path(d, ".git")
    if (dir.exists(g)) break
    p <- dirname(d)
    if (p == d) return(NA_character_)
    d <- p
  }
  head <- tryCatch(trimws(readLines(file.path(g, "HEAD"), warn = FALSE)[1]), error = function(err) NA_character_)
  if (is.na(head)) return(NA_character_)
  if (!startsWith(head, "ref: ")) return(head)
  ref <- sub("^ref: ", "", head)
  f <- file.path(g, ref)
  if (file.exists(f)) return(trimws(readLines(f, warn = FALSE)[1]))
  pk <- file.path(g, "packed-refs")
  if (file.exists(pk)) {
    l <- grep(paste0(" ", ref, "$"), readLines(pk, warn = FALSE), value = TRUE)
    if (length(l)) return(sub(" .*$", "", l[1]))
  }
  NA_character_
}

# ── fit the models ───────────────────────────────────────────────────────────────────────────────────────────────────
# pool per-imputation fits (Rubin's rules for the point estimates, on the raw covariate scale; see the header)
pool_fits <- function(fits) {
  kn <- fits[[1]]$knots
  for (f in fits) if (max(abs(f$knots - kn)) > 1e-12) stop("the spline knots differ between imputations; cannot pool")
  braw <- sapply(fits, function(f) f$beta / f$sd)
  g0raw <- vapply(fits, function(f) f$gamma[1] - sum(f$beta * f$mu / f$sd), numeric(1))
  gam <- sapply(fits, function(f) f$gamma)
  if (!is.matrix(braw)) braw <- matrix(braw, nrow = length(fits[[1]]$beta))
  b <- rowMeans(braw)
  mu <- rowMeans(sapply(fits, function(f) f$mu))
  sd <- rowMeans(sapply(fits, function(f) f$sd))
  out <- fits[[1]]
  out$gamma <- rowMeans(gam)
  out$gamma[1] <- mean(g0raw) + sum(b * mu)
  out$beta <- setNames(b * sd, names(fits[[1]]$beta))
  out$mu <- setNames(mu, names(fits[[1]]$mu)); out$sd <- setNames(sd, names(fits[[1]]$sd))
  out$loglik <- NA_real_; out$vcov <- NULL; out$warning <- NA_character_
  out
}
fit_one <- function(fr, feats, tc) {
  fit <- fit_spline(fr, feats, tc, k = spec$k, scale = spec$scale, knot_rule = spec$knot_rule, penalizer = spec$penalizer)
  if (!fit$ok) stop(sprintf("fit failed (%s, %s): %s", tc, paste(feats, collapse = "+"), fit$error), call. = FALSE)
  if (!is.na(fit$warning)) say("  WARNING: ", fit$warning)
  fit
}

# the model sets: complete case always; imputed sets when 03_impute.R output is there
SETS <- list(complete_case = list(clin = CLIN_USED, frames = list(base), label = "complete case", version = "complete"))
imputed_info <- list()
for (v in IMPUTED_VARIANTS) {     # the imputed versions of --versions, in that order (parse_args sets IMPUTED_VARIANTS)
  d <- imputed_dir(args, v)
  if (!length(list.files(d, pattern = "^imp_[0-9]+\\.rds$"))) {
    say("NOTE: no imputed data for variant '", v, "' in ", d, ": the imputed-set models for it are NOT frozen ",
        "(run 03_impute.R for this cohort first, then this script again)")
    imputed_info[[v]] <- list(available = FALSE, folder_checked = normalizePath(d, mustWork = FALSE))
    next
  }
  imp <- load_imputed(args, v)
  ids <- imp[[1]]$id
  if (!all(ids %in% base$id) || any(vapply(imp, function(x) !identical(x$id, ids), logical(1))))
    stop("imputed data '", v, "' do not match this data file (participant IDs differ)", call. = FALSE)
  mf <- file.path(d, "manifest.json")
  man <- if (file.exists(mf)) read_json(mf, simplifyVector = TRUE) else list()
  if (isTRUE(man$quick)) say("WARNING: the '", v, "' imputations were made with 03_impute.R --quick (m = 2); not for the final file")
  if (!is.null(man$data_file) && man$data_file != basename(args$data))
    say("WARNING: the '", v, "' imputations were made from ", man$data_file, ", not ", basename(args$data))
  imputed_info[[v]] <- list(available = TRUE, m = length(imp), n = nrow(imp[[1]]), manifest_created = man$created,
                            manifest_data_file = man$data_file, manifest_quick = man$quick, manifest_seed = man$seed)
  if (v == "fvc_no_outcome" && anyNA(imp[[1]]$slope))
    stop("the 'fvc_no_outcome' imputations contain participants without an observed ALSFRS-R slope; they come from an ",
         "older 03_impute.R: re-run it", call. = FALSE)
  # decision 2026-10-17: each model is imputed only with what it uses. For a variant without the outcome, the models
  # WITHOUT proteins are fitted on its protein-free twin (imputed_variant_for(v, FALSE) = clin_<v>, same imputation
  # index); the models with proteins on v itself (imputed_variant_for(v, TRUE) = v).
  if (imputed_variant_for(v, has_proteins = TRUE) != v) stop("imputed_variant_for() routes protein models of '", v, "' elsewhere; not handled here", call. = FALSE)
  frames_clin <- NULL
  cv <- imputed_variant_for(v, has_proteins = FALSE)
  if (cv != v) {
    dc <- imputed_dir(args, cv)
    if (!length(list.files(dc, pattern = "^imp_[0-9]+\\.rds$"))) {
      say("NOTE: no '", cv, "' imputations in ", dc, ": the protein-free models of set imputed_", v,
          " are NOT frozen (re-run 03_impute.R, which writes '", cv, "' together with '", v, "')")
    } else {
      impc <- load_imputed(args, cv)
      if (length(impc) != length(imp) || any(vapply(impc, function(x) !identical(x$id, ids), logical(1))))
        stop("'", cv, "' does not match '", v, "' (number of imputations or participants differ): re-run 03_impute.R", call. = FALSE)
      frames_clin <- impc
      mc <- file.path(dc, "manifest.json")
      manc <- if (file.exists(mc)) read_json(mc, simplifyVector = TRUE) else list()
      imputed_info[[cv]] <- list(available = TRUE, m = length(impc), n = nrow(impc[[1]]), manifest_created = manc$created,
                                 manifest_data_file = manc$data_file, manifest_quick = manc$quick, manifest_seed = manc$seed,
                                 used_for = paste0("models without proteins of set imputed_", v))
    }
  }
  SETS[[paste0("imputed_", v)]] <- list(clin = CLIN_IMP, frames = imp, frames_clin = frames_clin, variant = v, clin_variant = cv,
                                        version = paste0("imp_", v),
                                        label = sprintf("imputed %s (%s, m = %d)", v, VARIANT_LABEL[[v]], length(imp)))
  say(sprintf("set imputed_%s: %s; m = %d, %d participants; protein-free models on '%s', models with proteins on '%s'",
              v, VARIANT_LABEL[[v]], length(imp), nrow(imp[[1]]), cv, v))
}

models <- list()
live <- list()        # in-memory fits, for the read-back check
main_frame_ids <- NULL
for (sn in names(SETS)) {
  S_ <- SETS[[sn]]
  for (anchor in ANCHORS) {
    tc <- time_col_for(anchor)
    for (vn in names(variants_for(S_$clin))) {
      clin <- variants_for(S_$clin)[[vn]]
      need <- c(clin, KEY_PROTEINS)
      f1 <- S_$frames[[1]]
      keep <- !is.na(f1[[tc]]) & !is.na(f1$event) & f1[[tc]] > 0
      if (sn == "complete_case") keep <- keep & stats::complete.cases(f1[, need, drop = FALSE]) else {
        left <- sum(vapply(S_$frames, function(x) sum(is.na(as.matrix(x[keep, need, drop = FALSE]))), numeric(1)))
        if (left) stop("covariates still missing in the imputed data '", sn, "': ",
                       paste(need[colSums(is.na(f1[keep, need, drop = FALSE])) > 0], collapse = ", "), call. = FALSE)
      }
      frs <- lapply(S_$frames, function(x) x[keep, , drop = FALSE])
      fr <- frs[[1]]
      t <- fr[[tc]]; e <- fr$event
      say(sprintf("\n[%s | %s | %s] time %s; %d of %d participants (%s%s); %d deaths", S_$label, anchor, vn, tc, nrow(fr),
                  nrow(f1), paste(clin, collapse = ", "), paste0(" + ", paste(KEY_PROTEINS, collapse = ", ")), sum(e)))
      if (sn == "complete_case" && anchor == "sampling" && vn == "with_slope") main_frame_ids <- fr$id
      for (cn in names(CONFIGS)) {
        feats <- c(clin, CONFIGS[[cn]])
        fitted_on <- if (sn == "complete_case") "observed data (complete case)" else
          imputed_variant_for(S_$variant, has_proteins = length(CONFIGS[[cn]]) > 0)
        frs_m <- frs
        if (sn != "complete_case" && fitted_on != S_$variant) {
          if (fitted_on != S_$clin_variant) stop("unexpected imputation variant '", fitted_on, "' for ", cn, " in ", sn, call. = FALSE)
          if (is.null(S_$frames_clin)) { say("  ", cn, ": NOT frozen (no '", S_$clin_variant, "' imputations)"); next }
          frs_m <- lapply(S_$frames_clin, function(x) x[keep, , drop = FALSE])
          if (any(vapply(frs_m, function(x) anyNA(x[, c(tc, "event", feats)]), logical(1))))
            stop("missing values in the '", S_$clin_variant, "' imputations for ", paste(feats, collapse = ", "), call. = FALSE)
          fitted_on <- S_$clin_variant
          say("  ", cn, ": fitted on the '", S_$clin_variant, "' imputations (no proteins in their imputation model)")
        }
        fits <- lapply(frs_m, fit_one, feats = feats, tc = tc)
        fit <- if (length(fits) == 1) fits[[1]] else pool_fits(fits)
        if (length(fits) > 1) {   # check: pooled eta = mean of the per-imputation eta (lp + gamma0), on every imputed dataset
          dev <- max(vapply(frs_m, function(x) {
            own <- rowMeans(sapply(fits, function(f) predict_spline(f, x, numeric(0))$lp + f$gamma[1]))
            max(abs(predict_spline(fit, x, numeric(0))$lp + fit$gamma[1] - own))
          }, numeric(1)))
          if (dev > 1e-8) stop(sprintf("pooling check failed for %s (%.3g)", cn, dev), call. = FALSE)
        }
        lps <- sapply(frs_m, function(x) predict_spline(fit, x, numeric(0))$lp)
        lp <- if (is.matrix(lps)) rowMeans(lps) else lps
        eta <- outer(lp, drop(.rp_basis(log(HORIZONS), fit$knots)$B %*% fit$gamma), "+")
        S <- if (fit$scale == "odds") stats::plogis(-eta) else exp(-exp(eta))     # S(h) from the (averaged) lp
        cuts <- stats::quantile(lp, c(1 / 3, 2 / 3), type = 7, names = FALSE)
        grp <- as.integer(lp > cuts[1]) + as.integer(lp > cuts[2])
        C <- c_harrell(t, e, lp)
        auc <- vapply(HORIZONS, function(h) auc_uno(t, e, t, e, lp, h, cap = FALSE), numeric(1))
        km_S <- vapply(HORIZONS, function(h) km_at(t, e, h), numeric(1))
        id <- paste(sn, anchor, vn, cn, sep = "__")
        ftype <- setNames(as.list(ifelse(feats %in% KEY_PROTEINS, "protein", "clinical")), feats)
        models[[id]] <- list(
          id = id, set = sn, anchor = anchor, time_col = tc, clinical_set = vn, config = cn, config_label = CONFIG_LABEL[[cn]],
          features = feats, feature_type = ftype,
          pooling = if (length(fits) == 1) "none (one dataset)" else
            sprintf("fitted on each of %d imputations; Rubin's rules (mean) on the raw-scale coefficients; mean training mean/SD", length(fits)),
          n_imputations = length(fits),
          fitted_on_imputation_variant = fitted_on,
          data_version = S_$version,
          fit = freeze_fit(fit),
          train_mean = setNames(as.list(unname(fit$mu)), feats), train_sd = setNames(as.list(unname(fit$sd)), feats),
          beta_per_sd = setNames(as.list(unname(fit$beta)), feats),
          hr_per_sd = setNames(as.list(exp(unname(fit$beta))), feats),
          beta_per_sd_by_imputation = if (length(fits) > 1) lapply(fits, function(f) unname(f$beta)) else NULL,
          n = nrow(fr), events = as.integer(sum(e)),
          tertile_cutoffs = cuts,
          apparent = list(C = C, horizons = HORIZONS, AUC = fin(auc), mean_pred_S = unname(colMeans(S)), km_S = km_S,
                          citl = fin(vapply(seq_along(HORIZONS), function(j) citl(t, e, S[, j], HORIZONS[j]), numeric(1))),
                          lp = if (length(fits) == 1) "lp of the fitted data" else "lp averaged over the imputations"),
          lp_summary = list(mean = mean(lp), sd = stats::sd(lp),
                            quantiles = stats::quantile(lp, c(0.05, 0.25, 0.5, 0.75, 0.95), type = 7, names = FALSE),
                            probs = c(0.05, 0.25, 0.5, 0.75, 0.95)),
          groups = group_stats(t, e, grp))
        live[[id]] <- list(fit = fit, frames = frs_m, lp = lp)
        gs <- models[[id]]$groups
        say(sprintf("  %-24s C = %.4f, AUC(24) = %.3f, cutoffs %.4f / %.4f, groups n %s, deaths %s, HR high vs low %.2f",
                    cn, C, auc[HORIZONS == 24], cuts[1], cuts[2],
                    paste(vapply(gs$groups, function(g) g$n, numeric(1)), collapse = "/"),
                    paste(vapply(gs$groups, function(g) g$events, numeric(1)), collapse = "/"), gs$overall$hr_hl))
        say(sprintf("  %-24s beta per SD: %s", "", paste(sprintf("%s %.3f", feats, fit$beta), collapse = ", ")))
      }
    }
  }
}

# ── baseline summaries ───────────────────────────────────────────────────────────────────────────────────────────────
frames <- list(all = list(description = "all ALS participants in the file (each variable on its non-missing values)", d = base),
               model = list(description = paste0("main-model subset: complete for ", paste(c(CLIN_USED, KEY_PROTEINS), collapse = ", "),
                                                 ", time from sampling > 0 (the complete-case sampling / with_slope frame)"),
                            d = base[base$id %in% main_frame_ids, , drop = FALSE]))
baseline <- lapply(frames, function(f) list(description = f$description, n = nrow(f$d),
                                            variables = setNames(lapply(COMPARE_VARS, function(v) describe_var(f$d, v)),
                                                                 vapply(COMPARE_VARS, `[[`, "", "var"))))
say("\nbaseline summaries (all ALS | main-model subset):")
for (v in COMPARE_VARS) {
  a <- baseline$all$variables[[v$var]]; m <- baseline$model$variables[[v$var]]
  fmtv <- function(z) switch(z$kind, cont = sprintf("n=%d mean %.2f (SD %.2f), median %.2f", z$n, z$mean, z$sd, z$median),
                             bin = sprintf("n=%d %.1f%%", z$n, 100 * z$mean),
                             sprintf("n=%d median %.1f (%.1f-%.1f)", z$n, z$median, z$lo, z$hi))
  say(sprintf("  %-55s %-42s | %s", v$label, fmtv(a), fmtv(m)))
}

# ── provenance and write ─────────────────────────────────────────────────────────────────────────────────────────────
code_files <- c(file.path(ROOT, "..", "figure_4", "make_frozen_model.R"), file.path(ROOT, "R", "engine.R"), file.path(ROOT, "R", "common.R"),
                file.path(ROOT, "R", paste0("cohort_", tolower(args$cohort), ".R")))
ref <- list(
  format = "frozen_models v1",
  description = paste("Aggregate numbers only (coefficients, means, SDs, cutoffs, summary statistics); no participant",
                      "IDs and no participant-level rows. Written by make_frozen_model.R; read by 05_external_validation.R."),
  created = format(Sys.time(), "%Y-%m-%dT%H:%M:%S%z"),
  source_cohort = tolower(args$cohort),
  input = c(list(file_name = basename(args$data), n_rows_after_loader = nrow(base)), file_hash(args$data)),
  code = list(files = setNames(as.list(unname(tools::md5sum(code_files))), basename(code_files)),
              git_commit_of_repository = git_commit(ROOT),
              git_note = "the commit of the repository HEAD when written; uncommitted changes are only visible in the file md5s",
              r_version = R.version.string, survival = as.character(utils::packageVersion("survival")),
              jsonlite = as.character(utils::packageVersion("jsonlite"))),
  settings = list(model = spec_name, spec = spec, engine = ENGINE_DEFAULT, clin_vars = CLIN_USED, clin_vars_imputed = CLIN_IMP,
                  model_sets = names(SETS), versions = VERSIONS, anchors = ANCHORS,
                  version_labels = c(list(complete = "complete case"), as.list(VARIANT_LABEL[intersect(IMPUTED_VARIANTS, names(VARIANT_LABEL))])),
                  routing = paste("models without proteins of a variant without the outcome are fitted on its protein-free twin",
                                  "clin_<variant> (imputed_variant_for); models with proteins, and every with_outcome model, on the",
                                  "variant itself; see fitted_on_imputation_variant per model"),
                  imputed = imputed_info,
                  key_proteins = KEY_PROTEINS, horizons = HORIZONS, main_horizon = MAIN_HORIZON,
                  tertiles = "quantile(lp, c(1/3, 2/3), type = 7); group = (lp > cut1) + (lp > cut2): low, mid, high",
                  scaling = paste("lp = sum(beta * (x - train_mean) / train_sd); higher lp = higher risk; S(t) =",
                                  "exp(-exp(s(log t; gamma) + lp)) on the hazard scale, 1 / (1 + exp(s + lp)) on the odds scale"),
                  frames = paste("per set x anchor x clinical set: complete case = complete for the clinical set and all key",
                                 "proteins, time > 0; imputed = every participant of 03_impute.R with time > 0",
                                 "(fvc_no_outcome: only those with an observed ALSFRS-R slope)")),
  models = models,
  baseline = baseline)
write_json(ref, out_path, auto_unbox = TRUE, digits = I(17),   # 17 significant digits: exact round trip
           pretty = TRUE, na = "null", null = "null")

# read it back and check that the frozen fit predicts what the live fit predicted
chk <- read_json(out_path, simplifyVector = TRUE)
worst <- c(lp = 0, S = 0, C = 0)
for (id in names(models)) {
  m <- chk$models[[id]]
  L <- live[[id]]
  a <- predict_spline(L$fit, L$frames[[1]], HORIZONS)
  b <- predict_spline(m$fit, L$frames[[1]], HORIZONS)
  lpb <- rowMeans(sapply(L$frames, function(x) predict_spline(m$fit, x, numeric(0))$lp))
  worst <- pmax(worst, c(max(abs(a$lp - b$lp)), max(abs(a$S - b$S)),
                         abs(c_harrell(L$frames[[1]][[m$time_col]], L$frames[[1]]$event, lpb) - m$apparent$C)))
}
say(sprintf(paste("\nread-back check (in-memory fit vs JSON) over all %d models: largest difference in lp %.2g, in S(h) %.2g,",
                  "in the apparent C-index %.2g"), length(models), worst[["lp"]], worst[["S"]], worst[["C"]]))
if (any(worst > 1e-12)) stop("the JSON round trip changed the predictions", call. = FALSE)
say("wrote ", normalizePath(out_path), " (", round(file.size(out_path) / 1024), " KB; aggregate only)")
say(sprintf("input md5 %s; finished in %.1f s", ref$input$md5, as.numeric(difftime(Sys.time(), t_start, units = "secs"))))
