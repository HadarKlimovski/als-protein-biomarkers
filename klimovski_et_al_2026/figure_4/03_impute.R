# find this folder: Rscript (--file), RStudio "Source" (source() keeps the path), RStudio editor, else the working directory
source(file.path((function() { a <- commandArgs(FALSE); f <- sub("^--file=", "", a[grepl("^--file=", a)]); if (length(f)) return(dirname(normalizePath(f[1]))); for (i in rev(seq_len(sys.nframe()))) { o <- sys.frame(i)$ofile; if (!is.null(o)) return(dirname(normalizePath(o))) }; if (requireNamespace("rstudioapi", quietly = TRUE) && rstudioapi::isAvailable()) { p <- rstudioapi::getSourceEditorContext()$path; if (nzchar(p)) return(dirname(normalizePath(p))) }; getwd() })(), "..", "R_helpers", "R", "common.R"))
# 03_impute.R
# ===========
# What I do
#   I multiply impute the baseline frame (one row per participant, first sample) so that the later scripts (04-08)
#   can fit their survival models on all participants instead of the complete cases only. I impute on the raw scale
#   with mice, predictive mean matching for every variable (binaries included, as in the Tel Aviv / ENCALS recipe),
#   m = 10 imputations, maxit = 10 iterations, seed 42. The imputation model holds the CLINICAL variables only: proteins
#   and NfL are never in it, and every analysis model (with or without proteins) uses the same imputed data, so a
#   protein model differs from the clinical model only by the added protein (decision 2026-10-17). Versions (--versions):
#     fvc_no_outcome  only participants WITH an observed ALSFRS-R slope; FVC (and the few missing onset sites) imputed;
#                     slope / ALSFRS-R never imputed (imputing them absorbed GSN's association, which tracks ALSFRS-R)
#     no_outcome      all participants; FVC and slope / ALSFRS-R imputed (ALSFRS-R total derived from slope, passive)
#     with_outcome    as no_outcome plus the event and the Nelson-Aalen cumulative hazard (White & Royston 2009) in the
#                     imputation model: a sensitivity analysis only, optimistic for prediction
#   delay_diag is not in the imputation model at all (decision 2026-10-17): it is carried as observed, with its NAs.
#   Outcome columns (time_samp, time_onset, event) and id are never imputed. Participants with a missing event or a
#   missing / non-positive time from sampling are removed before imputation and counted.
#
# Reviewer points
#   Reviewer 2 and reviewer 4: multiple imputation that is compatible with a censored survival outcome, plus a
#   sensitivity analysis (the no_outcome variant) and diagnostics (missingness, convergence, observed vs imputed).
#
# Usage
#   Rscript 03_impute.R --data <file> [--cohort oxford] [--outdir results] [--private private]
#                       [--m 10] [--maxit 10] [--imp-seed 42] [--quick]
#   --quick: m = 2, maxit = 2 (a fast test of the plumbing, not for analysis)
#
# Outputs
#   private/<cohort>/imputed/<variant>/imp_<i>.rds   one completed baseline data.frame per imputation, read back by
#                                                      load_imputed(); same participants (those with a usable outcome)
#                                                      in the same order as the baseline frame; every standard column
#                                                      kept, plus the key proteins and NfL (Olink, column nfl_olink).
#   private/<cohort>/imputed/<variant>/manifest.json   what was imputed, with what, and how many participants
#   results/<cohort>/03_impute/  (aggregate only)
#     missing_before.csv          missing values per variable before imputation and the role of each variable
#     logged_events_<variant>.csv mice logged events (collinear / constant predictors removed along the way)
#     observed_vs_imputed.csv     mean and SD of observed vs imputed values, per variable and variant
#     trace_<variant>.png/.pdf    convergence: chain mean and SD per iteration, one line per imputation chain
#     report.txt                  the full log
#
# Assumptions
#   The cohort loader gives the standard columns of R/common.R. A variable that is absent, entirely missing or
#   constant is dropped from the imputation model (I say which). centre enters as a factor when it has more than one
#   level and is dropped otherwise. Variables that are not in the list in section 2 of the code are
#   carried along unimputed (e.g. ECAS), so a later model that needs them must use complete cases or skip MI.
#   The systemic markers (CRP, CK, ferritin, C3, C4) are imputed on the raw scale like everything else (pmm keeps
#   imputed values inside the observed range, so they stay positive); 08 log-transforms them afterwards when skewed.

suppressPackageStartupMessages({
  library(mice)
  library(ggplot2)
})

args <- parse_args(c(STD_ARGS, list(m = 10, maxit = 10, imp_seed = 42)), flags = c("quick"))
if (isTRUE(args$quick)) { args$m <- 2; args$maxit <- 2 }
t_start <- Sys.time()
res <- load_cohort(args)
od <- out_dir(args, "03_impute")

say("")
say("== 03_impute: multiple imputation of the baseline frame ==")
say(sprintf("cohort %s; m = %d, maxit = %d, method = pmm, seed = %d%s", args$cohort, args$m, args$maxit, args$imp_seed,
            if (isTRUE(args$quick)) " (--quick)" else ""))

base <- res$base
proteins <- attr(res$base, "proteins")

# ── 1 participants with a usable outcome ────────────────────────────────────────────────────────────────────────────
ok_out <- !is.na(base$event) & !is.na(base$time_samp) & base$time_samp > 0
say(sprintf("participants in the baseline frame: %d; removed before imputation (missing event or time from sampling missing / <= 0): %s",
            nrow(base), sup(sum(!ok_out))))
if (sum(!is.na(base$event) & is.na(base$time_samp))) say("  of these, time from sampling missing: ", sup(sum(!is.na(base$event) & is.na(base$time_samp))))
if (sum(base$time_samp <= 0, na.rm = TRUE)) say("  of these, time from sampling <= 0: ", sup(sum(base$time_samp <= 0, na.rm = TRUE)))
if (sum(is.na(base$event))) say("  of these, event missing: ", sup(sum(is.na(base$event))))
bv <- base[ok_out, , drop = FALSE]
rownames(bv) <- NULL
say(sprintf("participants imputed: %d (%d deaths)", nrow(bv), sum(bv$event == 1)))

# ── 2 the imputation variables ──────────────────────────────────────────────────────────────────────────────────────
# (decisions 2026-10-15: Olink NEFL is the only NfL, so nfl_msd is not imputed; ftd is not used. cog_impaired, riluzole
# and centre are no longer analysis covariates but stay in as auxiliary predictors when the cohort has them)
# (decision 2026-10-17: delay_diag is neither imputed nor a predictor; it stays in the frames as observed, with its NAs)
IMP_VARS <- unique(c(CLIN, clin_vars(args), "age_onset", "age_samp", "fvc", "bulbar", "c9", "alsfrs", "kings",   # bmi left out (decision 2026-10-20: Table 1 and 09 only)
                     "sample_year", "cog_impaired", "riluzole", "centre",   # crp, ck, ferritin, c3, c4 left out (decision 2026-11-02: sensitivity only)
                     KEY_PROTEINS, NFL))
role <- data.frame(variable = IMP_VARS, n_missing = NA_integer_, pct_missing = NA_real_, n_levels = NA_integer_,
                   role = "", stringsAsFactors = FALSE)
use <- character()
for (v in IMP_VARS) {
  i <- match(v, role$variable)
  if (!v %in% names(bv)) { role$role[i] <- "dropped: not in the cohort data"; next }
  x <- bv[[v]]
  role$n_missing[i] <- sum(is.na(x))
  role$pct_missing[i] <- round(100 * mean(is.na(x)), 1)
  role$n_levels[i] <- length(unique(x[!is.na(x)]))
  if (all(is.na(x))) { role$role[i] <- "dropped: entirely missing"; next }
  if (role$n_levels[i] <= 1) { role$role[i] <- "dropped: constant"; next }
  role$role[i] <- if (any(is.na(x))) "imputed and predictor" else "predictor (complete)"
  use <- c(use, v)
}
for (i in which(startsWith(role$role, "dropped"))) say(sprintf("  %s %s", role$variable[i], role$role[i]))
if ("delay_diag" %in% names(bv))
  say("delay_diag is not in the imputation model (neither imputed nor a predictor); it is carried as observed (",
      sup(sum(is.na(bv$delay_diag))), " missing)")
say("missing values before imputation (participants with a usable outcome):")
for (i in which(!startsWith(role$role, "dropped")))
  say(sprintf("  %-13s %4s missing (%5.1f%%)  %s", role$variable[i], sup(role$n_missing[i]), role$pct_missing[i], role$role[i]))
# a variable that is an exact copy of another (same values, same missing pattern; e.g. ftd = cog_impaired in Tel Aviv
# before ftd was dropped)
# would be removed as collinear by mice and then left unimputed; I keep it out of the model and copy the other one
dup_of <- character()
for (j in seq_along(use)[-1]) for (u in setdiff(use[seq_len(j - 1)], names(dup_of))) {
  v <- use[j]
  if (identical(is.na(bv[[v]]), is.na(bv[[u]])) && isTRUE(all(as.character(bv[[v]]) == as.character(bv[[u]]), na.rm = TRUE))) {
    dup_of[v] <- u
    role$role[role$variable == v] <- paste0("copy of ", u, " (identical values and missing pattern; not in the model, copied after imputation)")
    say("  ", v, " is identical to ", u, ": left out of the imputation model and copied from ", u, " after imputation")
    break
  }
}
use <- setdiff(use, names(dup_of))
to_impute <- use[vapply(use, function(v) any(is.na(bv[[v]])), logical(1))]

# age at onset is (up to rounding) age at sampling minus the delay; as a predictor it only makes the model singular,
# so I leave it out of the predictor matrix and, where missing, fill it passively from the other two
age_passive <- FALSE
if (all(c("age_samp", "age_onset", "delay") %in% use)) {
  dd <- bv$age_samp - bv$delay / 12 - bv$age_onset
  if (sum(!is.na(dd)) >= 10 && max(abs(dd), na.rm = TRUE) < 0.05) {
    age_passive <- TRUE
    say("age_onset = age_samp - delay / 12 within 0.05 years in every participant: not used as a predictor",
        if ("age_onset" %in% to_impute) "; its missing values are filled passively from age_samp and delay" else "")
    role$role[role$variable == "age_onset"] <- paste(role$role[role$variable == "age_onset"], "(derived: age_samp - delay / 12; not a predictor)")
  }
}

# ALSFRS-R total is (up to rounding) 48 - slope x delay: imputing both makes the model near-singular and left values
# missing on the Oxford data. I impute slope and derive the total from it (passive), and do not use the total as a predictor.
alsfrs_passive <- FALSE
if (all(c("alsfrs", "slope", "delay") %in% use)) {
  dd <- 48 - bv$slope * bv$delay - bv$alsfrs
  if (sum(!is.na(dd)) >= 10 && mean(abs(dd) < 1, na.rm = TRUE) > 0.8) {
    alsfrs_passive <- TRUE
    say("alsfrs = 48 - slope x delay within 1 point for ", round(100 * mean(abs(dd) < 1, na.rm = TRUE)), "% of participants: ",
        "not used as a predictor; its missing values are derived from the imputed slope (passive imputation)")
    role$role[role$variable == "alsfrs"] <- paste(role$role[role$variable == "alsfrs"], "(derived: 48 - slope x delay; not a predictor)")
  }
}

write_agg(role, file.path(od, "missing_before.csv"), count_cols = "n_missing")
d0 <- bv[, use, drop = FALSE]
if ("centre" %in% use) d0$centre <- factor(d0$centre)

# ── 3 run mice, once per variant ────────────────────────────────────────────────────────────────────────────────────
keep_cols <- c(setdiff(names(base), proteins), intersect(KEY_PROTEINS, names(base)))
keep_cols <- unique(c(keep_cols, intersect(NFL, names(base))))
obs_imp <- list()
trace <- list()
# variants: IMPUTED_VARIANTS, each variant without the outcome followed by its protein-free twin (clin_<variant>)
#   fvc_no_outcome: only participants WITH an observed ALSFRS-R slope; FVC (and the few missing onset sites) imputed;
#                   slope / ALSFRS-R never imputed (decision 2026-10-17)
#   no_outcome:     all participants; FVC and slope / ALSFRS-R imputed
# decision 2026-10-17 (later): one imputation per version, clinical variables only; proteins / NfL are never in the
# imputation model and every analysis model uses the same imputed data (no protein-free twins any more)
RUN_VARIANTS <- unlist(lapply(IMPUTED_VARIANTS, function(v) c(v, if (v %in% c("fvc_no_outcome", "no_outcome")) prot_twin(v))))
# prot_<variant>: the same version WITH the proteins / NfL in the imputation model; used only by 08 (bracketing check)
PROT_COLS <- intersect(c(KEY_PROTEINS, NFL), use)
for (variant in RUN_VARIANTS) {
  t0 <- Sys.time()
  parent <- sub("^prot_", "", variant)
  clin_only <- !startsWith(variant, "prot_")   # proteins / NfL only in the prot_ twins (08's bracketing check)
  rows <- if (parent == "fvc_no_outcome") which(!is.na(bv$slope)) else seq_len(nrow(bv))
  bvv <- bv[rows, , drop = FALSE]
  d <- d0[rows, , drop = FALSE]
  tiv <- to_impute[vapply(to_impute, function(v) any(is.na(bvv[[v]])), logical(1))]
  if (parent == "fvc_no_outcome") tiv <- setdiff(tiv, c("slope", "alsfrs"))   # never imputed in this version
  if (clin_only) {
    # clinical-only: no protein or NfL in the imputation model; they are copied unchanged into the frames
    d <- d[, setdiff(names(d), PROT_COLS), drop = FALSE]
    tiv <- setdiff(tiv, PROT_COLS)
  }
  if (variant == "with_outcome") {
    d$event <- bvv$event
    # Nelson-Aalen cumulative hazard at each participant's own time. Computed directly: mice::nelsonaalen() matches times
    # by exact equality and returned NA for participants whose time (derived from ages) differed in the last digits, which
    # left their row unimputable (found on the Oxford data, 2026-10-17).
    sf_na <- survival::survfit(survival::Surv(bvv$time_samp, bvv$event) ~ 1)
    d$na_hazard <- stats::stepfun(sf_na$time, c(0, sf_na$cumhaz))(bvv$time_samp)
    if (anyNA(d$na_hazard)) stop("Nelson-Aalen hazard is missing for ", sum(is.na(d$na_hazard)), " participants", call. = FALSE)
  }
  meth <- mice::make.method(d, defaultMethod = c("pmm", "pmm", "pmm", "pmm"))
  meth[] <- ""
  meth[tiv] <- "pmm"
  pred <- mice::make.predictorMatrix(d)
  if (age_passive) {
    pred[, "age_onset"] <- 0
    if ("age_onset" %in% tiv) meth["age_onset"] <- "~ I(age_samp - delay / 12)"
  }
  if (alsfrs_passive) {
    pred[, "alsfrs"] <- 0
    if ("alsfrs" %in% tiv) meth["alsfrs"] <- "~ I(pmin(48, pmax(0, 48 - slope * delay)))"
  }
  say("")
  say(sprintf("-- variant %s: %d variables in the imputation model (%d imputed)%s%s", variant, ncol(d), length(tiv),
              if (variant == "with_outcome") "; outcome predictors: event + Nelson-Aalen cumulative hazard of time_samp" else
                if (clin_only) "; no outcome information, no proteins / NfL" else "; no outcome information",
              sprintf("; %d participants%s", nrow(bvv), if (parent == "fvc_no_outcome") " (only those with ALSFRS-R observed; slope / ALSFRS-R not imputed)" else "")))
  if (length(tiv)) {
    # remove.collinear = FALSE: a variable that is nearly collinear with another is still
    # imputed; mice then drops collinear predictors step by step instead (these show up as logged events)
    imp <- mice::mice(d, m = args$m, maxit = args$maxit, method = meth, predictorMatrix = pred, seed = args$imp_seed,
                      printFlag = FALSE, remove.collinear = FALSE)
    le <- imp$loggedEvents
  } else {
    imp <- NULL
    le <- NULL
    say("nothing missing: every imputation is the observed data")
  }
  nle <- if (is.null(le)) 0 else nrow(le)
  say(sprintf("mice finished in %.1f s; logged events: %d", as.numeric(difftime(Sys.time(), t0, units = "secs")), nle))
  if (nle) {
    for (j in seq_len(min(nle, 20))) say(sprintf("  it %s im %s dep %s meth %s removed: %s", le$it[j], le$im[j], le$dep[j], le$meth[j], le$out[j]))
    if (nle > 20) say(sprintf("  ... %d more in logged_events_%s.csv", nle - 20, variant))
    write_agg(le, file.path(od, sprintf("logged_events_%s.csv", variant)), count_cols = character())
  } else write_agg(data.frame(it = integer(), im = integer(), dep = character(), meth = character(), out = character()),
                   file.path(od, sprintf("logged_events_%s.csv", variant)), count_cols = character())

  # safety pass: a value mice left missing (e.g. a near-singular pmm step) is filled by a second, single mice run on that
  # completed dataset, where only those cells are missing (collinear predictors removed). Counted in the log.
  completed <- if (is.null(imp)) NULL else lapply(seq_len(args$m), function(i) mice::complete(imp, i))
  refilled <- 0
  if (!is.null(completed)) for (i in seq_len(args$m)) {
    ci <- completed[[i]]
    miss_v <- tiv[vapply(tiv, function(v) any(is.na(ci[[v]])), logical(1))]
    if (!length(miss_v)) next
    refilled <- refilled + sum(is.na(ci[, miss_v, drop = FALSE]))
    m2 <- mice::make.method(ci); m2[] <- ""; m2[miss_v] <- "pmm"
    p2 <- mice::make.predictorMatrix(ci)
    if (age_passive) p2[, "age_onset"] <- 0
    if (alsfrs_passive) p2[, "alsfrs"] <- 0
    fix <- mice::mice(ci, m = 1, maxit = 1, method = m2, predictorMatrix = p2, seed = args$imp_seed + i, printFlag = FALSE)
    completed[[i]] <- mice::complete(fix, 1)
    if (alsfrs_passive && "alsfrs" %in% tiv) {
      na_a <- is.na(bvv$alsfrs)
      completed[[i]]$alsfrs[na_a] <- pmin(48, pmax(0, 48 - completed[[i]]$slope[na_a] * completed[[i]]$delay[na_a]))
    }
  }
  if (refilled) say("safety pass: ", refilled, " values that mice had left missing were filled by a second pass (over ", args$m, " imputations)")

  # write the completed baseline frames (and remove stale imputations from an earlier run with a larger m)
  idir <- imputed_dir(args, variant)
  dir.create(idir, recursive = TRUE, showWarnings = FALSE)
  old <- list.files(idir, pattern = "^imp_[0-9]+\\.rds$", full.names = TRUE)
  if (length(old)) file.remove(old)
  for (i in seq_len(args$m)) {
    out <- bvv[, keep_cols, drop = FALSE]
    if (!is.null(imp)) {
      ci <- completed[[i]]
      for (v in tiv) out[[v]] <- if (is.factor(ci[[v]])) as.character(ci[[v]]) else ci[[v]]
    }
    for (v in names(dup_of)) out[[v]] <- out[[dup_of[[v]]]]
    attr(out, "variant") <- variant
    attr(out, "imputation") <- i
    saveRDS(out, file.path(idir, sprintf("imp_%d.rds", i)))
  }
  left <- if (is.null(completed)) 0 else sum(vapply(completed, function(ci) sum(is.na(ci[, tiv, drop = FALSE])), numeric(1)))
  if (left) say("WARNING: ", left, " values still missing after imputation and the safety pass (see the logged events)")
  manifest <- list(
    script = "03_impute.R", cohort = args$cohort, variant = variant, created = format(Sys.time(), "%Y-%m-%d %H:%M:%S"),
    data_file = basename(args$data), m = args$m, maxit = args$maxit, seed = args$imp_seed, method = "pmm",
    quick = isTRUE(args$quick), n_participants = nrow(bvv), n_events = sum(bvv$event == 1),
    subset = if (parent == "fvc_no_outcome") "participants with ALSFRS-R slope observed" else "all participants with a usable outcome", n_removed_outcome = sum(!ok_out),
    outcome_in_model = if (variant == "with_outcome") c("event", "nelson_aalen(time_samp, event)") else character(),
    proteins_in_model = if (clin_only) character() else intersect(PROT_COLS, names(d)),
    imputed = tiv, copied = as.list(dup_of), predictors = names(d), dropped = role$variable[startsWith(role$role, "dropped")],
    not_imputed_carried = setdiff(keep_cols, c(tiv, "id")), columns = keep_cols,
    logged_events = nle, values_left_missing = left,
    R = paste(R.version$major, R.version$minor, sep = "."), mice = as.character(utils::packageVersion("mice")))
  jsonlite::write_json(manifest, file.path(idir, "manifest.json"), auto_unbox = TRUE, pretty = TRUE)
  say(sprintf("wrote %d completed frames (%d participants x %d columns) to %s", args$m, nrow(bvv), length(keep_cols), idir))

  # observed vs imputed
  if (!is.null(imp)) {
    for (v in tiv) {
      xo <- bvv[[v]][!is.na(bvv[[v]])]
      iv <- imp$imp[[v]]
      if (is.factor(d[[v]])) {
        lv <- levels(d[[v]])[1]
        xo <- as.numeric(xo == lv)
        xi <- as.numeric(unlist(lapply(iv, as.character)) == lv)
        lab <- paste0(v, " = ", lv, " (share)")
      } else {
        xi <- unlist(iv)
        lab <- v
      }
      no <- length(xo)
      nm <- nrow(iv)
      obs_imp[[length(obs_imp) + 1]] <- data.frame(
        variant = variant, variable = lab, n_observed = no, n_imputed = nm,
        mean_observed = if (no >= 5) signif(mean(xo), 4) else NA, sd_observed = if (no >= 5) signif(stats::sd(xo), 4) else NA,
        mean_imputed = if (nm >= 5) signif(mean(xi), 4) else NA, sd_imputed = if (nm >= 5) signif(stats::sd(xi), 4) else NA,
        stringsAsFactors = FALSE)
    }
    if (args$maxit >= 1) {
      cm <- imp$chainMean
      cv <- imp$chainVar
      for (v in intersect(tiv, dimnames(cm)[[1]])) {
        if (is.factor(d[[v]])) next
        for (ch in seq_len(dim(cm)[3])) {
          trace[[length(trace) + 1]] <- data.frame(variant = variant, variable = v, chain = ch, iteration = seq_len(dim(cm)[2]),
                                                   stat = "mean", value = cm[v, , ch])
          trace[[length(trace) + 1]] <- data.frame(variant = variant, variable = v, chain = ch, iteration = seq_len(dim(cm)[2]),
                                                   stat = "SD", value = sqrt(cv[v, , ch]))
        }
      }
    }
  }
}

# ── 4 diagnostics ───────────────────────────────────────────────────────────────────────────────────────────────────
if (length(obs_imp)) {
  oi <- do.call(rbind, obs_imp)
  write_agg(oi, file.path(od, "observed_vs_imputed.csv"), count_cols = c("n_observed", "n_imputed"))
  say("")
  say("observed vs imputed (mean / SD, imputed values pooled over the m imputations):")
  for (j in seq_len(nrow(oi)))
    say(sprintf("  %-12s %-28s observed %s / %s   imputed %s / %s", oi$variant[j], oi$variable[j], oi$mean_observed[j],
                oi$sd_observed[j], oi$mean_imputed[j], oi$sd_imputed[j]))
}
if (length(trace)) {
  tr <- do.call(rbind, trace)
  chain_cols <- grDevices::colorRampPalette(c(PAL$low, PAL$mid, PAL$high))(args$m)
  for (variant in unique(tr$variant)) {
    tv <- tr[tr$variant == variant & is.finite(tr$value), ]   # the SD of a single imputed value is undefined
    tv$panel <- factor(paste(tv$variable, tv$stat), levels = unique(paste(rep(unique(tv$variable), each = 2), c("mean", "SD"))))
    ncol_f <- 4
    nrow_f <- ceiling(nlevels(tv$panel) / ncol_f)
    p <- ggplot(tv, aes(iteration, value, group = factor(chain), colour = factor(chain))) +
      geom_line(linewidth = 0.4) +
      facet_wrap(~panel, scales = "free_y", ncol = ncol_f) +
      scale_colour_manual(values = chain_cols, name = "Imputation") +
      scale_x_continuous(breaks = scales::breaks_pretty(n = 4)) +
      labs(x = "Iteration", y = NULL,
           title = sprintf("Convergence of the imputation chains (%s, m = %d, maxit = %d)", gsub("_", " ", variant), args$m, args$maxit)) +
      theme_paper(8) + theme(legend.position = "bottom") + guides(colour = guide_legend(nrow = 1))
    save_plot(p, file.path(od, paste0("trace_", variant)), width = 7.5, height = 1.35 * nrow_f + 1.2)
  }
}

say("")
say(sprintf("03_impute finished in %.1f s", as.numeric(difftime(Sys.time(), t_start, units = "secs"))))
write_log(file.path(od, "report.txt"))
