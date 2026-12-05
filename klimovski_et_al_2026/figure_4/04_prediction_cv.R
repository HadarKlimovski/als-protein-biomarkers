# find this folder: Rscript (--file), RStudio "Source" (source() keeps the path), RStudio editor, else the working directory
source(file.path((function() { a <- commandArgs(FALSE); f <- sub("^--file=", "", a[grepl("^--file=", a)]); if (length(f)) return(dirname(normalizePath(f[1]))); for (i in rev(seq_len(sys.nframe()))) { o <- sys.frame(i)$ofile; if (!is.null(o)) return(dirname(normalizePath(o))) }; if (requireNamespace("rstudioapi", quietly = TRUE) && rstudioapi::isAvailable()) { p <- rstudioapi::getSourceEditorContext()$path; if (nzchar(p)) return(dirname(normalizePath(p))) }; getwd() })(), "..", "R_helpers", "R", "common.R"))
source(file.path(ROOT, "R", "engine.R"))
# 04_prediction_cv.R
# ==================
# What I do
#   I cross-validate the spline survival model (R/engine.R) with the clinical covariates alone and with the clinical
#   covariates plus GSN, IGFBP2, MEGF10 and NfL, in every combination below, with a train-only shuffle null for every
#   configuration that adds proteins. This is the core prediction result of the paper.
#
#   The grid. Every cell is one (anchor, slope, data, transform, model) combination; within a cell every configuration
#   uses the same folds.
#     anchor     sampling (time_samp) or onset (time_onset); the model is trained AND evaluated on that time scale
#     slope      with or without ALSFRS-R slope in the clinical set. Clinical set (decision 2026-10-16):
#                complete and common cells use clin_vars(args) = age_samp, sex_female, bulbar, delay, slope; the
#                imputed cells use clin_vars(args, imputed = TRUE) = the same + fvc + c9. "without" drops slope from
#                whichever set applies. The set used is in the column clin of every output table.
#     data       the data versions of --versions (settings.R), in that order; common follows complete when the extra is on
#                complete   complete cases for the clinical set + the configuration's proteins (n differs by config)
#                common     every configuration on the same people: complete for the clinical set + GSN + IGFBP2 +
#                           MEGF10 (+ NfL where the cohort has it)
#                imp_<variant>  the imputations written by 03_impute.R (decision 2026-10-17); CV on each imputation with
#                           the same folds, per-seed metrics pooled with pool_metrics_mi, OOF averaged over imputations:
#                  imp_fvc_no_outcome  only the participants with an observed ALSFRS-R slope (fewer people); FVC imputed,
#                           slope never imputed
#                  imp_no_outcome      all participants; FVC and slope imputed
#                  imp_with_outcome    sensitivity only (if selected): the outcome was in the imputation model, which is
#                           optimistic for prediction (labelled so in the report and tables; not in the figures)
#                Each model is imputed only with what it uses: for every variant without the outcome, the configurations
#                without proteins / NfL (clinical, which is also the reference for the gains) are fitted on the
#                protein-free twin clin_<variant> (same participants, no protein, NfL or outcome in the imputation
#                model) and the configurations with proteins on <variant> itself (imputed_variant_for() in R/common.R).
#                Imputation i of the twin is paired with imputation i of the parent, so gains stay paired by participant,
#                repeat and imputation (same folds, keyed by ID). If a twin is missing, or differs from its parent in m,
#                participants or outcome, I stop and ask for 03_impute.R to be re-run.
#                Labels in the report, tables and figures come from VARIANT_LABEL (R/common.R).
#     transform  raw, or fp = the ENCALS fractional-polynomial transforms (fp_age of age_samp, fp_delay of delay,
#                fp_slope of slope, and fp_fvc of fvc in the imputed cells; sex, bulbar and c9 untransformed), as in
#                tel/09_clinical_transform_variants.py. A value outside the domain of its transform (delay <= 0,
#                slope <= -0.1, age <= 0, fvc <= 0) is set missing (counted).
#     model      main (MODEL_SPECS$main: hazard scale, 1 internal knot, lifelines knots, ridge 0.01, the model behind
#                the manuscript's numbers) everywhere; odds (proportional odds, 2 knots) only for the main cell
#                (complete, raw, with slope, both anchors) as a sensitivity analysis. --model odds swaps the two.
#   Configurations: clinical; + GSN; + IGFBP2; + MEGF10; + GSN + IGFBP2; + GSN + MEGF10; + IGFBP2 + MEGF10;
#   + GSN + IGFBP2 + MEGF10; + NfL; + GSN + IGFBP2 + NfL (the NfL ones only where nfl_olink exists, i.e. Oxford).
#
#   Folds. I draw one fold matrix (--repeats x --folds, seed --seed) over all participants with a known outcome, sorted
#   by ID, and every analysis set uses the rows of that matrix for its own participants. A participant is therefore in
#   the same fold in every cell, configuration and imputation; the folds of a smaller set are the same random
#   partition restricted to it (fold sizes vary a little).
#   Shuffle null: for every non-clinical configuration, --shuffles runs in which the configuration's protein columns
#   are permuted jointly within each training fold only (cv_spline). Shuffle p per metric = (shuffles at least as good
#   as the real mean + 1) / (shuffles + 1) (shuffle_p); for CalSlope and CITL "as good" means as close to the target
#   (1 and 0). With imputed data each shuffle is run on every imputation and the shuffle value is the mean over
#   imputations, compared with the pooled real value.
#   Metrics (per seed = per repeat, computed once on the pooled out-of-fold predictions of that repeat, as in the Tel
#   Aviv pipeline): everything fold_metrics returns (C, AUC_12/24, Brier_12/24, IBS 6-36 months, CalSlope,
#   CalSlope_cox, CITL_12/24, MAE), plus AUC, Brier and CITL at the other HORIZONS (6, 18, 30, 36), which I compute
#   the same way from the per-repeat out-of-fold predictions (no shuffle p for those). Gain vs clinical per seed,
#   paired: config minus clinical on the same participants and the same folds. In the complete-case cells a config
#   usually has fewer participants than the clinical model, so its reference is an extra clinical-only run on the
#   config's own participants (gain_ref = "clinical_same_participants").
#
# Reviewer points
#   Reviewer 2 (added value of the proteins over clinical predictors under proper validation, missing data, shuffle
#   null, model choice) and reviewer 4 (time origin: sampling vs onset; ALSFRS-R slope; ENCALS-style transforms;
#   calibration as well as discrimination; NfL as the comparator).
#
# Usage
#   Rscript 04_prediction_cv.R --data <file> [--cohort oxford] [--outdir results] [--private private] [--jobs 4]
#                              [--folds 20] [--repeats 5] [--shuffles 100] [--mi-shuffles 100] [--seed 2026]
#                              [--anchors sampling,onset] [--model main] [--clin age_samp,...] [--skip-imputed] [--quick]
#   --quick: 2 repeats x 5 folds, 5 shuffles (a plumbing test, not for analysis); m is whatever 03_impute.R wrote.
#   --mi-shuffles: shuffles per imputation in the imputed cells (default = --shuffles). The imputed cells are ~90% of
#                  the run time, so this is the knob if the full run is too slow.
#   --skip-imputed: complete-case and common-sample cells only.
#   Run 03_impute.R first: if an imputed version selected in --versions (or its clin_ twin) is missing or does not match
#   this data file, I stop and say so (re-run 03, or drop the version from --versions, or use --skip-imputed).
#
# Outputs, aggregate (results/<cohort>/04_prediction_cv/; counts 1-4 written as "<5")
#   Every table starts with the cell keys anchor, slope, data, transform, model, clin (the clinical covariates) and
#   data_label (complete case, common sample, or VARIANT_LABEL of the imputed version).
#   per_seed_metrics.csv   tidy long: cell keys, config, imp (0 = not imputed), rep, n,
#                          events, metric, value (every cell, configuration and imputation; the real runs)
#   per_seed_gains.csv     the same for gain = config - clinical reference (paired by rep and imputation)
#   summary.csv            one row per cell x config x metric: n, events, n_imp, mean, sd_seed (SD over seeds; MI: mean
#                          over imputations of the SD over seeds), sd_between_imp, shuffle_n, shuffle_mean,
#                          shuffle_q025, shuffle_q975, shuffle_p, gain_ref, gain_mean, gain_sd_seed,
#                          gain_sd_between_imp, gain_frac_better (share of seeds x imputations where the config beat
#                          its reference; CalSlope / CITL: closer to the target)
#   n_events.csv           per cell x config: participants with a usable outcome, n, events, excluded for missing
#                          values, excluded by the fp domain, imputations, fits, failed fits, metric failures, seconds
#   failures.csv           failed fits and metric computations, counted per cell x config x run x stage x message
#   shuffle_null.csv       the shuffle distributions (per shuffle, mean over seeds and imputations) for the complete
#                          and common cells with raw covariates and the main model
#   fig_main_<anchor>      per-seed C, AUC(24), IBS and MAE, clinical vs protein configs, complete case and the two
#                          imputations without the outcome (imp_fvc_no_outcome, imp_no_outcome; dots = repeats, mean
#                          over imputations), raw, with slope, main model; grey band = 2.5-97.5% of the shuffle null
#   fig_gain_<anchor>      gain in C, AUC(24) and IBS vs clinical (mean +- SD over seeds) for the same three data
#                          versions across transform x slope, plus the odds-model sensitivity (complete case).
#                          The common sample and imp_with_outcome are in the tables only.
#   fig_calibration_24     observed (Kaplan-Meier) vs predicted 24-month mortality by fifths of out-of-fold risk, and
#                          CalSlope / CITL(24) per configuration (complete case, raw, with slope, main model)
#   report.txt             the log, including run time
# Outputs, patient level (private/<cohort>/04_prediction_cv/; never sent)
#   oof_<anchor>_<data>.rds   for every data version run (complete, common, imp_<variant>); raw covariates, with
#                          slope, main model. A data.frame, one row per participant with a usable outcome on that
#                          anchor: id, time (months on the anchor's scale), event, then for every configuration tag
#                          (clinical, GSN, IGFBP2, MEGF10, GSN_IGFBP2, GSN_MEGF10, IGFBP2_MEGF10, GSN_IGFBP2_MEGF10,
#                          NFL, GSN_IGFBP2_NFL; NfL only where available):
#                            lp_<tag>        out-of-fold linear predictor (higher = higher risk), mean over repeats
#                                            (and over imputations for imp_*); NA when not in that config's set
#                            S_<h>_<tag>     out-of-fold predicted survival at h months, h in HORIZONS, same averaging
#                          attributes: anchor, data, transform, slope, model, clin (covariates), configs (tag ->
#                          proteins), repeats, folds, seed, m (imputations; 0 for complete/common), created.
#
# Settings: 5 repeats x 20 folds, 100 shuffles, seed 2026, per-seed metrics on pooled OOF predictions, IBS 6-36 months,
# HORIZONS 6-36 months. Run time with --quick and 8 workers (m = 10): 0.6 min on the Oxford-like file (381), 0.4 min on Tel Aviv. With m = 10 and 4
# workers expect roughly 1-1.5 hours, almost all of it the shuffle nulls of the imputed cells.

suppressPackageStartupMessages({
  library(ggplot2)
  library(patchwork)
})

args <- parse_args(c(STD_ARGS, list(folds = 20, repeats = 5, shuffles = 100, mi_shuffles = -1, shuffle_cells = "main")),
                   flags = c("quick", "skip_imputed"))
if (isTRUE(args$quick)) { args$repeats <- 2; args$folds <- 5; args$shuffles <- 5 }
MI_SHUFFLES <- if (args$mi_shuffles < 0) args$shuffles else args$mi_shuffles
t_start <- Sys.time()
res <- load_cohort(args)
od <- out_dir(args, "04_prediction_cv")
pdir <- priv_dir(args, "04_prediction_cv")
engine_plan(args$jobs)

say("")
say("== 04_prediction_cv: cross-validated spline model, clinical vs clinical + proteins ==")
base <- res$base
CLINV <- clin_vars(args)                       # complete-case and common-sample cells
CLINV_MI <- clin_vars(args, imputed = TRUE)    # imputed cells
miss_clin <- setdiff(CLINV, names(base))
if (length(miss_clin)) stop("clinical covariates not in the data: ", paste(miss_clin, collapse = ", "), call. = FALSE)
MAIN_MODEL <- if (!is.null(args$model) && nzchar(args$model)) args$model else "main"
invisible(model_spec(args))
SENS_MODEL <- setdiff(names(MODEL_SPECS), MAIN_MODEL)[1]
say(sprintf("cohort %s; clinical set: %s (complete case, common sample); %s (imputed); %d repeats x %d folds, seed %d; %d shuffles (%d per imputation in the imputed cells)%s",
            args$cohort, paste(CLINV, collapse = ", "), paste(CLINV_MI, collapse = ", "), args$repeats, args$folds, args$seed, args$shuffles, MI_SHUFFLES,
            if (isTRUE(args$quick)) " (--quick)" else ""))
for (mn in c(MAIN_MODEL, SENS_MODEL)) {
  s <- MODEL_SPECS[[mn]]
  say(sprintf("model %-5s scale %s, %d internal knot(s), knot rule %s, penalizer %g%s", mn, s$scale, s$k, s$knot_rule,
              s$penalizer, if (mn == MAIN_MODEL) " (every cell)" else " (sensitivity: complete case, raw, with slope)"))
}

# ── configurations ──────────────────────────────────────────────────────────────────────────────────────────────────
# every subset of GSN, IGFBP2, MEGF10 (8, incl. none), without and with NfL: 16 configurations
.psub <- list(character(), "GSN", "IGFBP2", "MEGF10", c("GSN", "IGFBP2"), c("GSN", "MEGF10"), c("IGFBP2", "MEGF10"),
              c("GSN", "IGFBP2", "MEGF10"))
CONFIG_DEF <- c(lapply(.psub, identity), lapply(.psub, function(p) c(p, NFL)))
names(CONFIG_DEF) <- c(vapply(.psub, function(p) if (length(p)) paste(p, collapse = "_") else "clinical", ""),
                       vapply(.psub, function(p) paste(c(p, "NFL"), collapse = "_"), ""))
cfg_label <- function(cfg) {
  p <- CONFIG_DEF[[cfg]]
  if (!length(p)) return("Clinical")
  paste("+", paste(ifelse(p == NFL, "NfL", p), collapse = " + "))
}
has_col <- function(v) v %in% names(base) && sum(!is.na(base[[v]])) >= 20
for (v in c(KEY_PROTEINS, NFL)) if (!has_col(v))
  say(if (v == NFL) "NfL (nfl_olink) not available in this cohort: the NfL configurations are skipped" else
    paste0(v, " not available (fewer than 20 values): configurations with it are skipped"))
avail <- vapply(CONFIG_DEF, function(p) all(vapply(p, has_col, logical(1))), logical(1))
CONFIGS <- names(CONFIG_DEF)[avail]
PROT_ALL <- unique(unlist(CONFIG_DEF[CONFIGS]))
HAS_NFL <- NFL %in% PROT_ALL
OOF_CONFIGS <- CONFIGS
say("configurations: ", paste(vapply(CONFIGS, cfg_label, ""), collapse = "; "))

# metric columns: the engine's plus AUC / Brier / CITL at the other horizons
EXTRA_H <- setdiff(HORIZONS, c(12, 24))
ALLM <- c("C", paste0("AUC_", HORIZONS), paste0("Brier_", HORIZONS), "IBS", "CalSlope", "CalSlope_cox",
          paste0("CITL_", HORIZONS), "MAE")
mdir <- function(m) {
  if (m %in% names(HIGHER_BETTER)) return(HIGHER_BETTER[[m]])
  if (startsWith(m, "AUC_")) TRUE else if (startsWith(m, "Brier_")) FALSE else NA
}
TARGET <- function(m) if (startsWith(m, "CalSlope")) 1 else if (startsWith(m, "CITL")) 0 else NA_real_
# "better" for one metric: higher / lower, or closer to the target
better <- function(m, x, ref) {
  hb <- mdir(m)
  if (is.na(hb)) abs(x - TARGET(m)) < abs(ref - TARGET(m)) else if (hb) x > ref else x < ref
}
# shuffle p in the metric's direction (target metrics: distance to the target, smaller is better)
shuffle_p_m <- function(m, real, shuf) {
  hb <- mdir(m)
  if (is.na(hb)) shuffle_p(abs(real - TARGET(m)), abs(shuf - TARGET(m)), higher_better = FALSE) else shuffle_p(real, shuf, hb)
}

# ── folds keyed by participant ID ───────────────────────────────────────────────────────────────────────────────────
ids_all <- sort(unique(base$id[!is.na(base$event)]))
MASTER <- make_folds(length(ids_all), args$folds, args$repeats, args$seed)
rownames(MASTER) <- ids_all
fold_for <- function(ids) {
  M <- MASTER[match(ids, rownames(MASTER)), , drop = FALSE]
  if (anyNA(M)) stop("participants without a fold (IDs not in the baseline frame)", call. = FALSE)
  M <- unname(M)
  storage.mode(M) <- "integer"
  M
}
say(sprintf("fold matrix over %d participants with a known outcome (sorted by ID); every analysis set uses its own rows",
            length(ids_all)))

# ── transforms and analysis sets ────────────────────────────────────────────────────────────────────────────────────
usable <- function(df, tc) df[!is.na(df$event) & !is.na(df[[tc]]) & df[[tc]] > 0, , drop = FALSE]
apply_transform <- function(df, transform, clin) {
  if (transform == "raw") return(df)
  dom <- list(age_samp = list(f = fp_age, ok = function(x) x > 0), age_onset = list(f = fp_age, ok = function(x) x > 0), delay = list(f = fp_delay, ok = function(x) x > 0),
              slope = list(f = fp_slope, ok = function(x) x > -0.1), fvc = list(f = fp_fvc, ok = function(x) x > 0))
  for (v in intersect(names(dom), clin)) {
    x <- df[[v]]
    bad <- !is.na(x) & !dom[[v]]$ok(x)
    x[bad] <- NA
    df[[v]] <- dom[[v]]$f(x)
  }
  df
}

# imputations: every imputed version selected in --versions, plus the protein-free twin of each version without the
# outcome. IMPS is keyed by variant name (parent and twin, e.g. "fvc_no_outcome" and "clin_fvc_no_outcome").
IMPS <- list()
redo03 <- "Re-run 03_impute.R with this data file (it writes every variant and its clin_ twin together), drop the version from --versions, or run 04 with --skip-imputed."
OUTC <- c("id", "time_samp", "time_onset", "event")
if (isTRUE(args$skip_imputed)) {
  say("--skip-imputed: the imputed cells are not run")
} else for (v in IMPUTED_VARIANTS) {
  x <- tryCatch(load_imputed(args, v), error = function(e) e)
  if (inherits(x, "error")) stop("imp_", v, " is selected in --versions but its imputations are missing (", conditionMessage(x), "). ", redo03, call. = FALSE)
  if (length(setdiff(unique(unlist(lapply(x, `[[`, "id"))), base$id)))
    stop("imputed data (", v, ") has IDs that are not in the baseline frame (written from another data file?). ", redo03, call. = FALSE)
  mc <- setdiff(c(OUTC, CLINV_MI, PROT_ALL), names(x[[1]]))
  if (length(mc)) stop("imputed data (", v, ") lacks columns (", paste(mc, collapse = ", "), "). ", redo03, call. = FALSE)
  IMPS[[v]] <- x
  tw <- imputed_variant_for(v, has_proteins = FALSE)
  if (tw != v) {
    y <- tryCatch(load_imputed(args, tw), error = function(e) e)
    if (inherits(y, "error"))
      stop("the imp_", v, " cells need the protein-free twin '", tw, "' for the configurations without proteins, but it is ",
           "not in ", imputed_dir(args, tw), ". ", redo03, call. = FALSE)
    mc <- setdiff(c(OUTC, CLINV_MI), names(y[[1]]))
    if (length(mc)) stop("'", tw, "' imputations lack columns (", paste(mc, collapse = ", "), "). ", redo03, call. = FALSE)
    same <- length(y) == length(x) && all(vapply(seq_along(x), function(i)
      nrow(y[[i]]) == nrow(x[[i]]) && identical(as.character(y[[i]]$id), as.character(x[[i]]$id)) &&
        identical(y[[i]]$event, x[[i]]$event) && isTRUE(all.equal(y[[i]]$time_samp, x[[i]]$time_samp)) &&
        isTRUE(all.equal(y[[i]]$time_onset, x[[i]]$time_onset)), logical(1)))
    if (!same)
      stop("'", tw, "' and '", v, "' imputations are misaligned (m ", length(y), " vs ", length(x), ", participants ",
           nrow(y[[1]]), " vs ", nrow(x[[1]]), ", or different IDs / order / outcome: written by different 03 runs?). ",
           redo03, call. = FALSE)
    IMPS[[tw]] <- y
  }
  say(sprintf("imputed data (%s): m = %d, %d participants%s; %s", v, length(x), nrow(x[[1]]),
              if (tw != v) sprintf(", protein-free twin %s aligned (same m, IDs and outcome)", tw) else "", VARIANT_LABEL[[v]]))
}

# ── the cells ───────────────────────────────────────────────────────────────────────────────────────────────────────
ANCHORS <- anchors_sel(args)
SLOPES <- if (!"slope" %in% CLINV) "without" else if (extra_on(args, "noslope")) c("with", "without") else "with"
if (!"slope" %in% CLINV) say("slope is not in the clinical set: only the 'without' cells are run")
# data versions in the order of --versions (settings.R); common right after complete
DATAS <- unlist(lapply(versions_sel(args), function(v)
  if (v == "complete") c("complete", if (extra_on(args, "common")) "common") else if (sub("^imp_", "", v) %in% names(IMPS)) v))
if (!length(DATAS)) stop("nothing to run: --versions selects no data version that is available", call. = FALSE)
say("data versions, in run order: ", paste(DATAS, collapse = ", "))
# labels for the report and figures (imputed versions: VARIANT_LABEL of R/common.R)
cap1 <- function(x) paste0(toupper(substr(x, 1, 1)), substring(x, 2))
DATA_LAB <- c(complete = "Complete case", common = "Common sample",
              setNames(cap1(VARIANT_LABEL[ALL_IMPUTED_VARIANTS]), paste0("imp_", ALL_IMPUTED_VARIANTS)))
cells <- expand.grid(anchor = ANCHORS, slope = SLOPES, data = DATAS, transform = c("raw", "fp"), model = MAIN_MODEL,
                     stringsAsFactors = FALSE)
if (run_complete(args) && extra_on(args, "odds"))
  cells <- rbind(cells, data.frame(anchor = ANCHORS, slope = SLOPES[1], data = "complete", transform = "raw",
                                   model = SENS_MODEL, stringsAsFactors = FALSE))
cells$cell <- with(cells, paste(anchor, slope, data, transform, model, sep = "|"))
clin_for <- function(cl) {
  cs <- if (startsWith(cl$data, "imp_")) CLINV_MI else CLINV
  if (cl$slope == "with") cs else setdiff(cs, "slope")
}
cells$clin <- vapply(seq_len(nrow(cells)), function(i) paste(clin_for(cells[i, ]), collapse = "+"), "")
CELL_KEYS <- c("anchor", "slope", "data", "transform", "model")
is_main_cell <- function(cl) cl$slope == SLOPES[1] && cl$transform == "raw" && cl$model == MAIN_MODEL
say(sprintf("%d cells (anchor x slope x data x transform, main model; plus the %s model in the main complete-case cell)",
            nrow(cells), SENS_MODEL))

MIN_EVENTS <- 10
counts <- list()
build_jobs <- function(cl) {
  tc <- time_col_for(cl$anchor)
  clin <- clin_for(cl)
  spec <- MODEL_SPECS[[cl$model]]
  keep_oof <- is_main_cell(cl)
  jobs <- list()
  mk <- function(d, cfg, imp, role, nshuf, prots = CONFIG_DEF[[cfg]]) {
    feats <- c(clin, prots)
    d <- d[, unique(c("id", tc, "event", feats)), drop = FALSE]
    rownames(d) <- NULL
    list(cell = cl$cell, config = cfg, imp = imp, role = role, df = d, feats = feats, prots = prots, time_col = tc,
         foldmat = fold_for(d$id), n_shuffles = if (length(prots)) nshuf else 0, spec = spec, seed = args$seed,
         horizons = HORIZONS, keep_oof = keep_oof && role == "main")
  }
  cnt <- function(cfg, imp, n_use, d, n_cc_raw) {
    counts[[length(counts) + 1]] <<- data.frame(cell = cl$cell, config = cfg, imp = imp, n_usable = n_use, n = nrow(d),
                                                events = sum(d$event), n_excluded_missing = n_use - n_cc_raw,
                                                n_excluded_fp_domain = n_cc_raw - nrow(d), stringsAsFactors = FALSE)
  }
  small <- function(d) sum(d$event) < MIN_EVENTS || nrow(d) < 2 * args$folds
  if (cl$data %in% c("complete", "common")) {
    bu <- usable(base, tc)
    bt <- apply_transform(bu, cl$transform, clin)
    if (cl$data == "common") {
      d_raw <- complete_frame(bu, c(clin, PROT_ALL), tc)
      d <- complete_frame(bt, c(clin, PROT_ALL), tc)
    }
    clin_ids <- complete_frame(bt, clin, tc)$id
    for (cfg in CONFIGS) {
      if (cl$data == "complete") {
        d_raw <- complete_frame(bu, c(clin, CONFIG_DEF[[cfg]]), tc)
        d <- complete_frame(bt, c(clin, CONFIG_DEF[[cfg]]), tc)
      }
      cnt(cfg, 0L, nrow(bu), d, nrow(d_raw))
      if (small(d)) { say(sprintf("  %s %s: too few participants or events (n %d, events %d), skipped", cl$cell, cfg, nrow(d), sum(d$event))); next }
      nshuf <- if (identical(args$shuffle_cells, "all") ||
                   (cl$data == "complete" && cl$transform == "raw" && cl$slope == "with" && cl$model == MAIN_MODEL)) args$shuffles else 0
      jobs[[length(jobs) + 1]] <- mk(d, cfg, 0L, "main", nshuf)
      if (cl$data == "complete" && cfg != "clinical" && !setequal(d$id, clin_ids))
        jobs[[length(jobs) + 1]] <- mk(d, cfg, 0L, "ref", 0, prots = character())
    }
  } else {
    variant <- sub("^imp_", "", cl$data)
    for (i in seq_along(IMPS[[variant]])) {
      bu <- usable(IMPS[[variant]][[i]], tc)
      d_raw <- complete_frame(bu, c(clin, PROT_ALL), tc)
      d <- complete_frame(apply_transform(bu, cl$transform, clin), c(clin, PROT_ALL), tc)
      for (cfg in CONFIGS) {
        dd <- d
        n_use <- nrow(bu); n_raw <- nrow(d_raw)
        src <- imputed_variant_for(variant, has_proteins = length(CONFIG_DEF[[cfg]]) > 0)
        if (src != variant) {
          # model without proteins / NfL: the protein-free twin, imputation i, on the participants of the protein models
          bc <- usable(IMPS[[src]][[i]], tc)
          dd <- complete_frame(apply_transform(bc, cl$transform, clin), clin, tc)
          dd <- dd[dd$id %in% d$id, , drop = FALSE]
          if (!setequal(dd$id, d$id))
            say(sprintf("  WARNING %s imputation %d: the %s frame has %d of the %d participants of the protein models",
                        cl$cell, i, src, sum(d$id %in% dd$id), nrow(d)))
          n_use <- nrow(bc); n_raw <- nrow(complete_frame(bc, clin, tc))
        }
        cnt(cfg, i, n_use, dd, n_raw)
        if (small(dd)) next
        jobs[[length(jobs) + 1]] <- mk(dd, cfg, i, "main", if (identical(args$shuffle_cells, "all")) MI_SHUFFLES else 0)
      }
    }
  }
  jobs
}

# one job = one cv_spline run (executed on a worker; jobs = 1 inside, the parallelism is across jobs)
extra_metrics <- function(cv, hs) {
  t <- cv$oof$time
  e <- cv$oof$event
  R <- ncol(cv$oof_by_rep$lp)
  do.call(rbind, lapply(seq_len(R), function(r) {
    lp <- cv$oof_by_rep$lp[, r]
    v <- !is.na(lp)
    out <- list()
    for (h in hs) {
      S <- cv$oof_by_rep[[paste0("S_", h)]][, r]
      ok <- sum(v) >= 10
      out[[paste0("AUC_", h)]] <- if (ok) auc_uno(t[v], e[v], t[v], e[v], lp[v], h) else NA_real_
      out[[paste0("Brier_", h)]] <- if (ok) brier_ipcw(t[v], e[v], S[v], h) else NA_real_
      out[[paste0("CITL_", h)]] <- if (ok) citl(t[v], e[v], S[v], h) else NA_real_
    }
    as.data.frame(out)
  }))
}
run_job <- function(job) {
  t0 <- proc.time()[["elapsed"]]
  sp <- job$spec
  cv <- tryCatch(cv_spline(job$df, job$feats, job$time_col, folds = job$foldmat, seed = job$seed,
                           shuffle_feats = if (job$n_shuffles > 0) job$prots else NULL, n_shuffles = job$n_shuffles,
                           jobs = 1, horizons = job$horizons, k = sp$k, scale = sp$scale, knot_rule = sp$knot_rule,
                           penalizer = sp$penalizer),
                 error = function(e) e)
  out <- list(cell = job$cell, config = job$config, imp = job$imp, role = job$role, n = nrow(job$df),
              events = sum(job$df$event), n_shuffles = job$n_shuffles)
  if (inherits(cv, "error")) {
    out$error <- conditionMessage(cv)
    out$seconds <- proc.time()[["elapsed"]] - t0
    return(out)
  }
  ex <- extra_metrics(cv, job$horizons)
  chk <- max(abs(c(ex$AUC_24 - cv$per_seed$AUC_24, ex$Brier_24 - cv$per_seed$Brier_24, ex$CITL_24 - cv$per_seed$CITL_24)),
             na.rm = TRUE)
  ps <- cbind(cv$per_seed, ex[, setdiff(names(ex), names(cv$per_seed)), drop = FALSE])
  nfold_rep <- sum(apply(job$foldmat, 2, function(f) length(unique(f))))
  fl <- cv$failures
  out$per_seed <- ps
  out$shuffles <- cv$shuffles
  out$oof <- if (isTRUE(job$keep_oof)) cv$oof else NULL
  out$fail <- if (nrow(fl)) stats::aggregate(list(count = rep(1L, nrow(fl))), fl[, c("run", "stage", "error")], sum) else NULL
  out$n_fits <- nfold_rep * (1 + job$n_shuffles)
  out$n_failed_fits <- sum(fl$stage == "fit")
  out$n_metric_failures <- sum(fl$stage != "fit")
  out$check <- if (is.finite(chk)) chk else NA_real_
  out$seconds <- proc.time()[["elapsed"]] - t0
  out
}

# ── run, batch by anchor x data (progress in the log) ───────────────────────────────────────────────────────────────
RESULTS <- list()
t_cv <- Sys.time()
for (a in ANCHORS) for (dv in DATAS) {
  sel <- which(cells$anchor == a & cells$data == dv)
  jobs <- do.call(c, lapply(sel, function(i) build_jobs(cells[i, ])))
  if (!length(jobs)) next
  ord <- .with_seed(args$seed, sample.int(length(jobs)))     # mixes cheap and expensive jobs across workers
  t0 <- Sys.time()
  rr <- if (args$jobs > 1) future.apply::future_lapply(jobs[ord], run_job, future.seed = TRUE, future.scheduling = 5) else
    lapply(jobs[ord], run_job)
  RESULTS <- c(RESULTS, rr)
  nf <- sum(vapply(rr, function(x) if (is.null(x$n_fits)) 0 else x$n_fits, numeric(1)))
  say(sprintf("  %-8s %-18s %3d cells, %4d CV runs, %8d model fits: %.1f s", a, dv, length(sel), length(jobs), nf,
              as.numeric(difftime(Sys.time(), t0, units = "secs"))))
}
rm(jobs)
say(sprintf("all CV runs: %.1f min", as.numeric(difftime(Sys.time(), t_cv, units = "mins"))))
errs <- Filter(function(x) !is.null(x$error), RESULTS)
if (length(errs)) {
  say("WARNING: ", length(errs), " CV runs failed entirely:")
  for (x in utils::head(errs, 10)) say("  ", x$cell, " ", x$config, " imp ", x$imp, ": ", x$error)
}
RES_OK <- Filter(function(x) is.null(x$error), RESULTS)
chk <- suppressWarnings(max(vapply(RES_OK, function(x) if (is.na(x$check)) -Inf else x$check, numeric(1))))
say(sprintf("check: AUC/Brier/CITL at 24 months recomputed from the per-repeat OOF predictions vs the engine's: max |difference| %.2g", chk))

# ── assemble ────────────────────────────────────────────────────────────────────────────────────────────────────────
cells$data_label <- unname(DATA_LAB[cells$data])
cell_info <- cells[, c("cell", CELL_KEYS, "clin", "data_label")]
key_of <- function(x) paste(x$cell, x$config, x$role, sep = "#")
by_key <- split(RES_OK, vapply(RES_OK, key_of, ""))
get_runs <- function(cell, cfg, role = "main") {
  r <- by_key[[paste(cell, cfg, role, sep = "#")]]
  if (is.null(r)) return(NULL)
  r[order(vapply(r, `[[`, numeric(1), "imp"))]
}
ps_of <- function(x) {
  p <- x$per_seed
  for (m in setdiff(ALLM, names(p))) p[[m]] <- NA_real_
  data.frame(imp = x$imp, rep = p$rep, p[, ALLM])
}

long_rows <- list(); gain_rows <- list(); summ_rows <- list(); null_rows <- list(); n_rows <- list(); fail_rows <- list()
for (ci in seq_len(nrow(cells))) {
  cl <- cells[ci, ]
  is_mi <- startsWith(cl$data, "imp_")
  clin_runs <- get_runs(cl$cell, "clinical")
  for (cfg in CONFIGS) {
    runs <- get_runs(cl$cell, cfg)
    if (is.null(runs)) next
    ps <- do.call(rbind, lapply(runs, ps_of))
    n_med <- stats::median(vapply(runs, `[[`, numeric(1), "n"))
    ev_med <- stats::median(vapply(runs, `[[`, numeric(1), "events"))
    long_rows[[length(long_rows) + 1]] <- data.frame(cell = cl$cell, config = cfg, imp = rep(ps$imp, length(ALLM)),
      rep = rep(ps$rep, length(ALLM)), n = n_med, events = ev_med, metric = rep(ALLM, each = nrow(ps)),
      value = unlist(ps[, ALLM], use.names = FALSE), stringsAsFactors = FALSE)
    # real: mean and spread
    if (is_mi) {
      pm <- pool_metrics_mi(lapply(split(ps, ps$imp), function(x) x[, c("rep", ALLM)]), metrics = ALLM)
      st <- data.frame(metric = pm$metric, mean = pm$mean, sd_seed = pm$sd_within, sd_between_imp = pm$sd_between,
                       n_imp = pm$n_imp)
    } else {
      st <- data.frame(metric = ALLM, mean = vapply(ALLM, function(m) mean(ps[[m]], na.rm = TRUE), numeric(1)),
                       sd_seed = vapply(ALLM, function(m) stats::sd(ps[[m]], na.rm = TRUE), numeric(1)),
                       sd_between_imp = NA_real_, n_imp = 0L)
    }
    st$mean[is.nan(st$mean)] <- NA
    # shuffle null (pooled over imputations by shuffle index)
    sh <- do.call(rbind, lapply(runs, function(x) if (!is.null(x$shuffles)) cbind(imp = x$imp, x$shuffles)))
    st$shuffle_n <- 0L; st$shuffle_mean <- NA_real_; st$shuffle_q025 <- NA_real_; st$shuffle_q975 <- NA_real_
    st$shuffle_p <- NA_real_
    if (!is.null(sh) && nrow(sh)) {
      shp <- stats::aggregate(sh[, METRICS], list(shuffle = sh$shuffle), function(v) if (all(is.na(v))) NA_real_ else mean(v, na.rm = TRUE))
      for (m in METRICS) {
        j <- match(m, st$metric)
        v <- shp[[m]][!is.na(shp[[m]])]
        st$shuffle_n[j] <- length(v)
        if (length(v)) {
          st$shuffle_mean[j] <- mean(v)
          st$shuffle_q025[j] <- unname(stats::quantile(v, 0.025))
          st$shuffle_q975[j] <- unname(stats::quantile(v, 0.975))
          st$shuffle_p[j] <- shuffle_p_m(m, st$mean[j], v)
        }
      }
      if (cl$data %in% c("complete", "common") && cl$transform == "raw" && cl$model == MAIN_MODEL)
        null_rows[[length(null_rows) + 1]] <- data.frame(cell = cl$cell, config = cfg, shuffle = rep(shp$shuffle, length(METRICS)),
          metric = rep(METRICS, each = nrow(shp)), value = unlist(shp[, METRICS], use.names = FALSE), stringsAsFactors = FALSE)
    }
    # gain vs the clinical reference (paired by imputation and rep)
    st$gain_ref <- NA_character_; st$gain_mean <- NA_real_; st$gain_sd_seed <- NA_real_
    st$gain_sd_between_imp <- NA_real_; st$gain_frac_better <- NA_real_
    if (cfg != "clinical") {
      ref_runs <- get_runs(cl$cell, cfg, "ref")
      gref <- if (!is.null(ref_runs)) "clinical_same_participants" else "clinical"
      if (is.null(ref_runs)) ref_runs <- clin_runs
      if (!is.null(ref_runs)) {
        rp <- do.call(rbind, lapply(ref_runs, ps_of))
        mm <- merge(ps, rp, by = c("imp", "rep"), suffixes = c("", ".ref"))
        if (nrow(mm)) {
          g <- data.frame(imp = mm$imp, rep = mm$rep)
          for (m in ALLM) g[[m]] <- mm[[m]] - mm[[paste0(m, ".ref")]]
          gain_rows[[length(gain_rows) + 1]] <- data.frame(cell = cl$cell, config = cfg, gain_ref = gref,
            imp = rep(g$imp, length(ALLM)), rep = rep(g$rep, length(ALLM)), metric = rep(ALLM, each = nrow(g)),
            gain = unlist(g[, ALLM], use.names = FALSE), stringsAsFactors = FALSE)
          if (is_mi) {
            gp <- pool_metrics_mi(lapply(split(g, g$imp), function(x) x[, c("rep", ALLM)]), metrics = ALLM)
            st$gain_mean <- gp$mean[match(st$metric, gp$metric)]
            st$gain_sd_seed <- gp$sd_within[match(st$metric, gp$metric)]
            st$gain_sd_between_imp <- gp$sd_between[match(st$metric, gp$metric)]
          } else {
            st$gain_mean <- vapply(st$metric, function(m) mean(g[[m]], na.rm = TRUE), numeric(1))
            st$gain_sd_seed <- vapply(st$metric, function(m) stats::sd(g[[m]], na.rm = TRUE), numeric(1))
          }
          st$gain_mean[is.nan(st$gain_mean)] <- NA
          st$gain_frac_better <- vapply(st$metric, function(m) {
            b <- better(m, mm[[m]], mm[[paste0(m, ".ref")]])
            if (all(is.na(b))) NA_real_ else mean(b, na.rm = TRUE)
          }, numeric(1))
          st$gain_ref <- gref
        }
      }
    }
    summ_rows[[length(summ_rows) + 1]] <- data.frame(cell = cl$cell, config = cfg, label = cfg_label(cfg), n = n_med,
                                                     events = ev_med, st, stringsAsFactors = FALSE)
    # failures
    for (x in c(runs, get_runs(cl$cell, cfg, "ref"))) if (!is.null(x$fail))
      fail_rows[[length(fail_rows) + 1]] <- data.frame(cell = cl$cell, config = cfg, role = x$role, x$fail, stringsAsFactors = FALSE)
  }
}
for (x in errs) fail_rows[[length(fail_rows) + 1]] <- data.frame(cell = x$cell, config = x$config, role = x$role, run = "whole CV run",
                                                                 stage = "cv_spline", error = x$error, count = 1L)

add_keys <- function(df) {
  out <- merge(cell_info, df, by = "cell", sort = FALSE)
  out$cell <- NULL
  out
}
order_rows <- function(df) {
  o <- order(match(df$anchor, ANCHORS), match(df$slope, SLOPES), match(df$data, DATAS), match(df$transform, c("raw", "fp")),
             match(df$model, c(MAIN_MODEL, SENS_MODEL)), match(df$config, CONFIGS))
  df[o, , drop = FALSE]
}
LONG <- order_rows(add_keys(do.call(rbind, long_rows)))
SUMM <- order_rows(add_keys(do.call(rbind, summ_rows)))
GAIN <- if (length(gain_rows)) order_rows(add_keys(do.call(rbind, gain_rows))) else NULL
write_agg(LONG, file.path(od, "per_seed_metrics.csv"))
if (!is.null(GAIN)) write_agg(GAIN, file.path(od, "per_seed_gains.csv"))
SUMM_OUT <- SUMM
for (cc in c("mean", "sd_seed", "sd_between_imp", "shuffle_mean", "shuffle_q025", "shuffle_q975", "gain_mean", "gain_sd_seed",
             "gain_sd_between_imp")) SUMM_OUT[[cc]] <- signif(SUMM_OUT[[cc]], 5)
SUMM_OUT$shuffle_p <- signif(SUMM_OUT$shuffle_p, 3)
SUMM_OUT$gain_frac_better <- round(SUMM_OUT$gain_frac_better, 3)
write_agg(SUMM_OUT, file.path(od, "summary.csv"), count_cols = c("n", "events"))
if (length(null_rows)) write_agg(order_rows(add_keys(do.call(rbind, null_rows))), file.path(od, "shuffle_null.csv"))

# n / events / fits per cell x config (MI: summed fits, n and events as median over imputations, range in n_min/n_max)
CNT <- do.call(rbind, counts)
fit_tab <- do.call(rbind, lapply(RESULTS, function(x) data.frame(cell = x$cell, config = x$config, imp = x$imp, role = x$role,
  n_fits = if (is.null(x$n_fits)) NA_real_ else x$n_fits, n_failed_fits = if (is.null(x$n_failed_fits)) NA_real_ else x$n_failed_fits,
  n_metric_failures = if (is.null(x$n_metric_failures)) NA_real_ else x$n_metric_failures, run_failed = !is.null(x$error),
  seconds = x$seconds, stringsAsFactors = FALSE)))
NE <- do.call(rbind, lapply(split(CNT, paste(CNT$cell, CNT$config, sep = "#")), function(x) {
  f <- fit_tab[fit_tab$cell == x$cell[1] & fit_tab$config == x$config[1], , drop = FALSE]
  data.frame(cell = x$cell[1], config = x$config[1], label = cfg_label(x$config[1]), n_imp = sum(x$imp > 0),
             n_usable = stats::median(x$n_usable), n = stats::median(x$n), n_min = min(x$n), n_max = max(x$n),
             events = stats::median(x$events), n_excluded_missing = stats::median(x$n_excluded_missing),
             n_excluded_fp_domain = stats::median(x$n_excluded_fp_domain), cv_runs = nrow(f), cv_runs_failed = sum(f$run_failed),
             n_fits = sum(f$n_fits, na.rm = TRUE), n_failed_fits = sum(f$n_failed_fits, na.rm = TRUE),
             n_metric_failures = sum(f$n_metric_failures, na.rm = TRUE), seconds = round(sum(f$seconds), 1),
             stringsAsFactors = FALSE)
}))
NE <- order_rows(add_keys(NE))
write_agg(NE, file.path(od, "n_events.csv"), count_cols = c("n_usable", "n", "n_min", "n_max", "events", "n_excluded_missing",
                                                             "n_excluded_fp_domain"))
FAIL <- if (length(fail_rows)) order_rows(add_keys(do.call(rbind, fail_rows))) else
  data.frame(anchor = character(), slope = character(), data = character(), transform = character(), model = character(),
             clin = character(), data_label = character(), config = character(), role = character(), run = character(), stage = character(), error = character(), count = integer())
write_agg(FAIL, file.path(od, "failures.csv"), count_cols = character())
say(sprintf("fits: %d in total; failed fits %d; failed metric computations %d (failures.csv)", sum(NE$n_fits),
            sum(NE$n_failed_fits), sum(NE$n_metric_failures)))
if (nrow(FAIL)) {
  ft <- stats::aggregate(list(count = FAIL$count), FAIL[, c("run", "stage")], sum)
  for (j in seq_len(nrow(ft))) say(sprintf("  %-12s %-15s %d", ft$run[j], ft$stage[j], ft$count[j]))
}
say("  (stage fold_metrics = metrics of a single test fold, e.g. a CalSlope refit in a fold with < 2 deaths; these do not",
    " enter the per-seed values, which are computed on the pooled out-of-fold predictions; pooled_metrics would)")

# ── report the main numbers ─────────────────────────────────────────────────────────────────────────────────────────
fmt <- function(x, d = 3) ifelse(is.na(x), "  NA ", formatC(x, format = "f", digits = d))
fmtp <- function(p) ifelse(is.na(p), "  NA", formatC(p, format = "g", digits = 2))
show_cell <- function(cl_keys, title) {
  s <- SUMM[SUMM$anchor == cl_keys$anchor & SUMM$slope == cl_keys$slope & SUMM$data == cl_keys$data &
              SUMM$transform == cl_keys$transform & SUMM$model == cl_keys$model, , drop = FALSE]
  if (!nrow(s)) return(invisible())
  say("")
  say(title, "; clinical set ", s$clin[1])
  say(sprintf("  %-26s %6s %6s  %-14s %-14s %-14s %-12s %-9s %s", "config", "n", "events", "C (SD)", "AUC24 (SD)", "IBS (SD)",
              "gain C", "p shufC", "p shufAUC24"))
  for (cfg in CONFIGS) {
    g <- function(m, col) { v <- s[s$config == cfg & s$metric == m, col]; if (length(v)) v else NA }
    if (is.na(g("C", "mean"))) next
    say(sprintf("  %-26s %6s %6s  %s (%s) %s (%s) %s (%s) %-12s %-9s %s", cfg_label(cfg), sup(g("C", "n")), sup(g("C", "events")),
                fmt(g("C", "mean")), fmt(g("C", "sd_seed")), fmt(g("AUC_24", "mean")), fmt(g("AUC_24", "sd_seed")),
                fmt(g("IBS", "mean")), fmt(g("IBS", "sd_seed")),
                if (cfg == "clinical") "" else sprintf("%+.3f", g("C", "gain_mean")), fmtp(g("C", "shuffle_p")),
                fmtp(g("AUC_24", "shuffle_p"))))
  }
}
for (a in ANCHORS) for (dv in DATAS) {
  v <- sub("^imp_", "", dv)
  tw <- if (startsWith(dv, "imp_")) imputed_variant_for(v, has_proteins = FALSE) else v
  show_cell(list(anchor = a, slope = SLOPES[1], data = dv, transform = "raw", model = MAIN_MODEL),
            sprintf("%s anchor, %s [%s], raw covariates, %s slope, %s model%s", a, DATA_LAB[[dv]], dv, SLOPES[1], MAIN_MODEL,
                    if (tw != v) paste0(" (models without proteins on the ", tw, " imputations)") else ""))
}
for (a in ANCHORS) show_cell(list(anchor = a, slope = SLOPES[1], data = "complete", transform = "raw", model = SENS_MODEL),
                             sprintf("%s anchor, complete, raw, %s slope, %s model (sensitivity)", a, SLOPES[1], SENS_MODEL))

# ── OOF predictions (patient level, private) ────────────────────────────────────────────────────────────────────────
OOF_MAIN <- list()
for (ci in which(vapply(seq_len(nrow(cells)), function(i) is_main_cell(cells[i, ]), logical(1)))) {
  cl <- cells[ci, ]
  tc <- time_col_for(cl$anchor)
  frame <- if (startsWith(cl$data, "imp_")) usable(IMPS[[sub("^imp_", "", cl$data)]][[1]], tc) else usable(base, tc)
  frame <- data.frame(id = frame$id, time = frame[[tc]], event = frame$event, stringsAsFactors = FALSE)
  n_cfg <- 0
  for (cfg in OOF_CONFIGS) {
    runs <- get_runs(cl$cell, cfg)
    runs <- Filter(function(x) !is.null(x$oof), runs)
    if (!length(runs)) next
    o <- do.call(rbind, lapply(runs, `[[`, "oof"))
    vals <- c("lp", paste0("S_", HORIZONS))
    agg <- stats::aggregate(o[, vals], list(id = o$id), function(v) if (all(is.na(v))) NA_real_ else mean(v, na.rm = TRUE))
    names(agg)[-1] <- c(paste0("lp_", cfg), paste0("S_", HORIZONS, "_", cfg))
    frame <- merge(frame, agg, by = "id", all.x = TRUE, sort = FALSE)
    n_cfg <- n_cfg + 1
  }
  if (!n_cfg) next
  # keep participants in the order of the baseline frame
  frame <- frame[order(match(frame$id, base$id)), , drop = FALSE]
  rownames(frame) <- NULL
  attr(frame, "anchor") <- cl$anchor
  attr(frame, "data") <- cl$data
  attr(frame, "transform") <- cl$transform
  attr(frame, "slope") <- cl$slope
  attr(frame, "model") <- cl$model
  attr(frame, "clin") <- clin_for(cl)
  attr(frame, "configs") <- CONFIG_DEF[OOF_CONFIGS]
  attr(frame, "repeats") <- args$repeats
  attr(frame, "folds") <- args$folds
  attr(frame, "seed") <- args$seed
  attr(frame, "m") <- if (startsWith(cl$data, "imp_")) length(IMPS[[sub("^imp_", "", cl$data)]]) else 0L
  attr(frame, "created") <- format(Sys.time(), "%Y-%m-%d %H:%M:%S")
  saveRDS(frame, file.path(pdir, sprintf("oof_%s_%s.rds", cl$anchor, cl$data)))
  OOF_MAIN[[paste(cl$anchor, cl$data)]] <- frame
}
say("")
say(sprintf("out-of-fold predictions (patient level) for %d main cells written to %s", length(OOF_MAIN), pdir))

# ── figures ─────────────────────────────────────────────────────────────────────────────────────────────────────────
# figures: complete case and the imputations without the outcome (common sample and imp_with_outcome: tables only)
FIG_DATAS <- intersect(c("complete", "imp_fvc_no_outcome", "imp_no_outcome"), DATAS)
CFG_LAB <- vapply(CONFIGS, cfg_label, "")
cfg_colour <- function(cfg) ifelse(cfg == "clinical", PAL$clin, ifelse(grepl("NFL", cfg), PAL$mid, PAL$prot))
MLAB <- c(C = "C-index", AUC_24 = "AUC at 24 months", IBS = "Integrated Brier score (6-36 months)",
          MAE = "Median absolute error (months)")

# 1 main: per-seed values, complete case and the imputations without the outcome (imputed: mean over imputations per repeat)
for (a in ANCHORS) {
  sel_d <- FIG_DATAS
  pdat <- LONG[LONG$anchor == a & LONG$slope == SLOPES[1] & LONG$transform == "raw" & LONG$model == MAIN_MODEL &
                 LONG$data %in% sel_d & LONG$metric %in% names(MLAB) & !is.na(LONG$value), , drop = FALSE]
  if (!nrow(pdat)) next
  pdat <- stats::aggregate(list(value = pdat$value), pdat[, c("data", "config", "metric", "rep")], mean)
  pdat$cfg <- factor(CFG_LAB[pdat$config], levels = rev(CFG_LAB))
  pdat$data_l <- factor(DATA_LAB[pdat$data], levels = DATA_LAB[sel_d])
  pdat$metric_l <- factor(MLAB[pdat$metric], levels = MLAB)
  pdat$y <- as.numeric(pdat$cfg)
  band <- SUMM[SUMM$anchor == a & SUMM$slope == SLOPES[1] & SUMM$transform == "raw" & SUMM$model == MAIN_MODEL &
                 SUMM$data %in% sel_d & SUMM$metric %in% names(MLAB) & SUMM$shuffle_n > 0, , drop = FALSE]
  band$y <- match(CFG_LAB[band$config], levels(pdat$cfg))
  band$data_l <- factor(DATA_LAB[band$data], levels = DATA_LAB[sel_d])
  band$metric_l <- factor(MLAB[band$metric], levels = MLAB)
  clin_ref <- SUMM[SUMM$anchor == a & SUMM$slope == SLOPES[1] & SUMM$transform == "raw" & SUMM$model == MAIN_MODEL &
                     SUMM$data %in% sel_d & SUMM$metric %in% names(MLAB) & SUMM$config == "clinical", , drop = FALSE]
  clin_ref$data_l <- factor(DATA_LAB[clin_ref$data], levels = DATA_LAB[sel_d])
  clin_ref$metric_l <- factor(MLAB[clin_ref$metric], levels = MLAB)
  nlab <- SUMM[SUMM$anchor == a & SUMM$slope == SLOPES[1] & SUMM$transform == "raw" & SUMM$model == MAIN_MODEL &
                 SUMM$data %in% sel_d & SUMM$metric == "C", , drop = FALSE]
  set.seed(1)
  pdat$yj <- pdat$y + stats::runif(nrow(pdat), -0.15, 0.15)
  p <- ggplot(pdat) +
    geom_rect(data = band, aes(xmin = shuffle_q025, xmax = shuffle_q975, ymin = y - 0.38, ymax = y + 0.38),
              fill = PAL$null, alpha = 0.45, colour = NA) +
    geom_vline(data = clin_ref, aes(xintercept = mean), colour = PAL$clin, linetype = "22", linewidth = 0.4) +
    geom_boxplot(aes(x = value, y = y, group = interaction(y, data_l), fill = config), orientation = "y", width = 0.6,
                 outlier.shape = NA, linewidth = 0.3, alpha = 0.35, colour = PAL$ink) +
    geom_point(aes(x = value, y = yj, colour = config), size = 0.9, alpha = 0.8, stroke = 0) +
    scale_fill_manual(values = setNames(cfg_colour(CONFIGS), CONFIGS), guide = "none") +
    scale_colour_manual(values = setNames(cfg_colour(CONFIGS), CONFIGS), guide = "none") +
    scale_y_continuous(breaks = seq_along(levels(pdat$cfg)), labels = levels(pdat$cfg), expand = expansion(add = 0.5)) +
    scale_x_continuous(breaks = scales::breaks_pretty(n = 4)) +
    facet_grid(data_l ~ metric_l, scales = "free_x", labeller = labeller(data_l = label_wrap_gen(22))) +
    labs(x = NULL, y = NULL,
         title = sprintf("Cross-validated prediction, %s anchor (%s)", a, args$cohort),
         subtitle = sprintf("%d repeats x %d folds; dots = repeats (imputed: mean over imputations); grey band = 2.5-97.5%% of the shuffles of the added proteins (where run); dashed = clinical mean",
                            args$repeats, args$folds)) +
    theme_paper(8) + theme(panel.spacing.x = unit(0.9, "lines"), plot.subtitle = element_text(size = 7, colour = PAL$grey))
  save_plot(p, file.path(od, paste0("fig_main_", a)), width = 11, height = 1.2 + 0.32 * length(CONFIGS) * length(sel_d))
}

# 2 gain across data x transform x slope (+ odds sensitivity)
GM <- c(C = "Gain in C-index", AUC_24 = "Gain in AUC at 24 months", IBS = "Change in IBS (lower = better)")
for (a in ANCHORS) {
  g <- SUMM[SUMM$anchor == a & SUMM$metric %in% names(GM) & SUMM$config != "clinical" & !is.na(SUMM$gain_mean) &
              SUMM$data %in% FIG_DATAS, , drop = FALSE]
  if (!nrow(g)) next
  g$variant <- ifelse(g$model == MAIN_MODEL, DATA_LAB[g$data], paste0("Complete case, ", SENS_MODEL, " model"))
  vlev <- unname(c(DATA_LAB[FIG_DATAS], paste0("Complete case, ", SENS_MODEL, " model")))
  g$variant <- factor(g$variant, levels = vlev)
  g$col <- factor(paste0(ifelse(g$transform == "raw", "Raw", "ENCALS fp"), " covariates, ",
                         ifelse(g$slope == "with", "with slope", "without slope")))
  g$col <- factor(g$col, levels = intersect(c("Raw covariates, with slope", "Raw covariates, without slope",
                                              "ENCALS fp covariates, with slope", "ENCALS fp covariates, without slope"), levels(g$col)))
  g$cfg <- factor(CFG_LAB[g$config], levels = rev(CFG_LAB[-1]))
  g$metric_l <- factor(GM[g$metric], levels = GM)
  vkey <- c(intersect(FIG_DATAS, g$data), if (any(g$model != MAIN_MODEL)) "odds")
  vlev <- vlev[c(match(intersect(FIG_DATAS, g$data), FIG_DATAS), if (any(g$model != MAIN_MODEL)) length(vlev))]
  g$variant <- factor(as.character(g$variant), levels = vlev)
  vcol <- setNames(unname(unlist(PAL[c(complete = "ink", imp_fvc_no_outcome = "prot", imp_no_outcome = "high", odds = "grey")[vkey]])), vlev)
  vshape <- setNames(unname(c(complete = 16, imp_fvc_no_outcome = 17, imp_no_outcome = 15, odds = 4)[vkey]), vlev)
  pd <- position_dodge(width = 0.75)
  rows <- lapply(seq_along(GM), function(j) {
    gj <- g[g$metric == names(GM)[j], , drop = FALSE]
    ggplot(gj, aes(x = gain_mean, y = cfg, colour = variant, shape = variant)) +
      geom_vline(xintercept = 0, colour = PAL$grey, linewidth = 0.3) +
      geom_errorbar(aes(xmin = gain_mean - gain_sd_seed, xmax = gain_mean + gain_sd_seed), width = 0, orientation = "y",
                    linewidth = 0.3, position = pd) +
      geom_point(size = 1.3, position = pd) +
      scale_colour_manual(values = vcol, name = NULL, drop = FALSE) +
      scale_shape_manual(values = vshape, name = NULL, drop = FALSE) +
      scale_x_continuous(breaks = scales::breaks_pretty(n = 4)) +
      facet_wrap(~col, nrow = 1, drop = FALSE) +
      labs(x = if (j == length(GM)) "Configuration minus clinical model on the same participants and folds (mean +- SD over seeds)" else NULL,
           y = NULL, subtitle = GM[[j]],
           title = if (j == 1) sprintf("Added value of the proteins across analysis variants, %s anchor (%s)", a, args$cohort) else NULL) +
      theme_paper(8) + theme(legend.position = "bottom", panel.spacing.x = unit(0.8, "lines"),
                             plot.subtitle = element_text(face = "bold", size = 8.5)) +
      guides(colour = guide_legend(nrow = 2, byrow = TRUE))
  })
  p <- wrap_plots(rows, ncol = 1) + plot_layout(guides = "collect") & theme(legend.position = "bottom")
  save_plot(p, file.path(od, paste0("fig_gain_", a)), width = 11.5, height = 1.4 + 0.75 * length(CONFIGS) * 1.5)
}

# 3 calibration at 24 months (complete case, raw, with slope, main model)
cal_cfgs <- intersect(c("clinical", "GSN_IGFBP2", "GSN_IGFBP2_MEGF10", "GSN_IGFBP2_NFL"), CONFIGS)
cal_rows <- list()
for (a in ANCHORS) {
  fr <- OOF_MAIN[[paste(a, "complete")]]
  if (is.null(fr)) next
  for (cfg in cal_cfgs) {
    s24 <- fr[[paste0("S_24_", cfg)]]
    ok <- !is.na(s24)
    if (sum(ok) < 25) next
    risk <- 1 - s24[ok]
    grp <- cut(rank(risk, ties.method = "first"), breaks = 5, labels = FALSE)
    for (q in 1:5) {
      m <- grp == q
      km <- survival::survfit(survival::Surv(fr$time[ok][m], fr$event[ok][m]) ~ 1)
      sm <- summary(km, times = 24, extend = TRUE)
      valid <- max(fr$time[ok][m]) >= 24 || isTRUE(sm$surv == 0)   # KM defined at 24 months
      cal_rows[[length(cal_rows) + 1]] <- data.frame(anchor = a, config = cfg, group = q, n = sum(m),
        predicted = mean(risk[m]), observed = if (valid) 1 - sm$surv else NA_real_,
        obs_lo = if (valid) 1 - sm$upper else NA_real_, obs_hi = if (valid) 1 - sm$lower else NA_real_)
    }
  }
}
if (length(cal_rows)) {
  CAL <- do.call(rbind, cal_rows)
  write_agg(CAL, file.path(od, "calibration_24_groups.csv"))
  CAL$cfg <- factor(CFG_LAB[CAL$config], levels = CFG_LAB[cal_cfgs])
  CAL$anchor_l <- factor(paste(tools::toTitleCase(CAL$anchor), "anchor"), levels = paste(tools::toTitleCase(ANCHORS), "anchor"))
  ccol <- setNames(c(PAL$clin, PAL$prot, PAL$blue, PAL$mid)[seq_along(cal_cfgs)], CFG_LAB[cal_cfgs])
  lim <- c(0, max(c(CAL$predicted, CAL$obs_hi), na.rm = TRUE) * 1.05)
  p1 <- ggplot(CAL, aes(predicted, observed, colour = cfg)) +
    geom_abline(slope = 1, intercept = 0, colour = PAL$grey, linewidth = 0.3, linetype = "22") +
    geom_errorbar(aes(ymin = obs_lo, ymax = obs_hi), width = 0, linewidth = 0.3) +
    geom_line(linewidth = 0.4) + geom_point(size = 1.4) +
    scale_colour_manual(values = ccol, name = NULL) +
    coord_equal(xlim = lim, ylim = lim) +
    facet_wrap(~anchor_l) +
    labs(x = "Predicted 24-month mortality (out-of-fold, mean per fifth)", y = "Observed (Kaplan-Meier, 95% CI)",
         title = "A  Calibration at 24 months by fifths of predicted risk") +
    theme_paper(8) + theme(legend.position = "bottom")
  cs <- SUMM[SUMM$slope == SLOPES[1] & SUMM$data == "complete" & SUMM$transform == "raw" & SUMM$model == MAIN_MODEL &
               SUMM$metric %in% c("CalSlope", "CITL_24"), , drop = FALSE]
  cs$cfg <- factor(CFG_LAB[cs$config], levels = rev(CFG_LAB))
  cs$metric_l <- factor(ifelse(cs$metric == "CalSlope", "Calibration slope (target 1)", "CITL at 24 months, log O/E (target 0)"),
                        levels = c("Calibration slope (target 1)", "CITL at 24 months, log O/E (target 0)"))
  cs$anchor_l <- factor(tools::toTitleCase(cs$anchor), levels = tools::toTitleCase(ANCHORS))
  cs$target <- ifelse(cs$metric == "CalSlope", 1, 0)
  p2 <- ggplot(cs, aes(mean, cfg, colour = anchor_l, shape = anchor_l)) +
    geom_vline(aes(xintercept = target), colour = PAL$grey, linewidth = 0.3, linetype = "22") +
    geom_errorbar(aes(xmin = mean - sd_seed, xmax = mean + sd_seed), width = 0, orientation = "y", linewidth = 0.3,
                   position = position_dodge(width = 0.6)) +
    geom_point(size = 1.4, position = position_dodge(width = 0.6)) +
    scale_colour_manual(values = c(Sampling = PAL$ink, Onset = PAL$high), name = "Anchor") +
    scale_shape_manual(values = c(Sampling = 16, Onset = 17), name = "Anchor") +
    facet_wrap(~metric_l, scales = "free_x") +
    labs(x = "Mean +- SD over seeds", y = NULL, title = "B  Calibration slope and calibration-in-the-large") +
    theme_paper(8) + theme(legend.position = "bottom")
  p <- p1 / p2 + plot_layout(heights = c(1.25, 1))
  save_plot(p, file.path(od, "fig_calibration_24"), width = 8, height = 8.6)
}

say("")
say(sprintf("04_prediction_cv finished in %.1f min (%d workers)", as.numeric(difftime(Sys.time(), t_start, units = "mins")),
            args$jobs))
write_log(file.path(od, "report.txt"))
