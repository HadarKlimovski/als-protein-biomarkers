# R/common.R
# ==========
# Shared helpers for every numbered script in this folder. Nothing to run here; each script starts with
#     source(file.path(script_dir(), "R", "common.R"))
#
# What lives here
#   parse_args()        tiny command-line parser (--key value, --flag), no extra package needed
#   sup(), write_agg()  the privacy convention (below)
#   out_dir(), priv_dir()  where aggregate results and patient-level files go
#   theme_paper(), PAL, save_plot()   figure style: Arial, restrained palette
#   load_cohort()       the cohort loader: returns the baseline frame (one row per participant, standard column
#                       names), the long frame (one row per sample) and notes on what was found
#
# Privacy convention for every script
#   results/<cohort>/<script>/   aggregate tables and figures only: estimates, intervals, counts (1-4 written as "<5").
#                                This folder is what gets zipped and sent.
#   private/<cohort>/            anything with one row per patient (imputed data, out-of-fold risk scores). Never zipped.
#
# Standard baseline columns (one row per participant; NA where the cohort does not have it)
#   id            participant ID (character)
#   time_samp     months from blood sampling to death or censoring
#   time_onset    months from symptom onset to death or censoring
#   event         1 = died, 0 = censored
#   age_samp, age_onset           years
#   sex_female    1 / 0
#   slope         ALSFRS-R decline, points per month (positive = losing points)
#   delay         months from symptom onset to sampling
#   delay_diag    months from symptom onset to diagnosis
#   alsfrs        ALSFRS-R total at sampling; alsfrs_bulbar, alsfrs_fine, alsfrs_gross, alsfrs_resp sub-scores
#   fvc           FVC, % predicted
#   bulbar        1 = bulbar onset, 0 = other onset
#   c9            1 = C9orf72 carrier, 0 = other variant or (with c9_blank = "zero") blank
#   any_variant   1 = any pathogenic variant named, 0 = none named
#   ftd           1 = FTD recorded (cognitive/behavioural field), 0 = not
#   cog_impaired  1 = any cognitive/behavioural impairment recorded, 0 = none
#   kings         King's stage 1-3 from the examination (regions involved); stage 4 is not derivable
#   umn_regions, lmn_regions     number of regions (bulbar, arms, legs) with upper / lower motor neuron signs
#   ecas, bmi, riluzole (1/0), sample_year, centre, group
#   crp, ck, ferritin, c3, c4     systemic markers (cohort units, see notes)
#   GSN, IGFBP2, MEGF10           the key proteins (cohort scale)
#   nfl_olink, nfl_msd            NfL on the proteomics platform and by immunoassay (when available)
#   <every protein column>        kept with its own name (see attr(, "proteins"))

suppressPackageStartupMessages({
  library(survival)
})

# ── script location, arguments ───────────────────────────────────────────────────────────────────────────────────────
script_dir <- function() {
  a <- commandArgs(trailingOnly = FALSE)
  f <- sub("^--file=", "", a[grepl("^--file=", a)])
  if (length(f)) dirname(normalizePath(f[1])) else getwd()
}
# ROOT = the pipeline folder = the parent of the folder this file is in (works with Rscript and with RStudio's Source)
ROOT <- local({
  r <- NULL
  for (i in rev(seq_len(sys.nframe()))) {
    o <- sys.frame(i)$ofile
    if (!is.null(o) && basename(o) == "common.R") { r <- dirname(dirname(normalizePath(o))); break }
  }
  if (is.null(r)) script_dir() else r
})

# end a script without ever quitting R (safe in RStudio): a problem stops with an error message, success just returns
# fewer protein columns than this = a clinical extract with the key proteins only (e.g. the Oxford release of 2026-10):
# the proteome-wide parts of 08 and 09 and the nested screen of 10 need the full panel and are skipped (decision 2026-10-28)
MIN_PROTEOME <- 50

end_script <- function(status = 0, msg = NULL) {
  if (status != 0 || !is.null(msg)) stop(if (is.null(msg)) paste("finished with problems (status", status, ")") else msg, call. = FALSE)
  invisible(NULL)
}

parse_args <- function(defaults = list(), flags = character()) {
  flags <- unique(c(flags, "quick"))      # every script accepts --quick (run_all.R passes it to all steps)
  a <- commandArgs(trailingOnly = TRUE)
  out <- defaults
  # no command line (a script opened and sourced in RStudio): take cohort, data, mode ... from settings.R
  sf <- file.path(ROOT, "settings.R")
  if (!length(a) && file.exists(sf)) {
    env <- new.env()
    sys.source(sf, envir = env)
    if (exists("SETTINGS", envir = env)) {
      S <- get("SETTINGS", envir = env)
      for (k in names(S)) out[[k]] <- if (is.numeric(defaults[[k]])) as.numeric(S[[k]]) else as.character(S[[k]])
      if (identical(out$mode, "check")) out$quick <- TRUE
    }
  }
  for (f in flags) if (is.null(out[[f]])) out[[f]] <- FALSE
  i <- 1
  while (i <= length(a)) {
    k <- a[i]
    if (!startsWith(k, "--")) stop("unexpected argument: ", k, call. = FALSE)
    key <- gsub("-", "_", substring(k, 3))
    if (key %in% gsub("-", "_", flags)) {
      out[[key]] <- TRUE
      i <- i + 1
    } else {
      if (i == length(a)) stop("argument ", k, " needs a value", call. = FALSE)
      v <- a[i + 1]
      d <- defaults[[key]]
      out[[key]] <- if (is.numeric(d)) as.numeric(v) else v
      i <- i + 2
    }
  }
  if (!is.null(out$versions) && exists("ALL_IMPUTED_VARIANTS")) {
    v <- sub("^imp_", "", grep("^imp_", split_arg(out$versions), value = TRUE))
    IMPUTED_VARIANTS <<- intersect(v, ALL_IMPUTED_VARIANTS)[order(match(intersect(v, ALL_IMPUTED_VARIANTS), v))]
  }
  out
}

# ── privacy helpers ──────────────────────────────────────────────────────────────────────────────────────────────────
sup <- function(n) {
  n <- as.integer(n)
  ifelse(is.na(n), NA_character_, ifelse(n > 0 & n < 5, "<5", as.character(n)))
}

out_dir <- function(args, name) {
  d <- file.path(args$outdir, args$cohort, name)
  dir.create(d, recursive = TRUE, showWarnings = FALSE)
  d
}

priv_dir <- function(args, name = NULL) {
  d <- file.path(args$private, args$cohort, if (!is.null(name)) name else "")
  dir.create(d, recursive = TRUE, showWarnings = FALSE)
  d
}

# write an aggregate table; count-like columns named n, n_*, events, deaths, *_n are suppressed below 5
write_agg <- function(df, path, count_cols = NULL) {
  df <- as.data.frame(df)
  if (is.null(count_cols)) count_cols <- grep("^(n|events|deaths)$|^n_|_n$|^events_|^deaths_", names(df), value = TRUE)
  for (cc in count_cols) if (is.numeric(df[[cc]])) df[[cc]] <- sup(df[[cc]])
  utils::write.csv(df, path, row.names = FALSE)
  invisible(path)
}

# a running log that also ends up in the report
LOG <- new.env()
LOG$lines <- character()
say <- function(...) {
  m <- paste0(...)
  cat(m, "\n", sep = "")
  LOG$lines <- c(LOG$lines, m)
  invisible(m)
}
write_log <- function(path) writeLines(LOG$lines, path)

# ── figures ──────────────────────────────────────────────────────────────────────────────────────────────────────────
PAL <- list(clin = "#a35c77", prot = "#5BAABD", null = "#B3B3B3", low = "#5B8DB8", mid = "#D9A441", high = "#B5483A",
            blue = "#4C72B0", red = "#C44E52", grey = "#6E6E6E", ink = "#222222")

font_family <- function() {
  ok <- tryCatch(requireNamespace("systemfonts", quietly = TRUE) &&
                   nrow(systemfonts::match_fonts("Arial")) > 0 && grepl("Arial", systemfonts::match_fonts("Arial")$path),
                 error = function(e) FALSE)
  if (isTRUE(ok)) "Arial" else "sans"
}
FONT <- font_family()

theme_paper <- function(base = 9) {
  ggplot2::theme_classic(base_size = base, base_family = FONT) +
    ggplot2::theme(axis.line = ggplot2::element_line(linewidth = 0.4, colour = PAL$ink),
                   axis.ticks = ggplot2::element_line(linewidth = 0.4, colour = PAL$ink),
                   axis.text = ggplot2::element_text(colour = PAL$ink),
                   plot.title = ggplot2::element_text(size = base + 1, face = "bold", hjust = 0),
                   strip.background = ggplot2::element_blank(),
                   strip.text = ggplot2::element_text(face = "bold", hjust = 0),
                   legend.key.size = ggplot2::unit(0.8, "lines"))
}

# Which PDF device really works here (cairo can be "capable" yet fail to load, e.g. macOS without XQuartz). Tested once.
.pdf_device <- local({
  dev <- NULL
  function() {
    if (!is.null(dev)) return(dev)
    try_dev <- function(f) {
      tf <- tempfile(fileext = ".pdf")
      ok <- tryCatch({
        f(tf, width = 2, height = 2)
        graphics::plot.new()
        graphics::text(0.5, 0.5, "Ag", family = FONT)
        grDevices::dev.off()
        file.exists(tf) && file.size(tf) > 0
      }, error = function(e) {
        if (grDevices::dev.cur() > 1) grDevices::dev.off()
        FALSE
      }, warning = function(w) {
        if (grDevices::dev.cur() > 1) grDevices::dev.off()
        FALSE
      })
      isTRUE(ok)
    }
    cands <- list(cairo = function(f, width, height) grDevices::cairo_pdf(f, width = width, height = height, family = FONT))
    if (Sys.info()[["sysname"]] == "Darwin")
      cands$quartz <- function(f, width, height) grDevices::quartz(file = f, type = "pdf", width = width, height = height, family = FONT)
    cands$pdf_sans <- function(f, width, height) grDevices::pdf(f, width = width, height = height, family = "Helvetica")
    for (nm in names(cands)) if (try_dev(cands[[nm]])) {
      dev <<- list(name = nm, fun = cands[[nm]])
      return(dev)
    }
    dev <<- list(name = "none", fun = NULL)
    dev
  }
})

# save a ggplot (or patchwork) as PNG and PDF. PNG: ragg when installed, else the base png device. PDF: the first device
# that works (cairo, then quartz on macOS, then base pdf with Helvetica metrics). A failure is reported, never silent.
save_plot <- function(p, path_noext, width = 7, height = 4) {
  # headless Linux (cluster nodes) has no X11: base png must use cairo there
  png_ok <- tryCatch({
    if (requireNamespace("ragg", quietly = TRUE)) {
      ragg::agg_png(paste0(path_noext, ".png"), width = width, height = height, units = "in", res = 200)
    } else {
      grDevices::png(paste0(path_noext, ".png"), width = width, height = height, units = "in", res = 200,
                     type = if (isTRUE(capabilities("cairo"))) "cairo" else getOption("bitmapType"))
    }
    print(p)
    grDevices::dev.off()
    TRUE
  }, error = function(e) {
    if (grDevices::dev.cur() > 1) grDevices::dev.off()
    say("NOTE: PNG of ", basename(path_noext), " not written (", conditionMessage(e), ")")
    FALSE
  })
  d <- .pdf_device()
  if (is.null(d$fun)) {
    say("NOTE: no working PDF device; only the PNG of ", basename(path_noext), " was written")
  } else {
    q <- p
    if (d$name == "pdf_sans") q <- q & ggplot2::theme(text = ggplot2::element_text(family = "Helvetica"))
    d$fun(paste0(path_noext, ".pdf"), width = width, height = height)
    print(q)
    grDevices::dev.off()
  }
  invisible(path_noext)
}

# ── cohort loading ───────────────────────────────────────────────────────────────────────────────────────────────────
DAYS_PER_MONTH <- 30.4375

num <- function(x) suppressWarnings(as.numeric(as.character(x)))
txt <- function(x) {
  x <- toupper(trimws(as.character(x)))
  x[x %in% c("", "NA", "NAN", "N/A", "NULL")] <- NA
  x
}

# YES/NO-like text or numbers -> 1/0/NA
yesno <- function(x) {
  t <- txt(x)
  n <- num(x)
  out <- rep(NA_real_, length(t))
  out[t %in% c("YES", "Y", "TRUE", "T", "PRESENT", "ON", "CURRENT", "POSITIVE")] <- 1
  out[t %in% c("NO", "N", "FALSE", "F", "ABSENT", "OFF", "NEVER", "NONE", "NEGATIVE")] <- 0
  out[is.na(out) & !is.na(n)] <- as.numeric(n[is.na(out) & !is.na(n)] > 0)
  out
}

# Dispatch: every cohort has its own loader in R/cohort_<name>.R returning list(base, long, notes).
load_cohort <- function(args, verbose = TRUE) {
  f <- file.path(ROOT, "R", paste0("cohort_", tolower(args$cohort), ".R"))
  if (!file.exists(f)) stop("no loader for cohort '", args$cohort, "' (expected ", f, ")", call. = FALSE)
  source(f, local = TRUE)
  if (is.null(args$data) || !nzchar(args$data)) stop("--data is required", call. = FALSE)
  if (!file.exists(args$data)) stop("data file not found: ", args$data, call. = FALSE)
  load_fn <- get(paste0("load_", tolower(args$cohort)))
  res <- load_fn(args$data, args, verbose = verbose)
  res <- sample_qc(res, args, verbose = verbose)
  res <- short_time_floor(res, args, verbose = verbose)
  res <- restrict_proteins(res, args, verbose = verbose)
  # res$groups: data.frame(group, n_participants, n_samples, kept) for every diagnostic group in the file
  attr(res$base, "proteins") <- res$proteins
  attr(res$long, "proteins") <- res$proteins
  res
}

KEY_PROTEINS <- c("GSN", "IGFBP2", "MEGF10")

# Overlapping proteins (decision 2026-11-07): --protein-set FILE keeps only the protein columns that share a gene symbol
# with a name in FILE (one name per line), so the screens in 08, 10 and 11 can be repeated on the proteins measured on
# both platforms. Names are compared as gene symbols: Tel Aviv joins genes with "." (HLA.A, HSPA1A.HSPA1B), Olink with
# "_" (CKMT1A_CKMT1B) and keeps "-" (HLA-A, GSN-AS1). reference/tel_proteins.txt (Tel Aviv, 1,289) restricts Oxford;
# reference/olink_explore_ht_assays.txt (Olink Explore HT, 5,401) restricts Tel Aviv. Clinical columns, NfL and the
# key-protein analyses are untouched; only the list of screened proteins changes. The kept proteins and what each matched
# are written to <outdir>/<cohort>/protein_set_used.csv (names only).
gene_tokens <- function(x) {
  x <- toupper(trimws(x))
  lapply(x, function(z) unique(c(z, gsub(".", "-", z, fixed = TRUE), strsplit(z, "[._]")[[1]])))
}
restrict_proteins <- function(res, args, verbose = TRUE) {
  ps <- if (is.null(args$protein_set)) "" else as.character(args$protein_set)
  if (!nzchar(ps)) return(res)
  f <- if (file.exists(ps)) ps else file.path(ROOT, ps)
  if (!file.exists(f)) stop("--protein-set file not found: ", ps, call. = FALSE)
  ref <- trimws(readLines(f, warn = FALSE)); ref <- ref[nzchar(ref)]
  rt <- gene_tokens(ref)
  idx <- new.env(hash = TRUE)
  for (i in seq_along(rt)) for (g in rt[[i]]) if (nchar(g) > 1 && is.null(idx[[g]])) assign(g, ref[i], envir = idx)
  pt <- gene_tokens(res$proteins)
  hit <- vapply(pt, function(g) { g <- g[nchar(g) > 1]; m <- unlist(mget(g, envir = idx, ifnotfound = list(NULL))); if (length(m)) m[[1]] else NA_character_ }, character(1))
  keep <- !is.na(hit)
  m <- sprintf("protein set %s (%d names): %d of %d protein columns kept; key proteins kept: %s", basename(f), length(ref),
               sum(keep), length(res$proteins), paste(intersect(KEY_PROTEINS, res$proteins[keep]), collapse = ", "))
  res$notes <- c(res$notes, m)
  if (verbose) say("[protein set] ", m)
  od <- file.path(args$outdir, args$cohort)
  if (!is.null(args$outdir) && nzchar(args$outdir)) {
    dir.create(od, recursive = TRUE, showWarnings = FALSE)
    utils::write.csv(data.frame(protein = res$proteins[keep], matched_to = hit[keep]), file.path(od, "protein_set_used.csv"), row.names = FALSE)
  }
  res$proteins <- res$proteins[keep]
  res
}

# Rounding cases (decision 2026-11-06): with ages given to the day only after rounding, a participant who died or was
# censored shortly after sampling can come out with time from sampling <= 0. Times between -keep_short_days and 0 are
# set to 1 day, so these participants stay in (Oxford release: 385 instead of 375). Times further below 0 are
# contradictory records and stay excluded. --keep-short-days 0 restores the strict rule (time > 0).
short_time_floor <- function(res, args, verbose = TRUE) {
  kd <- as.numeric(if (is.null(args$keep_short_days)) 60 else args$keep_short_days)
  if (!is.finite(kd) || kd <= 0) return(res)
  day <- 12 / 365.25                      # time_samp is in months
  fix <- function(t) { w <- !is.na(t) & t <= 0 & t > -kd * day; t[w] <- day; list(t = t, n = sum(w)) }
  fb <- fix(res$base$time_samp); res$base$time_samp <- fb$t
  if (!is.null(res$long$time_samp)) res$long$time_samp <- fix(res$long$time_samp)$t
  nfar <- sum(!is.na(res$base$time_samp) & res$base$time_samp <= 0)
  m <- sprintf("time from sampling within %g days below 0 set to 1 day (rounding): %s participants; still <= 0 (excluded): %s",
               kd, sup(fb$n), sup(nfar))
  res$notes <- c(res$notes, m)
  if (verbose && (fb$n > 0 || nfar > 0)) say("[time floor] ", m)
  res
}

# Sample QC (decision 2026-10-28): a failed or diluted serum sample sits far below everyone on several proteins at once
# (Cory's Oxford file: 3 samples 5-8 SD below on GSN, IGFBP2, MEGF10 and NEFL together; they inflate the SEs after
# z-scoring). A sample is excluded when it is more than --qc-sd robust SDs (median / MAD over all samples) BELOW the
# median on at least --qc-min of the key proteins and NfL that the cohort has (all of them when it has fewer).
# --sample-qc off keeps every sample (sensitivity). Applied to all samples before the baseline sample is chosen.
sample_qc <- function(res, args, verbose = TRUE) {
  L <- res$long
  qp <- intersect(c(KEY_PROTEINS, "nfl_olink"), names(L))
  qp <- qp[vapply(qp, function(p) sum(!is.na(L[[p]])) >= 20, logical(1))]
  k <- min(as.numeric(if (is.null(args$qc_min)) 3 else args$qc_min), length(qp))
  sdv <- as.numeric(if (is.null(args$qc_sd)) 4 else args$qc_sd)
  msg <- function(...) { m <- paste0(...); res$notes <<- c(res$notes, m); if (verbose) say("[sample QC] ", m) }
  if (!length(qp) || identical(tolower(as.character(args$sample_qc)), "off")) {
    msg(if (!length(qp)) "no key proteins to check" else "off (--sample-qc off): every sample kept")
    res$qc <- data.frame(proteins = paste(qp, collapse = ","), threshold_sd = sdv, min_proteins = k, n_samples = nrow(L),
                         n_flagged = 0, n_participants_flagged = 0, applied = FALSE)
    return(res)
  }
  z <- vapply(qp, function(p) { x <- L[[p]]; (x - stats::median(x, na.rm = TRUE)) / stats::mad(x, na.rm = TRUE) }, numeric(nrow(L)))
  z <- matrix(z, nrow = nrow(L))
  nlow <- rowSums(z < -sdv, na.rm = TRUE)
  bad <- nlow >= k
  ids_bad <- unique(L$id[bad])
  msg(sprintf("rule: > %g robust SD below the median on >= %d of %s; flagged %s of %d samples (%s participants)",
              sdv, k, paste(qp, collapse = ", "), sup(sum(bad)), nrow(L), sup(length(ids_bad))))
  res$qc <- data.frame(proteins = paste(qp, collapse = ","), threshold_sd = sdv, min_proteins = k, n_samples = nrow(L),
                       n_flagged = sum(bad), n_participants_flagged = length(ids_bad), applied = TRUE)
  if (any(bad)) {
    L <- L[!bad, , drop = FALSE]
    if ("visit" %in% names(L)) L$visit <- stats::ave(seq_len(nrow(L)), L$id, FUN = seq_along)
    b <- L[!duplicated(L$id), , drop = FALSE]       # long is ordered by participant and sampling time: first kept sample
    rownames(L) <- NULL; rownames(b) <- NULL
    lost <- setdiff(unique(res$base$id), b$id)
    if (length(lost)) msg(sprintf("%s participants have no sample left and leave the analysis", sup(length(lost))))
    nb <- sum(res$base$id %in% b$id & !(paste(res$base$id, res$base$age_samp) %in% paste(b$id, b$age_samp)))
    if (nb) msg(sprintf("%s participants: first sample failed QC, baseline moved to their next sample", sup(nb)))
    res$long <- L; res$base <- b
  }
  res
}
NFL <- "nfl_olink"                                         # decision 2026-10-15: Olink NEFL is the only NfL
# The clinical model (decision 2026-10-16), the same in both cohorts and both anchors:
#   CLIN          complete-case ("full") model: age at sampling, sex, onset site (bulbar), delay, ALSFRS-R slope
#   CLIN_IMPUTED  model on the imputed data: CLIN + FVC + C9 (pathogenic variant); missing values filled by 03_impute.R
# Override with --clin "a,b,c" (applies to both; FVC and C9 are still added for imputed runs unless --clin-imputed is given).
CLIN <- c("age_samp", "sex_female", "bulbar", "delay", "slope")
CLIN_IMPUTED_ADD <- c("fvc", "c9")
CLIN_IMPUTED <- c(CLIN, CLIN_IMPUTED_ADD)
clin_vars <- function(args, imputed = FALSE) {
  if (imputed && !is.null(args$clin_imputed) && nzchar(args$clin_imputed)) return(trimws(strsplit(args$clin_imputed, ",")[[1]]))
  base <- if (!is.null(args$clin) && nzchar(args$clin)) trimws(strsplit(args$clin, ",")[[1]]) else CLIN
  if (imputed) unique(c(base, CLIN_IMPUTED_ADD)) else base
}
# Horizons (months) for AUC, Brier, calibration and decision curves; MAIN_HORIZON for single-number summaries.
HORIZONS <- c(6, 12, 18, 24, 30, 36)
MAIN_HORIZON <- 24
# Spline model settings (decision 2026-10-15). main = the model behind the manuscript's numbers (lifelines'
# ParametricSplinePHFitter: proportional hazards, 1 internal knot at the event-time median, ridge 0.01; the Python code
# said "odds, k = 2" but lifelines ignores the scale argument). odds = the Royston-Parmar proportional-odds model with
# 2 internal knots that the Methods describe (and ENCALS uses), reported as a sensitivity analysis.
MODEL_SPECS <- list(main = list(scale = "hazard", k = 1, knot_rule = "lifelines", penalizer = 0.01),
                    odds = list(scale = "odds", k = 2, knot_rule = "flexsurv", penalizer = 0))
model_spec <- function(args) {
  m <- if (!is.null(args$model) && nzchar(args$model)) args$model else "main"
  if (!m %in% names(MODEL_SPECS)) stop("--model must be one of: ", paste(names(MODEL_SPECS), collapse = ", "), call. = FALSE)
  MODEL_SPECS[[m]]
}

# ENCALS fractional-polynomial transforms (Westeneng 2018); used by the fp variants and by the ENCALS score
fp_slope <- function(s) (s + 0.1)^-0.5
fp_delay <- function(d) (d / 10)^-0.5 + log(d / 10)
fp_age <- function(a) (a / 100)^-2
fp_fvc <- function(f) (f / 100)^-1 + (f / 100)^-0.5

# the analysis frame for a model: drop rows with a missing value in the needed columns and a non-positive time
complete_frame <- function(base, cols, time_col = "time_samp") {
  keep <- stats::complete.cases(base[, unique(c(time_col, "event", cols)), drop = FALSE]) & base[[time_col]] > 0
  base[keep, , drop = FALSE]
}

# ── anchors ──────────────────────────────────────────────────────────────────────────────────────────────────────────
# sampling: time from blood sampling to death/censoring; onset: time from symptom onset (the delay covariate carries
# the time already survived). The clinical covariates are the same four in both anchors (CLIN).
time_col_for <- function(anchor) switch(anchor, sampling = "time_samp", onset = "time_onset",
                                        stop("anchor must be 'sampling' or 'onset'", call. = FALSE))

# ── imputed datasets (written by 03_impute.R, read by 04-08) ─────────────────────────────────────────────────────────
# private/<cohort>/imputed/<variant>/imp_<i>.rds, one baseline data.frame per imputation (standard columns + key
# proteins + NfL) for the participants with a usable outcome (event known, time_samp > 0), in baseline order;
# match other frames by id. variant: "with_outcome" (Nelson-Aalen
# cumulative hazard and event in the imputation model) or "no_outcome".
# Data versions (decision 2026-10-17), all imputations WITHOUT the outcome unless "with_outcome" is asked for:
#   complete         no imputation (complete cases of each model)
#   fvc_no_outcome   only participants WITH ALSFRS-R observed; FVC (and the few missing onset sites) imputed; ALSFRS-R and
#                    slope are never imputed (imputing them absorbed GSN's effect: GSN tracks ALSFRS-R)
#   no_outcome       all participants; FVC and ALSFRS-R / slope imputed
#   with_outcome     as no_outcome with event + Nelson-Aalen in the imputation model (sensitivity only; optimistic for prediction)
# Proteins / NfL are never in the imputation model (clinical variables only); all models share the same imputed data.
IMPUTED_VARIANTS <- c("fvc_no_outcome", "no_outcome", "with_outcome")     # run order
ALL_IMPUTED_VARIANTS <- IMPUTED_VARIANTS
VARIANT_LABEL <- c(fvc_no_outcome = "imputed FVC (participants with ALSFRS-R)", no_outcome = "imputed FVC + ALSFRS-R (all participants)",
                   with_outcome = "imputed FVC + ALSFRS-R, outcome in the imputation model (sensitivity)")
CLIN_ONLY_VARIANT <- "clin_no_outcome"
clin_twin <- function(variant) paste0("clin_", variant)
# decision 2026-10-17 (later): ONE imputation per version, from the clinical variables only (no proteins / NfL in the
# imputation model); every model, with or without proteins, uses the same imputed data. So the routing is the identity.
imputed_variant_for <- function(variant, has_proteins) variant
# 08 only (decision 2026-10-17): for the adjusted associations 03 also writes "prot_<variant>", the same imputation but
# with the proteins / NfL in the imputation model (the textbook choice), so 08 can show both bracketing estimates.
prot_twin <- function(variant) paste0("prot_", variant)

# ── what to run (set in settings.R, passed by run_all.R; parse_args() applies it) ─────────────────────────────────────
#   anchors   "sampling" or "sampling,onset"
#   versions  data versions in run order: complete, imp_no_outcome, imp_with_outcome
#   extras    04 only: noslope (clinical model without slope), common (all configs on the same people), odds (odds model)
split_arg <- function(x) { x <- trimws(strsplit(as.character(x), ",")[[1]]); x[nzchar(x)] }
anchors_sel <- function(args) {
  a <- intersect(split_arg(args$anchors), c("sampling", "onset"))
  if (!length(a)) stop("--anchors must name sampling and/or onset", call. = FALSE)
  a
}
versions_sel <- function(args) {
  v <- split_arg(args$versions)
  bad <- setdiff(v, c("complete", paste0("imp_", ALL_IMPUTED_VARIANTS)))
  if (length(bad)) stop("--versions: unknown ", paste(bad, collapse = ", "), call. = FALSE)
  v
}
run_complete <- function(args) "complete" %in% versions_sel(args)
extra_on <- function(args, x) x %in% split_arg(args$extras)
imputed_dir <- function(args, variant) file.path(args$private, args$cohort, "imputed", variant)
load_imputed <- function(args, variant) {
  d <- imputed_dir(args, variant)
  f <- list.files(d, pattern = "^imp_[0-9]+\\.rds$", full.names = TRUE)
  if (!length(f)) stop("no imputed datasets in ", d, ": run 03_impute.R first", call. = FALSE)
  f <- f[order(as.integer(gsub("\\D", "", basename(f))))]
  lapply(f, readRDS)
}

# the standard arguments every script accepts
STD_ARGS <- list(cohort = "oxford", data = "", outdir = "results", private = "private", groups = "",
                 sample_filter = "none", keep_samples = "", c9_blank = "zero", jobs = 4, seed = 2026, cutoff_year = 0,
                 clin = "", clin_imputed = "", model = "main",
                 anchors = "sampling", versions = "complete,imp_fvc_no_outcome,imp_no_outcome", extras = "noslope,common,odds",
                 sample_qc = "on", qc_sd = 4, qc_min = 3, keep_short_days = 60,
                 protein_set = "")
