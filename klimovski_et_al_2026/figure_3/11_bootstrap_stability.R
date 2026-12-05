# find this folder: Rscript (--file), RStudio "Source" (source() keeps the path), RStudio editor, else the working directory
source(file.path((function() { a <- commandArgs(FALSE); f <- sub("^--file=", "", a[grepl("^--file=", a)]); if (length(f)) return(dirname(normalizePath(f[1]))); for (i in rev(seq_len(sys.nframe()))) { o <- sys.frame(i)$ofile; if (!is.null(o)) return(dirname(normalizePath(o))) }; if (requireNamespace("rstudioapi", quietly = TRUE) && rstudioapi::isAvailable()) { p <- rstudioapi::getSourceEditorContext()$path; if (nzchar(p)) return(dirname(normalizePath(p))) }; getwd() })(), "..", "R_helpers", "R", "common.R"))
# 11_bootstrap_stability.R
# ========================
# What I do
#   Stability selection for the proteome-wide screen (Meinshausen & Buehlmann 2010). I draw --boot bootstrap samples of
#   the participants (with replacement) and in each one repeat the screen used for the manuscript: one Cox model per
#   protein, survival from sampling, adjusted for age at onset and sex (--adjust age_sex, the default) or unadjusted
#   (--adjust none; written to 11_bootstrap_stability_unadjusted/). Proteins are z-scored once on the analysis set, so
#   every HR is per SD of that cohort, the same SD in every resample and in the full data. Per
#   protein I report how often it passes FDR < 0.05 (BH over all proteins of that resample), how often it is among the
#   top 10 / top 20 by p, how often the HR points the same way as in the full data, and the bootstrap median and 2.5-97.5%
#   range of the HR. The full-data HR is reported next to it.
#
# Reviewer points
#   Reviewer 2 D (selection of the candidates before cross-validation): together with 10_nested_selection this shows how
#   reproducibly GSN, IGFBP2 and MEGF10 come out of the screen when the sample changes.
#
# Usage
#   Rscript 11_bootstrap_stability.R --cohort tel --data <file> [--boot 1000] [--jobs 10] [--outdir results]
#   Needs the full protein panel (skipped with fewer than MIN_PROTEOME protein columns).
#
# Outputs (results/<cohort>/11_bootstrap_stability/, aggregate only)
#   stability.csv            per protein: full-data HR (95% CI) and p, % resamples FDR < 0.05, % top 10, % top 20,
#                            % same direction, bootstrap median HR and 2.5-97.5% range, median rank
#   fig_stability            selection frequency (FDR < 0.05) against bootstrap median HR, key proteins labelled
#   report.txt
suppressPackageStartupMessages({ library(survival); library(ggplot2) })
source(file.path(ROOT, "R", "engine.R"))
args <- parse_args(c(STD_ARGS, list(boot = 1000, perms = 0, perm_boot = 200, adjust = "age_sex")), flags = c("quick"))
if (isTRUE(args$quick)) { args$boot <- 20; args$perms <- min(args$perms, 2) }
t_start <- Sys.time()
ADJUST <- match.arg(tolower(args$adjust), c("age_sex", "none"))
ADJ_LAB <- if (ADJUST == "none") "unadjusted" else "age at onset + sex"
od <- out_dir(args, if (ADJUST == "none") "11_bootstrap_stability_unadjusted" else "11_bootstrap_stability")
say("== 11_bootstrap_stability: proteome-wide screen repeated in bootstrap samples ==")
res <- load_cohort(args)
base <- res$base
prot <- res$proteins
NOT_PROTEIN <- c("FVC", "BMI", "ALSFRS", "ALSFRS_SCORE", "AGE", "SEX")
prot <- prot[!toupper(prot) %in% NOT_PROTEIN]
RUN <- length(prot) >= MIN_PROTEOME
if (!RUN) say(sprintf("SKIPPED: only %d protein columns; stability selection needs the full panel (>= %d).", length(prot), MIN_PROTEOME))
if (RUN) {   # closed at the end of the script
ADJ_SET <- c("age_onset", "sex_female")   # same participants for both screens
ADJ <- if (ADJUST == "none") character() else ADJ_SET
d <- base[!is.na(base$event) & !is.na(base$time_samp) & base$time_samp > 0 & stats::complete.cases(base[, ADJ_SET]), , drop = FALSE]
P <- as.matrix(d[, prot, drop = FALSE]); storage.mode(P) <- "double"
keep <- colMeans(is.na(P)) <= 0.1
P <- P[, keep, drop = FALSE]
P <- scale(P)   # z-score once on the analysis set (per-cohort SD); NA kept
say(sprintf("screen: %s", ADJ_LAB))
say(sprintf("%s: %d participants, %d deaths; %d proteins with <= 10%% missing values; %d bootstrap samples", args$cohort, nrow(d),
            sum(d$event), ncol(P), args$boot))
Y <- survival::Surv(d$time_samp, d$event)
A <- as.matrix(d[, ADJ, drop = FALSE]); storage.mode(A) <- "double"
ctrl <- survival::coxph.control()

screen <- function(idx, Pm = P) {
  y <- Y[idx]; a <- A[idx, , drop = FALSE]
  out <- matrix(NA_real_, ncol(Pm), 2, dimnames = list(colnames(Pm), c("beta", "p")))
  st <- rep(1, length(idx))
  for (j in seq_len(ncol(Pm))) {
    x <- Pm[idx, j]
    ok <- !is.na(x)
    if (sum(ok) < 30) next
    z <- x[ok]
    fit <- tryCatch(survival::coxph.fit(cbind(z, a[ok, , drop = FALSE]), y[ok], strata = NULL, offset = NULL,
                                        init = NULL, control = ctrl, weights = NULL, method = "efron", rownames = NULL),
                    error = function(e) NULL)
    if (is.null(fit) || !is.finite(fit$coefficients[1])) next
    se <- sqrt(fit$var[1, 1])
    if (!is.finite(se) || se == 0) next
    out[j, ] <- c(fit$coefficients[1], 2 * stats::pnorm(-abs(fit$coefficients[1] / se)))
  }
  out
}
full <- screen(seq_len(nrow(d)))
set.seed(args$seed)
idx_list <- lapply(seq_len(args$boot), function(b) sample.int(nrow(d), nrow(d), replace = TRUE))
engine_plan(args$jobs)
t0 <- Sys.time()
boot_stats <- function(ix, Pm) {
  s <- screen(ix, Pm)
  q <- stats::p.adjust(s[, "p"], "BH")
  rk <- rank(s[, "p"], na.last = "keep", ties.method = "first")
  cbind(beta = s[, "beta"], fdr = q, rank = rk)
}
boots <- .run_tasks(idx_list, function(ix) {
  s <- screen(ix)
  q <- stats::p.adjust(s[, "p"], "BH")
  rk <- rank(s[, "p"], na.last = "keep", ties.method = "first")
  cbind(beta = s[, "beta"], fdr = q, rank = rk)
}, args$jobs)
say(sprintf("%d bootstrap screens in %.1f min", length(boots), as.numeric(difftime(Sys.time(), t0, units = "mins"))))
B <- simplify2array(boots)                      # proteins x 3 x boot
beta_b <- B[, "beta", ]; fdr_b <- B[, "fdr", ]; rank_b <- B[, "rank", ]
full_dir <- sign(full[, "beta"])
q_full <- stats::p.adjust(full[, "p"], "BH")
# full-data CI from a coxph on the full data for the reported proteins only (exact SE)
stab <- data.frame(protein = colnames(P),
  hr_full = exp(full[, "beta"]), p_full = signif(full[, "p"], 3), fdr_full = signif(q_full, 3),
  pct_fdr05 = round(100 * rowMeans(fdr_b < 0.05, na.rm = TRUE), 1),
  pct_top10 = round(100 * rowMeans(rank_b <= 10, na.rm = TRUE), 1),
  pct_top20 = round(100 * rowMeans(rank_b <= 20, na.rm = TRUE), 1),
  pct_same_direction = round(100 * rowMeans(sign(beta_b) == full_dir, na.rm = TRUE), 1),
  hr_boot_median = exp(apply(beta_b, 1, stats::median, na.rm = TRUE)),
  hr_boot_lo = exp(apply(beta_b, 1, stats::quantile, 0.025, na.rm = TRUE)),
  hr_boot_hi = exp(apply(beta_b, 1, stats::quantile, 0.975, na.rm = TRUE)),
  median_rank = apply(rank_b, 1, stats::median, na.rm = TRUE),
  n_boot = rowSums(!is.na(beta_b)), stringsAsFactors = FALSE)
for (cc in c("hr_full", "hr_boot_median", "hr_boot_lo", "hr_boot_hi")) stab[[cc]] <- round(stab[[cc]], 3)
stab <- stab[order(-stab$pct_fdr05, stab$median_rank), ]
write_agg(stab, file.path(od, "stability.csv"), count_cols = character())
say("")
say("top 20 by selection frequency (FDR < 0.05 in the resample):")
say(paste(capture.output(print(utils::head(stab[, c("protein", "hr_full", "pct_fdr05", "pct_top10", "pct_same_direction",
                                                    "hr_boot_median", "hr_boot_lo", "hr_boot_hi", "median_rank")], 20), row.names = FALSE)), collapse = "\n"))
key <- c(KEY_PROTEINS, "NEFL")
say("")
say("key proteins:")
say(paste(capture.output(print(stab[stab$protein %in% key, c("protein", "hr_full", "pct_fdr05", "pct_top10", "pct_same_direction",
                                                             "hr_boot_median", "hr_boot_lo", "hr_boot_hi", "median_rank")], row.names = FALSE)), collapse = "\n"))
say(sprintf("proteins selected (FDR < 0.05) in >= 80%% of resamples: %d; >= 50%%: %d", sum(stab$pct_fdr05 >= 80), sum(stab$pct_fdr05 >= 50)))

# permutation null: protein rows shuffled jointly (protein correlations and the age / sex - survival link kept, any
# protein - survival link broken); the same bootstrap screen; per permutation the highest selection frequency reached
NULL_THR <- NA
if (args$perms > 0) {
  t0 <- Sys.time()
  set.seed(args$seed + 1)
  # each permutation needs only the noise ceiling, so it uses the first perm_boot resamples (fewer resamples add a
  # little binomial noise, which raises the null maximum slightly: the threshold errs on the strict side)
  idx_perm <- idx_list[seq_len(min(as.integer(args$perm_boot), length(idx_list)))]
  nul <- list()
  for (k in seq_len(args$perms)) {
    Pp <- P[sample.int(nrow(P)), , drop = FALSE]
    bb <- simplify2array(.run_tasks(idx_perm, function(ix) boot_stats(ix, Pp), args$jobs))
    f05 <- 100 * rowMeans(bb[, "fdr", ] < 0.05, na.rm = TRUE)
    t10 <- 100 * rowMeans(bb[, "rank", ] <= 10, na.rm = TRUE)
    t20 <- 100 * rowMeans(bb[, "rank", ] <= 20, na.rm = TRUE)
    nul[[k]] <- data.frame(perm = k, n_boot = length(idx_perm), max_pct_fdr05 = max(f05), max_pct_top10 = max(t10), max_pct_top20 = max(t20),
                           n_over_50 = sum(f05 >= 50), mean_selected_per_resample = round(sum(f05) / 100, 2))
  }
  NUL <- do.call(rbind, nul)
  write_agg(NUL, file.path(od, "permutation_null.csv"), count_cols = character())
  NULL_THR <- unname(stats::quantile(NUL$max_pct_fdr05, 0.95))
  say("")
  say(sprintf("permutation null: %d permutations x %d bootstraps in %.1f min", args$perms, length(idx_perm), as.numeric(difftime(Sys.time(), t0, units = "mins"))))
  say(sprintf("  highest selection frequency (FDR < 0.05) of any protein under the null: median %.1f%%, 95th percentile %.1f%%, max %.1f%%",
              stats::median(NUL$max_pct_fdr05), NULL_THR, max(NUL$max_pct_fdr05)))
  say(sprintf("  same for top 10: 95th percentile %.1f%%; top 20: %.1f%%", stats::quantile(NUL$max_pct_top10, 0.95), stats::quantile(NUL$max_pct_top20, 0.95)))
  say(sprintf("  proteins above the null threshold (%.1f%%): %d -- %s", NULL_THR, sum(stab$pct_fdr05 > NULL_THR),
              paste(stab$protein[stab$pct_fdr05 > NULL_THR], collapse = ", ")))
  stab$above_null <- stab$pct_fdr05 > NULL_THR
  write_agg(stab, file.path(od, "stability.csv"), count_cols = character())
}

# figure: selection frequency vs bootstrap median HR
pl <- stab
THR <- if (is.na(NULL_THR)) 80 else NULL_THR
pl$grp <- ifelse(pl$protein %in% key, "key", ifelse(pl$pct_fdr05 > THR, "stable", "other"))
lab <- pl[pl$grp != "other" | pl$pct_fdr05 >= 60, ]
p <- ggplot(pl, aes(hr_boot_median, pct_fdr05)) +
  geom_hline(yintercept = THR, linetype = "dashed", colour = PAL$null, linewidth = 0.4) +
  geom_vline(xintercept = 1, colour = PAL$null, linewidth = 0.4) +
  geom_point(data = pl[pl$grp == "other", ], colour = "#c9c9c4", size = 1.1) +
  geom_point(data = pl[pl$grp == "stable", ], colour = PAL$blue, size = 2) +
  geom_point(data = pl[pl$grp == "key", ], colour = PAL$high, size = 2.6) +
  geom_text(data = lab[lab$grp != "other", ], aes(label = protein), size = 2.6, family = FONT, colour = PAL$ink,
            vjust = ifelse(seq_len(sum(lab$grp != "other")) %% 2 == 0, 1.9, -0.8)) +
  geom_text(data = lab[lab$grp == "other", ], aes(label = protein), size = 2.4, family = FONT, colour = PAL$grey, vjust = -0.8, check_overlap = TRUE) +
  scale_x_log10() + scale_y_continuous(limits = c(0, 105), breaks = seq(0, 100, 20)) +
  labs(x = paste0("Bootstrap median HR per SD (log scale), ", ADJ_LAB), y = "Resamples with FDR < 0.05 (%)",
       title = sprintf("Stability of the proteome-wide screen, %s (%d bootstrap samples)", c(tel = "Tel Aviv", oxford = "Oxford")[[tolower(args$cohort)]], args$boot),
       subtitle = if (is.na(NULL_THR)) "Red: GSN, IGFBP2, MEGF10 (and NfL where measured); blue: other proteins selected in > 80% of resamples; dashed: 80%" else
         sprintf("Dashed: permutation null (95th percentile of the best null protein, %d permutations) = %.1f%%. Red: GSN, IGFBP2, MEGF10; blue: other proteins above it", args$perms, NULL_THR)) +
  theme_paper(9) + theme(plot.subtitle = element_text(size = 7.5, colour = PAL$grey))
save_plot(p, file.path(od, "fig_stability"), width = 7.5, height = 5)

# ── selection rules: Meinshausen-Buehlmann bound, spline knee, permutation null ─────────────────────────────────────
coh_lab <- c(tel = "Tel Aviv", oxford = "Oxford")[[tolower(args$cohort)]]
rules <- list()
# 1 Meinshausen & Buehlmann (2010): top q per resample, threshold pi = (q^2 / p + 1) / 2 gives E(false selections) <= 1
q_mb <- 20; p_mb <- nrow(stab); pi_mb <- (q_mb^2 / p_mb + 1) / 2
MB_OK <- pi_mb <= 1   # the bound needs q^2 < p (here p > 400 proteins); with a small panel the rule is not applicable
if (MB_OK) rules$mb_q20_ev1 <- stab$protein[stab$pct_top20 / 100 >= pi_mb] else
  say(sprintf("Meinshausen-Buehlmann rule not applicable: p = %d proteins, q = %d needs p > %d", p_mb, q_mb, q_mb^2))
if (MB_OK) {
mb <- utils::head(stab[order(-stab$pct_top20), ], 15)
mb$protein_f <- factor(mb$protein, rev(mb$protein))
mb$grp <- ifelse(mb$protein %in% key, "GSN, IGFBP2, MEGF10", ifelse(mb$pct_top20 / 100 >= pi_mb, "Other, selected", "Not selected"))
pmb <- ggplot(mb, aes(pct_top20, protein_f, fill = grp)) +
  geom_col(width = 0.7) +
  geom_vline(xintercept = 100 * pi_mb, linetype = "dashed", colour = PAL$ink, linewidth = 0.5) +
  annotate("text", x = 100 * pi_mb + 1, y = 1.2, hjust = 0, size = 2.7, family = FONT, colour = PAL$ink,
           label = sprintf("pi = %.1f%%: E(V) <= 1", 100 * pi_mb)) +
  scale_fill_manual(values = c("GSN, IGFBP2, MEGF10" = PAL$high, "Other, selected" = PAL$blue, "Not selected" = "#c9c9c4"), name = NULL) +
  scale_x_continuous(limits = c(0, 100), expand = c(0, 0)) +
  labs(x = sprintf("Bootstrap resamples in which the protein is among the top %d of the screen (%%)", q_mb), y = NULL,
       title = sprintf("Stability selection (Meinshausen & Buehlmann), %s", coh_lab),
       subtitle = sprintf("%d bootstrap samples; top q = %d per resample; p = %d proteins; threshold pi = (q^2/p + 1)/2 for at most 1 expected false selection",
                          args$boot, q_mb, p_mb)) +
  theme_paper(9) + theme(legend.position = "top", plot.subtitle = element_text(size = 7.5, colour = PAL$grey))
save_plot(pmb, file.path(od, "fig_mb_selection"), width = 7.5, height = 4.6)
}   # MB_OK

# 2 spline: selection frequency (FDR < 0.05) against |log HR|, smoothing spline on the logit scale; upper knee = most
#   negative curvature above the inflection (where the curve flattens towards 100%)
sp <- stab
sp$ax <- abs(log(sp$hr_boot_median)); sp$y <- sp$pct_fdr05
sp <- sp[is.finite(sp$ax) & !is.na(sp$y), ]
fitl <- stats::smooth.spline(sp$ax, stats::qlogis(pmin(pmax(sp$y, 0.5), 99.5) / 100), df = 6)
pf <- function(x) 100 * stats::plogis(stats::predict(fitl, x)$y)
g <- seq(min(sp$ax), max(sp$ax), length.out = 4000)
f <- pf(g)
d1 <- c(NA, diff(f) / diff(g))
d1s <- as.numeric(stats::filter(d1, rep(1 / 41, 41), sides = 2)); d2s <- c(NA, diff(d1s) / diff(g))
infl <- g[which.max(d1s)]
up <- g[g > infl][which.min(d2s[g > infl])]
KNEE_OK <- length(up) == 1 && is.finite(up)   # no upper knee when the fitted curve never flattens (e.g. a small panel)
if (!KNEE_OK) { up <- max(g); say("spline knee: no upper knee (the fitted curve does not flatten); the knee rule selects nothing") }
rules$spline_knee <- if (KNEE_OK) sp$protein[sp$ax >= up] else character(0)
say("")
say(sprintf("spline: inflection |log HR| %.3f (HR %.2f / %.2f, fitted %.0f%%); upper knee |log HR| %.3f (HR %.2f / %.2f, fitted %.0f%%)",
            infl, exp(-infl), exp(infl), pf(infl), up, exp(-up), exp(up), pf(up)))
sp$grp <- ifelse(sp$protein %in% key, "key", ifelse(sp$ax >= up, "beyond", "other"))
hl <- sp[sp$grp != "other", c("protein", "ax", "y", "grp")]
hl <- hl[order(-hl$y), ]
# labels alternate left / right of their point to avoid the cluster near the knee
side <- rep(c(1, 0), length.out = nrow(hl))
hl$hj <- side; hl$lx <- hl$ax + ifelse(side == 1, -0.012, 0.012); hl$ly <- hl$y + rep(c(5, -5), length.out = nrow(hl))
hl$sx <- hl$lx + ifelse(side == 1, 0.002, -0.002)
glab <- sp[sp$grp == "other" & sp$y >= 60 & sp$y < 78, ]
psp <- ggplot(sp, aes(ax, y)) +
  geom_vline(xintercept = infl, linetype = "dotted", colour = PAL$grey, linewidth = 0.4) +
  geom_vline(xintercept = up, linetype = "dashed", colour = PAL$ink, linewidth = 0.5) +
  geom_point(data = sp[sp$grp == "other", ], colour = "#c9c9c4", size = 1.1) +
  geom_line(data = data.frame(ax = g, y = f), colour = PAL$grey, linewidth = 0.7) +
  geom_point(data = sp[sp$grp == "beyond", ], colour = PAL$blue, size = 2) +
  geom_point(data = sp[sp$grp == "key", ], colour = PAL$high, size = 2.6) +
  geom_segment(data = hl, aes(x = ax, y = y, xend = sx, yend = ly), colour = PAL$grey, linewidth = 0.25) +
  geom_text(data = hl, aes(x = lx, y = ly, label = protein, hjust = hj), size = 2.7, family = FONT, colour = PAL$ink) +
  geom_text(data = glab, aes(label = protein), size = 2.3, family = FONT, colour = PAL$grey, vjust = -0.9, check_overlap = TRUE) +
  annotate("text", x = infl, y = 35, label = sprintf("inflection\n|log HR| %.2f", infl), size = 2.4, family = FONT, colour = PAL$grey, hjust = 1.05, vjust = 1) +
  annotate("text", x = up, y = 35, label = sprintf("upper knee\n|log HR| %.2f (%.0f%%)", up, pf(up)), size = 2.4, family = FONT, colour = PAL$ink, hjust = -0.05, vjust = 1) +
  scale_y_continuous(limits = c(0, 105), breaks = seq(0, 100, 20)) +
  labs(x = paste0("|log HR| per SD (bootstrap median), ", ADJ_LAB), y = "Resamples with FDR < 0.05 (%)",
       title = sprintf("Selection frequency against effect size, %s (%d bootstrap samples)", coh_lab, args$boot),
       subtitle = "Grey line: smoothing spline (df 6, logit scale). Dashed: upper knee (curve flattens). Red: GSN, IGFBP2, MEGF10; blue: other proteins beyond the knee") +
  theme_paper(9) + theme(plot.subtitle = element_text(size = 7.5, colour = PAL$grey))
save_plot(psp, file.path(od, "fig_spline_selection"), width = 7.5, height = 5)

# 3 permutation null (when run)
if (!is.na(NULL_THR)) rules$permutation_null <- stab$protein[stab$pct_fdr05 > NULL_THR]
RULES_OUT <- do.call(rbind, lapply(names(rules), function(r) data.frame(rule = r, n_selected = length(rules[[r]]),
  proteins = paste(rules[[r]], collapse = ", "), key_proteins_selected = paste(intersect(rules[[r]], key), collapse = ", "),
  threshold = switch(r, mb_q20_ev1 = sprintf("top 20 in >= %.1f%% of resamples", 100 * pi_mb),
                     spline_knee = if (KNEE_OK) sprintf("|log HR| >= %.3f (spline upper knee)", up) else "no upper knee (curve does not flatten)",
                     permutation_null = sprintf("FDR < 0.05 in > %.1f%% of resamples", NULL_THR)), stringsAsFactors = FALSE)))
write_agg(RULES_OUT, file.path(od, "selection_rules.csv"), count_cols = character())
say("selection rules:")
for (i in seq_len(nrow(RULES_OUT))) say(sprintf("  %-17s %-42s %2d: %s", RULES_OUT$rule[i], RULES_OUT$threshold[i], RULES_OUT$n_selected[i], RULES_OUT$proteins[i]))
say(sprintf("11_bootstrap_stability finished in %.1f min (%d workers)", as.numeric(difftime(Sys.time(), t_start, units = "mins")), args$jobs))
}   # RUN
write_log(file.path(od, "report.txt"))
end_script(0)
