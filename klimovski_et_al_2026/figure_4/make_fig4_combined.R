# find this folder: Rscript (--file), else the working directory
source(file.path((function() { a <- commandArgs(FALSE); f <- sub("^--file=", "", a[grepl("^--file=", a)]); if (length(f)) return(dirname(normalizePath(f[1]))); getwd() })(), "..", "R_helpers", "R", "common.R"))
# make_fig4_combined.R
# ====================
# Figure 4 proposal (12 November): three rows, the clinical model + GSN + IGFBP2 + MEGF10 only, all participants imputed
# (clinical model + FVC + C9orf72) unless --fig-version complete.
#   a  Internal validation (5 x 20-fold CV), gain over the baseline model: Tel Aviv over clinical, Oxford over clinical,
#      Oxford over clinical + NfL. Coloured bar = bootstrap 95% CI of the gain (1,000 resamples of the out-of-fold
#      predictions). Grey bar = 95% range of the gain with one protein permuted in every training fold and the other two
#      kept (1,000 permutations), for the protein whose permutation comes closest to non-significance (highest p, then the
#      smallest margin between the real model and the null), chosen per column; p = that permutation p. Until the
#      per-protein run (13_protein_shuffle --configs GSN+IGFBP2+MEGF10) exists for a cohort, the null with all three
#      proteins permuted together is drawn instead.
#   b  External validation, absolute values: the model fitted in one cohort, frozen (coefficients, spline baseline,
#      training means and SDs of the clinical covariates) and applied unchanged in the other; proteins z-scored within the
#      cohort the model is applied in. Frozen clinical model (open) and frozen clinical + three proteins (filled); bars =
#      bootstrap 95% CI (1,000 resamples of the target cohort); p = paired bootstrap p of the difference.
#   c, d  Kaplan-Meier survival from sampling by risk group of the frozen three-protein model applied in the other cohort,
#      with the source cohort's tertile cutoffs applied unchanged; numbers at risk below; HR high vs low (Cox, 95% CI).
#   Rscript make_fig4_combined.R [--sig FILE] [--perm-dir DIR] [--joint-dir DIR] [--triple-dir DIR] [--ext-dir DIR]
#                                [--fig-version imputed|complete] [--out FILE_WITHOUT_EXT]
suppressPackageStartupMessages({ library(ggplot2); library(patchwork) })
args <- parse_args(list(sig = "../R_results_cross_cohort_380/significance_bootstrap_vs_permutation.csv",
                        perm_dir = "../R_results_perm1000_20261111", joint_dir = "../R_results_protein_shuffle1000_auc24_20261112",
                        triple_dir = "../R_results_protein_shuffle1000_triple_20261112", ext_dir = "../R_results_extval_20261112",
                        fig_version = "imputed", km_groups = "risk", km_layout = "oxford", km_only = "0", null_anchor = "point", out = "../R_results_cross_cohort_380/fig4_combined"))
IMP <- args$fig_version == "imputed"
V_SIG <- if (IMP) "mi_no_outcome" else "cc"; V_DAT <- if (IMP) "imp_no_outcome" else "complete"
V_EXT <- if (IMP) "imputed_no_outcome" else "complete_case"
MET <- c(C = "C-index", AUC_24 = "AUC, 2 years", IBS = "Integrated Brier score\n(6-36 months)")
COL <- c(`Tel Aviv` = "#2A6FB0", Oxford = "#1F9A86")              # validated pair (dataviz validate_palette.js, light)
f3 <- function(x) sub("^(-?)0\\.", "\\1.", sprintf("%.3f", x))
fmt_p <- function(p) ifelse(p <= 1 / 1001 + 1e-9 | p < 0.001, "p < .001", paste("p =", f3(p)))
num_lab <- function(x) ifelse(abs(x) < 1e-12, "0", sub("^(-?)0\\.", "\\1.", format(x, trim = TRUE)))
TH <- theme_paper(8.5) + theme(strip.placement = "outside", strip.background = element_blank(),
  strip.text.x = element_text(size = 8, face = "bold", colour = PAL$ink),
  strip.text.y.left = element_text(size = 8, face = "bold", colour = PAL$ink, angle = 0, hjust = 1, vjust = 0.5),
  axis.text.y = element_text(size = 8, colour = PAL$ink), panel.grid.major.x = element_line(colour = "#ECECEC", linewidth = 0.3),
  panel.spacing.x = unit(1.2, "lines"), panel.spacing.y = unit(0.5, "lines"),
  plot.title = element_text(size = 9.5, face = "bold", colour = PAL$ink), plot.title.position = "plot", legend.position = "none")

# ── a  internal validation, relative ─────────────────────────────────────────────────────────────────────────────────
S <- utils::read.csv(args$sig, stringsAsFactors = FALSE)
MA <- c(g = "GSN", i = "IGFBP2", m = "MEGF10", gim = "GSN+IGFBP2+MEGF10")                 # over clinical
MN <- c(gn = "GSN", in_ = "IGFBP2", mn = "MEGF10", ginm = "GSN+IGFBP2+MEGF10")            # over clinical + NfL
S <- S[S$version == V_SIG & S$metric %in% names(MET) &
       ((S$reference == "clinical" & S$model %in% names(MA)) | (S$reference == "clinical + NfL" & S$model %in% names(MN))), ]
S$sec <- ifelse(S$reference == "clinical + NfL", "oxford_nfl", S$cohort)
S$set <- ifelse(S$reference == "clinical + NfL", MN[S$model], MA[S$model])
SECA <- c(tel = "Tel Aviv\nover clinical", oxford = "Oxford\nover clinical", oxford_nfl = "Oxford\nover clinical + NfL")
ROWL <- c(GSN = "+ GSN", IGFBP2 = "+ IGFBP2", MEGF10 = "+ MEGF10", `GSN+IGFBP2+MEGF10` = "+ GSN + IGFBP2 + MEGF10")
tri <- function(k, base) { f <- file.path(args$triple_dir, k, "13_protein_shuffle/protein_shuffle_summary.csv")
  if (!file.exists(f)) return(NULL); x <- utils::read.csv(f, stringsAsFactors = FALSE); x[x$version == V_DAT & x$base == base, ] }
s04 <- function(k) { x <- utils::read.csv(file.path(args$perm_dir, k, "04_prediction_cv/summary.csv"), stringsAsFactors = FALSE)
  x[x$anchor == "sampling" & x$transform == "raw" & x$model == "main" & x$slope == "with" & x$data == V_DAT, ] }
J <- utils::read.csv(file.path(args$joint_dir, "oxford/13_protein_shuffle_joint/protein_shuffle_summary.csv"), stringsAsFactors = FALSE)
J <- J[J$base == "clinical_nfl" & J$version == V_DAT, ]
S$nlo <- S$nhi <- S$pn <- S$cvg <- NA_real_; S$nsrc <- NA_character_
for (i in seq_len(nrow(S))) { x <- S[i, ]; base <- if (x$sec == "oxford_nfl") "clinical_nfl" else "clinical"
  T3 <- if (x$set == "GSN+IGFBP2+MEGF10") tri(x$cohort, base) else NULL
  if (!is.null(T3) && any(T3$metric == x$metric & nzchar(T3$protein))) {
    # three proteins: one permuted, two kept; the protein closest to non-significance
    b0 <- T3$real[T3$metric == x$metric & !nzchar(T3$protein)][1]
    t3 <- T3[T3$metric == x$metric & nzchar(T3$protein) & T3$config == "GSN+IGFBP2+MEGF10", ]
    marg <- if (x$metric == "IBS") t3$null_q025 - t3$real else t3$real - t3$null_q975
    j <- order(-t3$p, marg)[1]
    S$nlo[i] <- t3$null_q025[j] - b0; S$nhi[i] <- t3$null_q975[j] - b0; S$pn[i] <- t3$p[j]; S$nsrc[i] <- paste(t3$protein[j], "permuted")
    S$cvg[i] <- t3$real[j] - b0
  } else if (x$sec == "oxford_nfl") {                     # NfL kept, the model's protein(s) permuted
    jj <- J[J$metric == x$metric, ]; b0 <- jj$real[jj$config == "base"]; m <- jj[jj$config == x$set, ]
    S$nlo[i] <- m$null_q025 - b0; S$nhi[i] <- m$null_q975 - b0; S$pn[i] <- m$p; S$nsrc[i] <- paste(x$set, "permuted")
    S$cvg[i] <- m$real - b0
  } else {                                                # the model's protein(s) permuted
    s <- s04(x$cohort); s <- s[s$metric == x$metric, ]; b0 <- s$mean[s$config == "clinical"]; m <- s[s$config == gsub("\\+", "_", x$set), ]
    S$nlo[i] <- m$shuffle_q025 - b0; S$nhi[i] <- m$shuffle_q975 - b0; S$pn[i] <- m$shuffle_p; S$nsrc[i] <- paste(x$set, "permuted")
    S$cvg[i] <- m$mean - b0
  }
}
# null_anchor = point (default): the permutation range is placed at the same distance from the plotted point as it lies
# from the real model in the cross-validation the test uses (the point is the bootstrap estimate of the pooled out-of-fold
# predictions, which differs slightly from the cross-validated mean); null_anchor = cv: the range as computed
S$nlo_cv <- S$nlo; S$nhi_cv <- S$nhi
if (args$null_anchor == "point") { S$nlo <- S$nlo - S$cvg + S$gain; S$nhi <- S$nhi - S$cvg + S$gain }
f <- ifelse(S$metric == "IBS", -1, 1)
S$est <- S$gain * f; S$l <- pmin(S$lo * f, S$hi * f); S$h <- pmax(S$lo * f, S$hi * f)
S$nl <- pmin(S$nlo * f, S$nhi * f); S$nh <- pmax(S$nlo * f, S$nhi * f)
S$secf <- factor(SECA[S$sec], levels = SECA)
S$row <- factor(ROWL[S$set], levels = rev(ROWL))
S$met <- factor(c(C = "Δ C-index", AUC_24 = "Δ AUC, 2 years", IBS = "Reduction in integrated\nBrier score (6-36 months)")[S$metric],
                levels = c("Δ C-index", "Δ AUC, 2 years", "Reduction in integrated\nBrier score (6-36 months)"))
S$coh <- ifelse(S$cohort == "tel", "Tel Aviv", "Oxford")
S$plab <- fmt_p(S$pn)
xa <- do.call(rbind, lapply(split(S, S$met), function(x) data.frame(met = x$met[1], xp = max(x$h) * 1.06)))
S <- merge(S, xa, by = "met")
BLa <- unique(S[, c("secf", "met", "clinical")]); BLa$lab <- paste("baseline", f3(BLa$clinical))
pa <- ggplot(S, aes(y = row)) +
  geom_vline(xintercept = 0, colour = PAL$grey, linewidth = 0.4, linetype = "22") +
  geom_linerange(aes(xmin = nl, xmax = nh, y = as.numeric(row) - 0.24), colour = "#C9CDD2", linewidth = 2.6) +
  geom_errorbar(aes(xmin = l, xmax = h, colour = coh), width = 0, linewidth = 0.6, orientation = "y") +
  geom_point(aes(x = est, colour = coh), size = 2.1) +
  geom_text(aes(x = xp, label = plab), hjust = 0, size = 2.3, family = FONT, colour = PAL$grey) +
  geom_text(data = BLa, aes(x = 0, y = Inf, label = lab), hjust = -0.06, vjust = 1.2, size = 2.2, family = FONT, colour = PAL$grey) +
  facet_grid(secf ~ met, scales = "free_x", switch = "y") +
  scale_x_continuous(expand = expansion(mult = c(0.06, 0.32)), labels = num_lab) +
  scale_y_discrete(expand = expansion(add = c(0.7, 1.0))) +
  scale_colour_manual(values = COL) +
  labs(title = "a  Internal validation: gain over the baseline model", x = NULL, y = NULL) + TH

# ── b  external validation, absolute ─────────────────────────────────────────────────────────────────────────────────
DIR <- c(oxford = "Tel Aviv model\nin Oxford", tel = "Oxford model\nin Tel Aviv")
E <- do.call(rbind, lapply(names(DIR), function(k) {
  x <- utils::read.csv(file.path(args$ext_dir, k, "05_external_validation/performance_long.csv"), stringsAsFactors = FALSE)
  x <- x[x$version == V_EXT & x$anchor == "sampling" & x$clinical_set == "with_slope" & x$scaling == "locked" &
         x$method == "locked" & x$metric %in% names(MET) & x$config %in% c("clinical", "clin_GSN_IGFBP2_MEGF10"), ]
  g <- utils::read.csv(file.path(args$ext_dir, k, "05_external_validation/gain_paired_bootstrap.csv"), stringsAsFactors = FALSE)
  g <- g[g$version == V_EXT & g$anchor == "sampling" & g$clinical_set == "with_slope" & g$scaling == "locked" &
         g$config == "clin_GSN_IGFBP2_MEGF10", ]
  x$p <- ifelse(x$config == "clinical", NA, g$p_boot[match(x$metric, g$metric)])
  x$target <- k; x[, c("target", "config", "metric", "estimate", "lo", "hi", "p")] }))
E$dir <- factor(DIR[E$target], levels = DIR)
E$mod <- factor(ifelse(E$config == "clinical", "Clinical", "+ GSN + IGFBP2 + MEGF10"), levels = c("+ GSN + IGFBP2 + MEGF10", "Clinical"))
E$met <- factor(MET[E$metric], levels = MET)
E$coh <- ifelse(E$target == "oxford", "Oxford", "Tel Aviv")
E$plab <- ifelse(is.na(E$p), "", fmt_p(E$p))
xb <- do.call(rbind, lapply(split(E, E$met), function(x) data.frame(met = x$met[1], xp = max(x$hi) + 0.08 * diff(range(c(x$lo, x$hi))))))
E <- merge(E, xb, by = "met")
pb <- ggplot(E, aes(y = mod)) +
  geom_errorbar(aes(xmin = lo, xmax = hi, colour = coh), width = 0, linewidth = 0.6, orientation = "y") +
  geom_point(aes(x = estimate, colour = coh, shape = mod), size = 2.3, stroke = 0.9, fill = "white") +
  geom_text(aes(x = xp, label = plab), hjust = 0, size = 2.4, family = FONT, colour = PAL$grey) +
  facet_grid(dir ~ met, scales = "free_x", switch = "y") +
  scale_x_continuous(expand = expansion(mult = c(0.06, 0.32)), labels = num_lab) +
  scale_y_discrete(expand = expansion(add = 0.6)) +
  scale_colour_manual(values = COL) + scale_shape_manual(values = c(`Clinical` = 21, `+ GSN + IGFBP2 + MEGF10` = 16)) +
  labs(title = "b  External validation: frozen model applied in the other cohort", x = NULL, y = NULL) + TH

# ── c, d  KM by risk group of the frozen three-protein model, source-cohort tertiles ─────────────────────────────────
# km_groups = risk: fixed thresholds of the frozen model's predicted risk of death by 2 years (05 --risk-cuts, default 40%
# and 70%), the same in both cohorts; km_groups = fixed: the source cohort's tertile cutoffs of the linear predictor
grp_lab <- function(KMG) if (KMG == "risk") c(`0` = "< 40%", `1` = "40-70%", `2` = "> 70%") else
  c(`0` = "Low risk", `1` = "Intermediate risk", `2` = "High risk")
km_panel <- function(k, title, KMG) {
  GRP <- grp_lab(KMG); GCOL <- setNames(c(PAL$low, PAL$mid, PAL$high), GRP)
  d <- file.path(args$ext_dir, k, "05_external_validation")
  if (!file.exists(file.path(d, "km_curves.csv")))                     # preview while step 05 is still running
    return(ggplot() + annotate("text", x = 0, y = 0, label = "KM curves still running", family = FONT, colour = PAL$grey) +
           labs(title = title) + theme_void(base_family = FONT) + theme(plot.title = element_text(size = 9.5, face = "bold")))
  K <- utils::read.csv(file.path(d, "km_curves.csv"), stringsAsFactors = FALSE)
  K <- K[K$version == V_EXT & K$config == "clin_GSN_IGFBP2_MEGF10" & K$cutoffs == KMG, ]
  A <- utils::read.csv(file.path(d, "km_at_risk.csv"), stringsAsFactors = FALSE)
  A <- A[A$version == V_EXT & A$config == "clin_GSN_IGFBP2_MEGF10" & A$cutoffs == KMG, ]
  R <- utils::read.csv(file.path(d, "risk_groups.csv"), stringsAsFactors = FALSE)
  R <- R[R$version == V_EXT & R$anchor == "sampling" & R$clinical_set == "with_slope" & R$config == "clin_GSN_IGFBP2_MEGF10" &
         R$scaling == "locked" & grepl(if (KMG == "risk") "^fixed predicted" else "^fixed \\(", R$cutoffs), ][1, ]
  K$grp <- factor(GRP[as.character(K$group)], levels = GRP); A$grp <- factor(GRP[as.character(A$group)], levels = rev(GRP))
  K <- K[K$time <= 60, ]
  hr <- sprintf("HR high vs low %.2f (%.2f-%.2f)", as.numeric(R$hr_high_vs_low), as.numeric(R$hr_high_vs_low_lo), as.numeric(R$hr_high_vs_low_hi))
  p <- ggplot(K, aes(time, surv, colour = grp)) +
    geom_step(linewidth = 0.7) +
    annotate("text", x = 60, y = 0.97, label = hr, hjust = 1, size = 2.5, family = FONT, colour = PAL$ink) +
    scale_x_continuous(limits = c(0, 60), breaks = seq(0, 60, 12), expand = expansion(mult = c(0.01, 0.02))) +
    scale_y_continuous(limits = c(0, 1), labels = function(x) paste0(100 * x, "%"), expand = expansion(mult = c(0, 0.02))) +
    scale_colour_manual(values = GCOL, name = if (KMG == "risk") "Predicted risk of death by 2 years" else NULL) +
    labs(title = title, x = "Months from sampling", y = "Survival") +
    theme_paper(8.5) + theme(legend.position = c(0.02, 0.03), legend.justification = c(0, 0), legend.background = element_blank(),
                             legend.key.width = unit(1, "lines"), legend.text = element_text(size = 7.5), legend.title = element_text(size = 7.5, colour = PAL$ink),
                             panel.grid.major.y = element_line(colour = "#ECECEC", linewidth = 0.3),
                             plot.title = element_text(size = 9.5, face = "bold", colour = PAL$ink), plot.title.position = "plot")
  tab <- ggplot(A, aes(time, grp, label = n_risk, colour = grp)) + geom_text(size = 2.4, family = FONT) +
    scale_x_continuous(limits = c(0, 60), breaks = seq(0, 60, 12), expand = expansion(mult = c(0.01, 0.02))) +
    scale_colour_manual(values = GCOL, guide = "none") + labs(x = NULL, y = NULL, title = "Number at risk") +
    coord_cartesian(clip = "off") + theme_void(base_family = FONT) + theme(axis.text.y = element_text(size = 7.5, colour = PAL$ink, hjust = 1, margin = margin(r = 10)),
                                           plot.title = element_text(size = 7.5, colour = PAL$grey, hjust = 0))
  p / tab + plot_layout(heights = c(4, 1))
}
# c and d: the Tel Aviv model in Oxford, grouped by the Tel Aviv tertile cutoffs (c) and by fixed predicted 2-year risk (d).
# --km-layout both_ways: c Tel Aviv model in Oxford, d Oxford model in Tel Aviv, both by --km-groups.
if (args$km_layout == "both_ways") {
  pc <- km_panel("oxford", "c  Tel Aviv model in Oxford", args$km_groups)
  pd <- km_panel("tel", "d  Oxford model in Tel Aviv", args$km_groups)
} else if (args$km_layout == "tel") {
  pc <- km_panel("tel", "a  Oxford model in Tel Aviv, Oxford tertile cutoffs", "fixed")
  pd <- km_panel("tel", "b  Oxford model in Tel Aviv, fixed predicted risk", "risk")
} else {
  pc <- km_panel("oxford", "c  Tel Aviv model in Oxford, Tel Aviv tertile cutoffs", "fixed")
  pd <- km_panel("oxford", "d  Tel Aviv model in Oxford, fixed predicted risk", "risk")
}

bottom <- wrap_elements(full = wrap_plots(wrap_elements(full = pc), wrap_elements(full = pd), ncol = 2, widths = c(1, 1)))
if (args$km_only == "1") { save_plot(bottom, args$out, width = 9, height = 3.9); cat("written", args$out, "\n"); quit(save = "no") }
fig <- pa / pb / bottom + plot_layout(heights = c(3.3, 1.6, 2.4))
save_plot(fig, args$out, width = 9, height = 11.5)
utils::write.csv(S[, c("sec", "set", "metric", "clinical", "with_proteins", "gain", "lo", "hi", "cvg", "nlo_cv", "nhi_cv", "nlo", "nhi", "pn", "nsrc")], paste0(args$out, "_a.csv"), row.names = FALSE)
utils::write.csv(E[, c("target", "config", "metric", "estimate", "lo", "hi", "p")], paste0(args$out, "_b.csv"), row.names = FALSE)
cat("written", args$out, "\n")
