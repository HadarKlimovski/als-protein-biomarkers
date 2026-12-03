# find this folder: Rscript (--file), else the working directory
source(file.path((function() { a <- commandArgs(FALSE); f <- sub("^--file=", "", a[grepl("^--file=", a)]); if (length(f)) return(dirname(normalizePath(f[1]))); getwd() })(), "..", "R_helpers", "R", "common.R"))
source(file.path(ROOT, "R", "engine.R"))
# make_significance_table.R
# =========================
# One table of the gain of every protein model over the clinical model in C-index, AUC at 1 and 2 years, integrated Brier score
# (IBS, 6-36 months) and IPA, complete case and imputed (outcome not in the imputation), both cohorts, with both tests:
#   bootstrap   step 07 run with --all-combos: 1,000 resamples of the out-of-fold predictions, 95% CI and two-sided p
#   permutation step 04 run with --shuffle-cells main_all_data: the model's proteins permuted within every training fold,
#               same model refitted, 1,000 times; p = (1 + permuted copies at least as good) / 1,001
# IPA = 1 - IBS / IBS of the Kaplan-Meier null on the same participants (computed here from the data, aggregate only); with
# the null fixed, the IPA gain is the IBS gain rescaled, so its p-values equal the IBS's.
#   Rscript make_significance_table.R [--boot-dir DIR] [--perm-dir DIR] [--out FILE.csv]
suppressPackageStartupMessages(library(survival))
args <- parse_args(list(boot_dir = "../R_results_allcombos_20261111", perm_dir = "../R_results_perm1000_20261111", joint_dir = "../R_results_protein_shuffle1000_auc24_20261112",
                        out = "../R_results_cross_cohort_380/significance_bootstrap_vs_permutation.csv"))
DATA <- c(tel = "../spline_pipeline/tel/tel_aviv_cohort_353_raw.csv", oxford = "../data_oxford_release/oxford_cory_fullpanel_clinical_20261109.csv")
CFG <- c(g = "GSN", i = "IGFBP2", m = "MEGF10", gi = "GSN_IGFBP2", gm = "GSN_MEGF10", im = "IGFBP2_MEGF10", gim = "GSN_IGFBP2_MEGF10",
         nfl = "NFL", gn = "GSN_NFL", in_ = "IGFBP2_NFL", mn = "MEGF10_NFL", gin = "GSN_IGFBP2_NFL", gmn = "GSN_MEGF10_NFL",
         imn = "IGFBP2_MEGF10_NFL", ginm = "GSN_IGFBP2_MEGF10_NFL")
DAT <- c(cc = "complete", mi_no_outcome = "imp_no_outcome")
G <- seq(6, 36, by = 1)
km_ibs <- function(t, e) { s <- summary(survfit(Surv(t, e) ~ 1), times = G, extend = TRUE)$surv
  integrated_brier(t, e, matrix(rep(s, each = length(t)), nrow = length(t)), G) }
rows <- list()
for (k in names(DATA)) {
  a <- STD_ARGS; a$cohort <- k; a$data <- DATA[[k]]
  bb <- load_cohort(a, verbose = FALSE)$base
  bb <- bb[!is.na(bb$event) & !is.na(bb$time_samp) & bb$time_samp > 0, ]
  cc <- complete_frame(bb, c(clin_vars(a), KEY_PROTEINS), "time_samp")
  NULLIBS <- c(cc = km_ibs(cc$time_samp, cc$event), mi_no_outcome = km_ibs(bb$time_samp, bb$event))
  b <- utils::read.csv(file.path(args$boot_dir, k, "07_prediction_extras/bootstrap_ci.csv"), stringsAsFactors = FALSE)
  b <- b[b$anchor == "sampling" & b$mode %in% names(DAT), ]
  s <- utils::read.csv(file.path(args$perm_dir, k, "04_prediction_cv/summary.csv"), stringsAsFactors = FALSE)
  s <- s[s$anchor == "sampling" & s$transform == "raw" & s$model == "main" & s$slope == "with" & !is.na(s$shuffle_p), ]
  for (md in names(DAT)) for (m in intersect(names(CFG), unique(b$model[b$mode == md]))) for (met in c("C", "AUC_12", "AUC_24", "IBS", "IPA")) {
    src <- if (met == "IPA") "IBS" else met
    G1 <- b[b$mode == md & b$model == m & b$metric == src & b$kind == "gain", ]
    V <- b[b$mode == md & b$model == m & b$metric == src & b$kind == "value", ]
    C0 <- b[b$mode == md & b$model == "clin" & b$metric == src & b$kind == "value", ]
    pp <- s$shuffle_p[s$data == DAT[[md]] & s$config == CFG[[m]] & s$metric == src]
    if (met == "IPA") { f <- -1 / NULLIBS[[md]]; vc <- 1 - C0$estimate / NULLIBS[[md]]; vm <- 1 - V$estimate / NULLIBS[[md]]
      ge <- G1$estimate * f; gl <- min(G1$lo * f, G1$hi * f); gh <- max(G1$lo * f, G1$hi * f)
    } else { vc <- C0$estimate; vm <- V$estimate; ge <- G1$estimate; gl <- G1$lo; gh <- G1$hi }
    rows[[length(rows) + 1]] <- data.frame(cohort = k, reference = "clinical", version = md, model = m, proteins = gsub("_", " + ", sub("NFL", "NfL", CFG[[m]])),
      metric = met, n = nrow(if (md == "cc") cc else bb), clinical = vc, with_proteins = vm, gain = ge, lo = gl, hi = gh,
      p_boot = G1$p_boot, boot_sig = gl > 0 | gh < 0, p_perm = if (length(pp)) pp else NA_real_,
      perm_sig = if (length(pp)) pp < 0.05 else NA, ibs_null = NULLIBS[[md]], stringsAsFactors = FALSE)
  }
  # gains on top of clinical + NfL: bootstrap from step 07 (kind gain_vs_nfl), permutation from step 13 --joint --bases clinical_nfl
  # (the model's key proteins permuted together, NfL kept); clinical + NfL is the reference
  jf <- file.path(args$joint_dir, k, "13_protein_shuffle_joint/protein_shuffle_summary.csv")
  if (any(b$kind == "gain_vs_nfl") && file.exists(jf)) {
    J <- utils::read.csv(jf, stringsAsFactors = FALSE); J <- J[J$base == "clinical_nfl", ]
    NC <- c(gn = "GSN", in_ = "IGFBP2", mn = "MEGF10", gin = "GSN+IGFBP2", gmn = "GSN+MEGF10", imn = "IGFBP2+MEGF10", ginm = "GSN+IGFBP2+MEGF10")
    for (md in names(DAT)) for (m in intersect(names(NC), unique(b$model[b$mode == md & b$kind == "gain_vs_nfl"]))) for (met in c("C", "AUC_12", "AUC_24", "IBS", "IPA")) {
      src <- if (met == "IPA") "IBS" else met
      G1 <- b[b$mode == md & b$model == m & b$metric == src & b$kind == "gain_vs_nfl", ]
      V <- b[b$mode == md & b$model == m & b$metric == src & b$kind == "value", ]
      C0 <- b[b$mode == md & b$model == "nfl" & b$metric == src & b$kind == "value", ]
      pp <- J$p[J$version == DAT[[md]] & J$config == NC[[m]] & J$metric == src]
      if (met == "IPA") { f <- -1 / NULLIBS[[md]]; vc <- 1 - C0$estimate / NULLIBS[[md]]; vm <- 1 - V$estimate / NULLIBS[[md]]
        ge <- G1$estimate * f; gl <- min(G1$lo * f, G1$hi * f); gh <- max(G1$lo * f, G1$hi * f)
      } else { vc <- C0$estimate; vm <- V$estimate; ge <- G1$estimate; gl <- G1$lo; gh <- G1$hi }
      rows[[length(rows) + 1]] <- data.frame(cohort = k, reference = "clinical + NfL", version = md, model = m,
        proteins = paste("NfL +", gsub("\\+", " + ", NC[[m]])), metric = met, n = nrow(if (md == "cc") cc else bb), clinical = vc,
        with_proteins = vm, gain = ge, lo = gl, hi = gh, p_boot = G1$p_boot, boot_sig = gl > 0 | gh < 0,
        p_perm = if (length(pp)) pp else NA_real_, perm_sig = if (length(pp)) pp < 0.05 else NA, ibs_null = NULLIBS[[md]], stringsAsFactors = FALSE)
    }
  }
}
R <- do.call(rbind, rows)
utils::write.csv(R, args$out, row.names = FALSE)
cat(sprintf("%d rows written to %s; bootstrap significant %d, permutation significant %d (of %d with a permutation p)\n",
            nrow(R), args$out, sum(R$boot_sig), sum(R$perm_sig, na.rm = TRUE), sum(!is.na(R$perm_sig))))
print(table(bootstrap = R$boot_sig, permutation = R$perm_sig, useNA = "ifany"))
