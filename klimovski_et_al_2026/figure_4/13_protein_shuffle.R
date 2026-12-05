# find this folder: Rscript (--file), RStudio "Source" (source() keeps the path), RStudio editor, else the working directory
source(file.path((function() { a <- commandArgs(FALSE); f <- sub("^--file=", "", a[grepl("^--file=", a)]); if (length(f)) return(dirname(normalizePath(f[1]))); for (i in rev(seq_len(sys.nframe()))) { o <- sys.frame(i)$ofile; if (!is.null(o)) return(dirname(normalizePath(o))) }; getwd() })(), "..", "R_helpers", "R", "common.R"))
source(file.path(ROOT, "R", "engine.R"))
# 13_protein_shuffle.R
# ====================
# What I do
#   The per-protein permutation test of the supplementary figure (decision 2026-11-11). For every model that adds key
#   proteins to the clinical model (every subset of GSN, IGFBP2, MEGF10; with NfL also every subset on top of clinical +
#   NfL), I permute ONE protein at a time across participants inside every training fold, refit the same model and
#   evaluate it on the untouched test fold, 100 times. The other proteins of the model stay as they are. So the p-value
#   says whether that protein adds information to THAT model, beyond the clinical covariates and the other proteins:
#     p = (1 + permuted copies with a C-index at least as high as the real model) / (1 + permutations); floor 1/101.
#   Same folds (keyed by participant ID, 5 repeats x 20 folds, seed 2026), model (main spec), covariates and data as
#   04_prediction_cv.R, so the real model's C-index equals 04's. Survival from sampling.
#   Data versions: complete case, and the imputed version(s) of --versions (03_impute.R output in --private; the protein
#   models read the parent variant, as in 04). Imputed: every imputed dataset is run with the same folds and the same
#   permutations; the C-index of the real model and of each permuted copy is averaged over the imputations, then the
#   p-value is formed.
#
# Outputs (results/<cohort>/13_protein_shuffle/, aggregate only)
#   protein_shuffle_summary.csv   version, base (clinical / clinical + NfL), config, shuffled protein, n, events, real
#                                 C, base-model C, permutation mean / 2.5% / 97.5%, p
#   protein_shuffle_null.csv      the permuted C-index per permutation (for the figure)
#   report.txt
#   Rscript 13_protein_shuffle.R --cohort tel --data FILE --outdir DIR --private DIR [--shuffles 100] [--jobs 10]
#                                [--versions complete,imp_no_outcome] [--metrics C,AUC_12,IBS] [--bases clinical,clinical_nfl] [--configs GSN+IGFBP2+MEGF10] [--joint]
#   --joint (decision 2026-11-11): permute ALL key proteins of a model together (the base, e.g. NfL, left as it is), one null
#           per model; answers "do the proteins add to the base model?" (e.g. on top of clinical + NfL). Written to
#           13_protein_shuffle_joint/. Without it: one protein at a time, as above.
suppressPackageStartupMessages({ library(survival) })
args <- parse_args(c(STD_ARGS, list(folds = 20, repeats = 5, shuffles = 100, metrics = "C", bases = "", configs = "")), flags = c("quick", "joint"))
METS <- split_arg(args$metrics)
t_start <- Sys.time()
res <- load_cohort(args)
od <- out_dir(args, if (isTRUE(args$joint)) "13_protein_shuffle_joint" else "13_protein_shuffle")
base <- res$base
tc <- "time_samp"
spec <- model_spec(args)
CLINV <- clin_vars(args); CLINV_MI <- clin_vars(args, imputed = TRUE)
usable <- function(df) df[!is.na(df$event) & !is.na(df[[tc]]) & df[[tc]] > 0, , drop = FALSE]
ids_all <- sort(unique(base$id[!is.na(base$event)]))
MASTER <- make_folds(length(ids_all), args$folds, args$repeats, args$seed); rownames(MASTER) <- ids_all
fold_for <- function(ids) { M <- unname(MASTER[match(ids, rownames(MASTER)), , drop = FALSE]); storage.mode(M) <- "integer"; M }
has_col <- function(v) v %in% names(base) && sum(!is.na(base[[v]])) >= 20
KEYS <- KEY_PROTEINS[vapply(KEY_PROTEINS, has_col, logical(1))]
BASES <- list(clinical = character()); if (has_col(NFL)) BASES$clinical_nfl <- NFL
if (nzchar(args$bases)) BASES <- BASES[intersect(names(BASES), split_arg(args$bases))]
subsets <- unlist(lapply(seq_along(KEYS), function(k) utils::combn(KEYS, k, simplify = FALSE)), recursive = FALSE)
# --configs GSN+IGFBP2+MEGF10[,...]: run only these protein sets (default: every subset)
if (nzchar(args$configs)) subsets <- Filter(function(S) paste(S, collapse = "+") %in% split_arg(args$configs), subsets)
vers <- intersect(split_arg(args$versions), c("complete", "imp_no_outcome", "imp_fvc_no_outcome", "imp_with_outcome"))
say("")
say(sprintf("== 13_protein_shuffle: %s inside every model; %d permutations; %d repeats x %d folds; metrics %s ==",
            if (isTRUE(args$joint)) "all key proteins of the model permuted together (base kept)" else "each key protein permuted on its own",
            args$shuffles, args$repeats, args$folds, paste(METS, collapse = ", ")))
say("versions: ", paste(vers, collapse = ", "), "; bases: ", paste(names(BASES), collapse = ", "))
DATA <- list()
for (v in vers) DATA[[v]] <- if (v == "complete") list(usable(base)) else lapply(load_imputed(args, sub("^imp_", "", v)), usable)
jobs <- list(); refs <- list()
for (v in vers) for (bn in names(BASES)) {
  clin <- if (v == "complete") CLINV else CLINV_MI
  for (S in subsets) {
    prots <- c(BASES[[bn]], S)
    for (i in seq_along(DATA[[v]])) {
      d <- complete_frame(DATA[[v]][[i]], c(clin, prots), tc)
      d <- d[, unique(c("id", tc, "event", clin, prots)), drop = FALSE]; rownames(d) <- NULL
      if (isTRUE(args$joint)) jobs[[length(jobs) + 1]] <- list(version = v, base = bn, config = paste(S, collapse = "+"),
                                                               protein = paste(S, collapse = "+"), imp = i, df = d, feats = c(clin, prots), shuffle = S) else
      for (p in S) jobs[[length(jobs) + 1]] <- list(version = v, base = bn, config = paste(S, collapse = "+"), protein = p, imp = i,
                                                    df = d, feats = c(clin, prots), shuffle = p)
    }
  }
  # base-model reference (clinical, or clinical + NfL) on the participants of the full three-protein model
  for (i in seq_along(DATA[[v]])) {
    d <- complete_frame(DATA[[v]][[i]], c(clin, BASES[[bn]], KEYS), tc)
    d <- d[, unique(c("id", tc, "event", clin, BASES[[bn]])), drop = FALSE]; rownames(d) <- NULL
    refs[[length(refs) + 1]] <- list(version = v, base = bn, config = "base", protein = "", imp = i, df = d,
                                     feats = c(clin, BASES[[bn]]), shuffle = NULL)
  }
}
say(sprintf("%d permutation jobs and %d reference fits", length(jobs), length(refs)))
run1 <- function(j) {
  n_sh <- if (is.null(j$shuffle)) 0 else args$shuffles
  cv <- cv_spline(j$df, j$feats, tc, folds = fold_for(j$df$id), seed = args$seed, shuffle_feats = j$shuffle, n_shuffles = n_sh,
                  jobs = 1, horizons = HORIZONS, k = spec$k, scale = spec$scale, knot_rule = spec$knot_rule, penalizer = spec$penalizer)
  list(real = vapply(METS, function(m) mean(cv$per_seed[[m]], na.rm = TRUE), 0),
       shuf = if (n_sh > 0) as.matrix(cv$shuffles[order(cv$shuffles$shuffle), METS, drop = FALSE]) else NULL,
       n = nrow(j$df), events = sum(j$df$event))
}
engine_plan(args$jobs)
all <- c(jobs, refs)
RES <- if (args$jobs > 1) future.apply::future_lapply(all, run1, future.seed = TRUE, future.scheduling = 5) else lapply(all, run1)
key <- function(j) paste(j$version, j$base, j$config, j$protein, sep = "|")
K <- vapply(all, key, ""); U <- unique(K)
rows <- list(); nulls <- list()
for (u in U) for (m in METS) {
  idx <- which(K == u); j <- all[[idx[1]]]
  real <- mean(vapply(RES[idx], function(r) r$real[[m]], 0))
  if (j$config == "base") { rows[[length(rows) + 1]] <- data.frame(version = j$version, base = j$base, config = "base", protein = "", metric = m,
      n = RES[[idx[1]]]$n, events = RES[[idx[1]]]$events, real = real, null_mean = NA, null_q025 = NA, null_q975 = NA, p = NA); next }
  sh <- rowMeans(do.call(cbind, lapply(RES[idx], function(r) r$shuf[, m])))   # per permutation, mean over imputations
  p <- shuffle_p(real, sh, higher_better = if (m %in% names(HIGHER_BETTER)) HIGHER_BETTER[[m]] else !(startsWith(m, "Brier") || m %in% c("IBS", "MAE")))
  rows[[length(rows) + 1]] <- data.frame(version = j$version, base = j$base, config = j$config, protein = j$protein, metric = m,
    n = RES[[idx[1]]]$n, events = RES[[idx[1]]]$events, real = real, null_mean = mean(sh),
    null_q025 = unname(stats::quantile(sh, 0.025)), null_q975 = unname(stats::quantile(sh, 0.975)), p = p)
  nulls[[length(nulls) + 1]] <- data.frame(version = j$version, base = j$base, config = j$config, protein = j$protein, metric = m,
                                           shuffle = seq_along(sh), value = sh)
}
SUM <- do.call(rbind, rows); NUL <- do.call(rbind, nulls)
write_agg(SUM, file.path(od, "protein_shuffle_summary.csv"))
write_agg(NUL, file.path(od, "protein_shuffle_null.csv"), count_cols = character())
for (v in vers) for (bn in names(BASES)) for (m in METS) {
  s <- SUM[SUM$version == v & SUM$base == bn & SUM$metric == m, ]
  say(sprintf("\n%s, base %s (base-model %s %.3f):", v, bn, m, s$real[s$config == "base"]))
  s <- s[s$config != "base", ]
  for (r in seq_len(nrow(s))) say(sprintf("  %-22s shuffle %-7s real %.4f  null %.4f [%.4f, %.4f]  p %.4f", s$config[r], s$protein[r],
                                          s$real[r], s$null_mean[r], s$null_q025[r], s$null_q975[r], s$p[r]))
}
say(sprintf("\n13_protein_shuffle finished in %.1f min", as.numeric(difftime(Sys.time(), t_start, units = "mins"))))
write_log(file.path(od, "report.txt"))
