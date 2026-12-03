# R/engine.R
# ==========
# The prediction engine: one flexible parametric survival model, the metrics, and the repeated cross-validation with a
# shuffle null. Sourced after R/common.R by 04 (prediction CV), 06 (ENCALS benchmarks), 07 (extras), 10 (nested
# selection) and the frozen-model export. Nothing runs here. tests/test_engine.R checks it against flexsurv and against
# the Python pipeline (spline_pipeline/oxford_revision/oxford_independence_pipeline.py, tel/tel_independence_pipeline.py).
#
# What I provide
#   fit_spline(train, feats, time_col, k = 2, scale = "odds", engine = ENGINE_DEFAULT, ...)   -> fit (list, see below)
#   fit_fixed_lp(train, lp, time_col, slope = "estimate" | "fixed", ...)                     -> fit on a given linear predictor
#   predict_spline(fit, newdata, horizons = c(12, 24))     -> list(lp = higher means higher risk, S = n x horizons matrix)
#   freeze_fit(fit)                                        -> plain list (JSON-safe) that predict_spline still accepts
#   spline_knots(t, e, k, rule)                            -> knot vector on the log-time scale
#   c_harrell(), auc_uno(), brier_ipcw(), integrated_brier(), calib_slope_rp(), calib_slope(), citl(), mae_months(),
#   fold_metrics(); METRICS (metric column names), HIGHER_BETTER, PYTHON_COMPAT (settings of the Python model)
#   make_folds(n, folds, repeats, seed), cv_spline(...), shuffle_p(), pool_metrics_mi(), engine_plan(jobs)
#
# The model
#   Royston-Parmar flexible parametric model:  g(S(t | x)) = s(log t; gamma) + x'beta, where s() is a natural cubic
#   spline in log t with k internal knots (k + 2 parameters gamma0..gamma_{k+1}) and
#     scale = "odds":   g(S) = log(1/S - 1)    (proportional odds; S = 1 / (1 + exp(eta)))
#     scale = "hazard": g(S) = log(-log S)     (proportional hazards; S = exp(-exp(eta)))
#   This is flexsurv::flexsurvspline(Surv(t, e) ~ z, k, scale) exactly (same basis, same likelihood).
#   Covariates are z-scored with the training mean and SD (SD 0 is replaced by 1, as in Python). The linear predictor is
#   lp = z'beta (no intercept; gamma0 carries it), so higher lp = higher risk on both scales.
#   Knots (rule "flexsurv", my default): boundary knots at the smallest and largest log event time, internal knots at
#   the quantiles (type 7) of the log event times: flexsurv's own default, so both engines see the same model.
#   Rule "lifelines" reproduces the Python model instead: knots at the 5th, ..., 95th percentiles of the event times
#   (k + 2 of them, evenly spaced in percentile), then logged.
#
# Two fitting engines, same model
#   engine = "fast" (default): my own maximum likelihood by Newton-Raphson with the analytic gradient and Hessian and a
#     step-halving line search. The log-likelihood is concave in (gamma, beta) on both scales, so Newton converges to
#     the same maximum as flexsurv's BFGS (its log-likelihood is never lower), only tighter and ~75x faster
#     (tests/test_engine.R: coefficients agree to < 6e-5 and S(24) to < 4e-5; ~1 ms per fit at n = 300 with 7
#     covariates versus ~70 ms; ~1.5-4 ms per fit inside cv_spline including all metrics).
#   With the Python settings (PYTHON_COMPAT) it reproduces lifelines' fit: on the same folds C and AUC(24) agree with
#   the Python pipeline to < 0.001; the remaining ~1e-3 coefficient differences are lifelines' SLSQP tolerance.
#   engine = "flexsurv": flexsurv::flexsurvspline with the same knots passed explicitly. Kept as the reference.
#   Both engines predict through the same code (my spline basis), so predictions differ only by the coefficients.
#   Optional ridge penalty (penalizer > 0, fast engine only) on every parameter except gamma0, scaled like lifelines:
#   objective = -loglik / n + penalizer / 2 * sum(theta^2). penalizer = 0 by default.
#
# Deliberate differences from the Python engine (_SplineModel in oxford_independence_pipeline.py)
#   * The Python model is NOT on the odds scale: lifelines' ParametricSplinePHFitter never reads the `scale` attribute
#     that _CustomSplineFitter sets, so "spline-odds-k2" fits a proportional-HAZARDS spline. Its n_baseline_knots = 2
#     means 3 knots = ONE internal knot (median event time) with boundary knots at the 5th/95th percentiles, and
#     penalizer 0.01 is a ridge on beta, gamma1 and gamma2 (not on gamma0). I reproduce that model exactly with
#     PYTHON_COMPAT (k = 1, scale = "hazard", knot_rule = "lifelines", penalizer = 0.01). My default is what the
#     analysis plan asks for: odds scale, k = 2 internal knots, flexsurv knots, no penalty. On the synthetic data the
#     scale is what moves the numbers (odds vs hazard: C -0.008, AUC(24) -0.012 for clinical + GSN + IGFBP2); knots,
#     k and the penalty change C/AUC by < 0.001.
#   * Folds: make_folds() reproduces sklearn RepeatedKFold's fold sizes (shuffled, seeded), but R's RNG differs from
#     numpy's, so participants land in different folds. Any fold matrix can be passed instead (cv_spline(folds = M)).
#   * Shuffle null: Python used one numpy RNG per shuffle task over all folds; I seed every (shuffle, repeat, fold)
#     separately (seed + 1000003 s + 10007 r + f), so results do not depend on the number of workers or on task order.
#     When shuffle_feats has several columns I permute their rows jointly (one permutation for the block).
#   * Calibration slope: CalSlope is model-consistent (refit the same spline model, same scale and k, with lp as the
#     only covariate on the evaluated data). The Python slope (Cox regression on lp) is kept as CalSlope_cox, Efron
#     ties, no penalty (TEL pipeline; the Oxford pipeline used lifelines penalizer = 0.10, which shrinks it towards 0
#     by up to ~0.2 on 15-person folds). A Cox slope is only on target for a log-hazard lp: for an odds-scale lp it is
#     ~0.7 even in-sample on the synthetic data, so with scale = "odds" report CalSlope.
#   * CITL: no horizon capping (KM carried forward past the last time, as lifelines does); the Oxford per-fold version
#     capped t_ref at the fold's last time. Only matters for folds without follow-up beyond t_ref.
#
# Metric definitions (all take plain vectors; I check each against the Python function in tests/test_engine.R)
#   c_harrell   Harrell's C of lp (higher = higher risk); ties in lp count 1/2, pairs tied in time with both events are
#               not comparable, an event and a censoring at the same time are comparable (lifelines concordance_index).
#   auc_uno     cumulative/dynamic AUC at h with IPCW (Uno), a line-by-line port of sksurv cumulative_dynamic_auc: the
#               censoring KM comes from the reference/training data (deaths leave the risk set before censorings at
#               tied times, as in sksurv); cases t <= h with an event, controls t > h. With cap = TRUE (default, as the
#               Python auc_at_horizon wrapper) h is lowered to (largest test event time - 0.001) when needed and the
#               AUC is NA with < 2 test events or h <= first test event time. NA wherever sksurv would raise.
#   brier_ipcw  Graf IPCW Brier score at h, port of tel_independence_pipeline.brier_score_ipcw: censoring KM from the
#               evaluated data (lifelines convention), G floored at 1e-6, NA when G(h) < 0.01, no censoring -> plain MSE.
#   integrated_brier  trapezoid integral of brier_ipcw over a grid (default 6..36 months, step 1) / (36 - 6).
#   CalSlope    calib_slope_rp: coefficient of lp when the same flexible parametric model is refitted on the evaluated
#               data with lp as its only covariate (target 1).
#   CalSlope_cox calib_slope: coefficient of lp in a Cox model fitted on the evaluated data (Python definition).
#   citl        log(O / E) at t_ref: O = 1 - KM(t_ref), E = 1 - mean predicted S(t_ref) (target 0).
#   mae_months  port of median_abs_error_months: tertiles of the reference lp, KM median per reference tertile (needs
#               >= 5 people, else NA; Inf when the KM never reaches 0.5, as lifelines), predicted = median of one's
#               tertile, MAE = median |t - predicted| over the evaluated people who died.
#
# How cv_spline evaluates (per_seed = "pooled", the default, = the TEL Python pipeline)
#   For every repeat I collect the out-of-fold lp and S of all folds and compute every metric ONCE on these pooled
#   predictions (the reference data for the AUC censoring KM and for the MAE tertiles are the pooled data themselves).
#   The per-seed value of a run is that one number; the Oxford Python pipeline did this for C and AUC as well (its MAE,
#   slope and CITL were fold means, the TEL pipeline replaced those by pooled values because 15-person test folds bias
#   them). per_seed = "fold_mean" instead averages the fold-level metrics of a repeat (reference = training fold).
#   per_fold always holds the fold-level metrics of the real run, per_seed_foldmean their mean per repeat.
#
# The fit object (fit_spline, fit_fixed_lp)
#   list(ok, error, warning, engine, scale, k, knots (log time, length k + 2), gamma, beta (named by feats), feats,
#        mu, sd, time_col, n, events, loglik, iter, penalizer, slope_fixed, vcov, model)
#   ok = FALSE: error holds the message and everything else may be NULL. Callers count failures; nothing is dropped
#   silently. model is the flexsurvreg object (engine "flexsurv") or NULL; freeze_fit() drops it.
#
# Defaults: k = 2, scale = "odds", knot_rule = "flexsurv", penalizer = 0, horizons 12 and 24 months, 5 x 20 folds,
#   seed 2026, IBS over 6-36 months.

suppressPackageStartupMessages(library(survival))

ENGINE_DEFAULT <- "fast"
METRICS <- c("C", "AUC_12", "AUC_24", "Brier_12", "Brier_24", "IBS", "CalSlope", "CalSlope_cox", "CITL_12", "CITL_24",
             "MAE")
# direction for shuffle_p (NA = target value, not a direction: CalSlope 1, CITL 0)
HIGHER_BETTER <- c(C = TRUE, AUC_12 = TRUE, AUC_24 = TRUE, Brier_12 = FALSE, Brier_24 = FALSE, IBS = FALSE,
                   CalSlope = NA, CalSlope_cox = NA, CITL_12 = NA, CITL_24 = NA, MAE = FALSE)
# the Python model, for checks and sensitivity analyses: fit_spline(..., k = 1, scale = "hazard", knot_rule = "lifelines",
# penalizer = 0.01)
PYTHON_COMPAT <- list(k = 1, scale = "hazard", knot_rule = "lifelines", penalizer = 0.01)

# ── spline basis ─────────────────────────────────────────────────────────────────────────────────────────────────────
# knots: full knot vector on the log-time scale (boundary, internal..., boundary). Returns the basis B (columns 1, u,
# v_1..v_k) and its derivative D with respect to u = log t. Same functions as flexsurv::basis / lifelines' basis().
.rp_basis <- function(u, knots) {
  nk <- length(knots)
  kmin <- knots[1]
  kmax <- knots[nk]
  B <- matrix(0, length(u), nk)
  D <- matrix(0, length(u), nk)
  B[, 1] <- 1
  B[, 2] <- u
  D[, 2] <- 1
  if (nk > 2) for (j in 2:(nk - 1)) {
    lam <- (kmax - knots[j]) / (kmax - kmin)
    a <- pmax(u - knots[j], 0)
    b <- pmax(u - kmin, 0)
    c <- pmax(u - kmax, 0)
    B[, j + 1] <- a^3 - lam * b^3 - (1 - lam) * c^3
    D[, j + 1] <- 3 * (a^2 - lam * b^2 - (1 - lam) * c^2)
  }
  list(B = B, D = D)
}

# knot vector (log scale, length k + 2) from the event times
spline_knots <- function(t, e, k = 2, rule = c("flexsurv", "lifelines")) {
  rule <- match.arg(rule)
  te <- t[e == 1]
  if (rule == "flexsurv") {
    if (length(te) < 2) stop("fewer than 2 events: cannot place the spline knots")
    lt <- log(te)
    inner <- if (k > 0) unname(stats::quantile(lt, seq(0, 1, length.out = k + 2)[-c(1, k + 2)], type = 7)) else numeric()
    kn <- c(min(lt), inner, max(lt))
  } else {
    if (sum(e) <= 4) te <- t                      # lifelines falls back to all times when there are <= 4 events
    kn <- log(unname(stats::quantile(te, seq(0.05, 0.95, length.out = k + 2), type = 7)))
  }
  if (any(diff(kn) <= 0)) stop("spline knots are not strictly increasing (too few distinct event times)")
  kn
}

.softplus <- function(x) pmax(x, 0) + log1p(exp(-abs(x)))

# ── fast engine: Newton-Raphson on the exact flexsurvspline likelihood ───────────────────────────────────────────────
# t, e: vectors; X: n x p matrix (p may be 0); offset: fixed term added to eta (NULL = none).
# loglik = sum_events [log h(t)] + sum_all [log S(t)], including the -log t Jacobian term, so it equals flexsurv's.
.rp_setup <- function(t, e, X, knots, scale, offset = NULL, penalizer = 0) {
  n <- length(t)
  u <- log(t)
  bs <- .rp_basis(u, knots)
  ng <- ncol(bs$B)
  Z <- if (is.null(X) || ncol(X) == 0) bs$B else cbind(bs$B, X)
  ev <- e == 1
  pen <- rep(n * penalizer, ncol(Z))
  pen[1] <- 0
  list(Z = Z, De = bs$D[ev, , drop = FALSE], ev = ev, ng = ng, off = if (is.null(offset)) 0 else offset, pen = pen,
       sum_u_ev = sum(u[ev]), odds = identical(scale, "odds"))
}
# penalised log-likelihood at th (= flexsurv's loglik when penalizer = 0); -Inf outside the domain (dS/dt > 0)
.rp_loglik <- function(st, th) {
  de <- drop(st$De %*% th[1:st$ng])
  if (any(!(de > 0))) return(-Inf)
  eta <- drop(st$Z %*% th) + st$off
  ev <- st$ev
  ll <- if (st$odds) {
    sp <- .softplus(eta)
    sum(eta[ev]) - sum(sp[ev]) - sum(sp)
  } else sum(eta[ev]) - sum(exp(eta))
  ll + sum(log(de)) - st$sum_u_ev - 0.5 * sum(st$pen * th^2)
}

.rp_fit_fast <- function(t, e, X, knots, scale, offset = NULL, penalizer = 0, maxit = 100, tol = 1e-10) {
  st <- .rp_setup(t, e, X, knots, scale, offset, penalizer)
  Z <- st$Z; De <- st$De; ng <- st$ng; off <- st$off; pen <- st$pen; odds <- st$odds
  q <- ncol(Z)
  loglik <- function(th) .rp_loglik(st, th)
  th <- c(log(sum(e) / sum(t)) - mean(off), 1, rep(0, q - 2))
  ll <- loglik(th)
  if (!is.finite(ll)) stop("non-finite log-likelihood at the starting values")
  converged <- FALSE
  for (it in seq_len(maxit)) {
    eta <- drop(Z %*% th) + off
    de <- drop(De %*% th[1:ng])
    if (odds) {
      s <- stats::plogis(eta)
      a <- e - (1 + e) * s
      w <- (1 + e) * s * (1 - s)
    } else {
      w <- exp(eta)
      a <- e - w
    }
    g <- drop(crossprod(Z, a))
    g[1:ng] <- g[1:ng] + drop(crossprod(De, 1 / de))
    g <- g - pen * th
    Dw <- De / de
    info <- crossprod(Z * sqrt(w))
    info[1:ng, 1:ng] <- info[1:ng, 1:ng] + crossprod(Dw)
    diag(info) <- diag(info) + pen
    step <- tryCatch(solve(info, g), error = function(err)
      stop("singular information matrix (too few events for ", q, " parameters?): ", conditionMessage(err), call. = FALSE))
    dec <- sum(g * step)                          # Newton decrement^2 (twice the predicted gain)
    alpha <- 1
    repeat {
      th_new <- th + alpha * step
      ll_new <- loglik(th_new)
      if (is.finite(ll_new) && ll_new >= ll - 1e-10 * (1 + abs(ll))) break
      alpha <- alpha / 2
      if (alpha < 1e-12) stop("line search failed: no step increases the log-likelihood")
    }
    th <- th_new
    ll <- ll_new
    if (dec < tol) {
      converged <- TRUE
      break
    }
  }
  if (!converged) stop(sprintf("Newton-Raphson did not converge in %d iterations", maxit))
  vc <- tryCatch(solve(info), error = function(err) NULL)   # covariance only; a singular Hessian is reported as NULL
  list(coef = th, loglik = ll + 0.5 * sum(pen * th^2), iter = it, vcov = vc, ng = ng)
}

# ── flexsurv engine ──────────────────────────────────────────────────────────────────────────────────────────────────
.rp_fit_flexsurv <- function(t, e, X, knots, scale, fixed_slope = FALSE) {
  if (!requireNamespace("flexsurv", quietly = TRUE)) stop("engine = 'flexsurv' needs the flexsurv package")
  p <- if (is.null(X)) 0 else ncol(X)
  dat <- data.frame(t = t, e = e)
  xn <- character()
  if (p > 0) {
    xn <- paste0("x", seq_len(p))
    dat[xn] <- as.data.frame(X)
  }
  form <- stats::as.formula(paste("survival::Surv(t, e) ~", if (p) paste(xn, collapse = " + ") else "1"))
  nk <- length(knots)
  inner <- if (nk > 2) knots[2:(nk - 1)] else NULL
  args <- list(formula = form, data = dat, scale = scale, bknots = knots[c(1, nk)])
  if (length(inner)) args$knots <- inner else args$k <- 0
  if (fixed_slope) {
    free <- do.call(flexsurv::flexsurvspline, args)
    args$inits <- c(free$res[seq_len(nk), "est"], 1)
    args$fixedpars <- nk + 1
  }
  fs <- do.call(flexsurv::flexsurvspline, args)
  if (!is.null(fs$opt$convergence) && fs$opt$convergence != 0)
    stop("flexsurvspline: optim did not converge (code ", fs$opt$convergence, ")")
  cf <- fs$res[, "est"]
  list(coef = unname(cf), loglik = fs$loglik, iter = NA_integer_, vcov = tryCatch(stats::vcov(fs), error = function(err) NULL),
       ng = nk, model = fs)
}

# ── the fit object ───────────────────────────────────────────────────────────────────────────────────────────────────
.empty_fit <- function(feats, time_col, engine, scale, k) {
  list(ok = FALSE, error = NA_character_, warning = NA_character_, engine = engine, scale = scale, k = k,
       knots = NULL, gamma = NULL, beta = NULL, feats = feats, mu = NULL, sd = NULL, time_col = time_col,
       n = NA_integer_, events = NA_integer_, loglik = NA_real_, iter = NA_integer_, penalizer = NA_real_,
       slope_fixed = FALSE, vcov = NULL, model = NULL)
}

# run expr; an error becomes ok = FALSE with its message, warnings are collected into fit$warning
.guarded_fit <- function(out, expr) {
  warns <- character()
  res <- withCallingHandlers(tryCatch(expr, error = function(err) err),
                             warning = function(w) {
                               warns <<- c(warns, conditionMessage(w))
                               invokeRestart("muffleWarning")
                             })
  if (length(warns)) out$warning <- paste(unique(warns), collapse = " | ")
  if (inherits(res, "error")) {
    out$error <- conditionMessage(res)
    return(out)
  }
  for (nm in names(res)) out[nm] <- list(res[[nm]])
  out$ok <- TRUE
  out
}

.check_surv <- function(t, e) {
  if (anyNA(t) || anyNA(e)) stop("missing time or event: pass a complete frame (complete_frame())")
  if (any(t <= 0)) stop("non-positive survival times")
  if (!all(e %in% c(0, 1))) stop("event must be 0/1")
  if (sum(e) < 2) stop("fewer than 2 events")
}

# fit_spline: z-score feats with the training mean/SD, fit the Royston-Parmar model.
#   train      data.frame with time_col, event_col and feats (no missing values)
#   feats      covariate columns (may be character(0): baseline only)
#   k, scale   internal knots and scale ("odds" or "hazard")
#   engine     "fast" (default) or "flexsurv"
#   knot_rule  "flexsurv" (default) or "lifelines"; knots = a full log-scale knot vector overrides it
#   penalizer  ridge as in lifelines (fast engine only)
fit_spline <- function(train, feats, time_col, k = 2, scale = "odds", engine = ENGINE_DEFAULT,
                       knot_rule = "flexsurv", penalizer = 0, event_col = "event", knots = NULL) {
  engine <- match.arg(engine, c("fast", "flexsurv"))
  scale <- match.arg(scale, c("odds", "hazard"))
  out <- .empty_fit(feats, time_col, engine, scale, k)
  .guarded_fit(out, {
    miss <- setdiff(c(time_col, event_col, feats), names(train))
    if (length(miss)) stop("columns not in the data: ", paste(miss, collapse = ", "))
    t <- as.numeric(train[[time_col]])
    e <- as.numeric(train[[event_col]])
    .check_surv(t, e)
    X <- as.matrix(train[, feats, drop = FALSE])
    storage.mode(X) <- "double"
    if (anyNA(X)) stop("missing covariate values: pass a complete frame (complete_frame())")
    mu <- colMeans(X)
    sd <- apply(X, 2, stats::sd)
    sd[!is.finite(sd) | sd == 0] <- 1
    Xz <- sweep(sweep(X, 2, mu), 2, sd, "/")
    kn <- if (is.null(knots)) spline_knots(t, e, k, knot_rule) else knots
    if (engine == "flexsurv" && penalizer > 0) stop("penalizer > 0 needs engine = 'fast'")
    r <- if (engine == "fast") .rp_fit_fast(t, e, Xz, kn, scale, penalizer = penalizer) else .rp_fit_flexsurv(t, e, Xz, kn, scale)
    ng <- r$ng
    list(knots = kn, gamma = setNames(r$coef[1:ng], paste0("gamma", seq_len(ng) - 1)),
         beta = setNames(r$coef[-(1:ng)], feats), mu = mu, sd = sd, n = length(t), events = as.integer(sum(e)),
         loglik = r$loglik, iter = r$iter, penalizer = penalizer, vcov = r$vcov, model = r$model, k = length(kn) - 2)
  })
}

# fit_fixed_lp: the spline baseline plus ONE coefficient on a given linear predictor (not z-scored).
#   lp     a column name of train, or a numeric vector of length nrow(train) (stored as feature ".lp")
#   slope  "estimate": fit the coefficient (recalibration slope + new baseline; ENCALS-LP-as-covariate benchmark)
#          "fixed":    coefficient fixed at 1, only the baseline is fitted (re-estimated baseline for a frozen LP)
# predict_spline(fit, newdata) then needs the same column (or a numeric vector) and returns lp = slope * LP.
fit_fixed_lp <- function(train, lp, time_col, slope = c("estimate", "fixed"), k = 2, scale = "odds",
                         engine = ENGINE_DEFAULT, knot_rule = "flexsurv", event_col = "event", knots = NULL) {
  slope <- match.arg(slope)
  engine <- match.arg(engine, c("fast", "flexsurv"))
  scale <- match.arg(scale, c("odds", "hazard"))
  feat <- if (is.character(lp)) lp else ".lp"
  out <- .empty_fit(feat, time_col, engine, scale, k)
  out$slope_fixed <- slope == "fixed"
  .guarded_fit(out, {
    x <- if (is.character(lp)) train[[lp]] else lp
    if (is.null(x) || length(x) != nrow(train)) stop("lp must be a column of train or a vector of length nrow(train)")
    x <- as.numeric(x)
    if (anyNA(x)) stop("missing linear predictor values")
    t <- as.numeric(train[[time_col]])
    e <- as.numeric(train[[event_col]])
    .check_surv(t, e)
    kn <- if (is.null(knots)) spline_knots(t, e, k, knot_rule) else knots
    X <- matrix(x, ncol = 1)
    r <- if (engine == "fast") {
      if (slope == "fixed") .rp_fit_fast(t, e, NULL, kn, scale, offset = x) else .rp_fit_fast(t, e, X, kn, scale)
    } else .rp_fit_flexsurv(t, e, X, kn, scale, fixed_slope = slope == "fixed")
    ng <- r$ng
    b <- if (slope == "fixed") 1 else r$coef[ng + 1]
    list(knots = kn, gamma = setNames(r$coef[1:ng], paste0("gamma", seq_len(ng) - 1)), beta = setNames(b, feat),
         mu = setNames(0, feat), sd = setNames(1, feat), n = length(t), events = as.integer(sum(e)),
         loglik = r$loglik, iter = r$iter, penalizer = 0, vcov = r$vcov, model = r$model, k = length(kn) - 2)
  })
}

# predict_spline: lp (higher = higher risk) and S(h) for every horizon (matrix n x length(horizons), columns "S_<h>")
predict_spline <- function(fit, newdata, horizons = c(12, 24)) {
  if (!isTRUE(fit$ok)) stop("predict_spline: the fit failed (", fit$error, ")")
  if (is.numeric(newdata) && !is.data.frame(newdata)) {
    if (length(fit$feats) != 1) stop("a numeric newdata needs a one-feature fit")
    X <- matrix(newdata, ncol = 1)
  } else {
    miss <- setdiff(fit$feats, names(newdata))
    if (length(miss)) stop("predict_spline: columns not in newdata: ", paste(miss, collapse = ", "))
    X <- as.matrix(newdata[, fit$feats, drop = FALSE])
  }
  storage.mode(X) <- "double"
  lp <- if (length(fit$feats)) drop(sweep(sweep(X, 2, fit$mu), 2, fit$sd, "/") %*% fit$beta) else rep(0, nrow(X))
  S <- matrix(NA_real_, length(lp), length(horizons), dimnames = list(NULL, if (length(horizons)) paste0("S_", horizons)))
  if (length(horizons)) {
    if (any(horizons <= 0)) stop("horizons must be positive")
    sh <- drop(.rp_basis(log(horizons), fit$knots)$B %*% fit$gamma)
    eta <- outer(lp, sh, "+")
    S[] <- if (fit$scale == "odds") stats::plogis(-eta) else exp(-exp(eta))
  }
  list(lp = lp, S = S)
}

# freeze_fit: drop the engine object; the result is JSON-safe (jsonlite::write_json(freeze_fit(f), digits = NA)) and
# predict_spline accepts it (read back with jsonlite::read_json(path, simplifyVector = TRUE)).
freeze_fit <- function(fit) {
  keep <- c("ok", "engine", "scale", "k", "knots", "gamma", "beta", "feats", "mu", "sd", "time_col", "n", "events",
            "loglik", "penalizer", "slope_fixed")
  f <- fit[keep]
  f$coef_names <- list(gamma = names(fit$gamma), beta = names(fit$beta))
  f$gamma <- unname(f$gamma); f$beta <- unname(f$beta); f$mu <- unname(f$mu); f$sd <- unname(f$sd)
  f
}

# ── metric helpers ───────────────────────────────────────────────────────────────────────────────────────────────────
# Kaplan-Meier with the usual risk set (all with time >= s); lifelines and survfit agree on this.
.km_curve <- function(t, d) {
  ut <- sort(unique(t))
  idx <- match(t, ut)
  nd <- tabulate(idx[d == 1], length(ut))
  nt <- tabulate(idx, length(ut))
  nrisk <- rev(cumsum(rev(nt)))
  list(time = ut, surv = cumprod(1 - nd / nrisk))
}
# right-continuous step value at x; `before` for x < first time
.step_at <- function(time, value, x, before = 1) {
  i <- findInterval(x, time)
  out <- rep(before, length(x))
  out[i > 0] <- value[i[i > 0]]
  out
}
.km_median <- function(t, e) {
  km <- .km_curve(t, e)
  if (km$surv[length(km$surv)] > 0.5) return(Inf)        # lifelines: median never reached -> inf
  km$time[which(km$surv <= 0.5)[1]]
}

# Harrell's C (lifelines concordance_index(t, -lp, e))
c_harrell <- function(t, e, lp) {
  ok <- !is.na(lp)
  if (sum(e[ok]) < 1) return(NA_real_)
  survival::concordancefit(survival::Surv(t[ok], e[ok]), lp[ok], reverse = TRUE, timefix = FALSE,
                           std.err = FALSE)$concordance[[1]]
}

# sksurv CensoringDistributionEstimator: reverse KM in which deaths leave the risk set before censorings at tied times
.cens_sksurv <- function(t, e) {
  ut <- sort(unique(t))
  if (all(e == 1)) return(list(time = ut, prob = rep(1, length(ut))))
  idx <- match(t, ut)
  nt <- tabulate(idx, length(ut))
  nd <- tabulate(idx[e == 1], length(ut))
  nc <- nt - nd
  nrisk <- rev(cumsum(rev(nt))) - nd
  ratio <- ifelse(nc != 0, nc / nrisk, 0)
  list(time = c(-Inf, ut), prob = c(1, cumprod(1 - ratio)))
}

# Uno's cumulative/dynamic AUC at h: port of sksurv.metrics.cumulative_dynamic_auc (+ the auc_at_horizon wrapper when
# cap = TRUE). t_train/e_train: data for the censoring distribution. Returns NA where Python returns NaN.
auc_uno <- function(t_train, e_train, t_test, e_test, lp_test, h, cap = TRUE, tied_tol = 1e-8) {
  ok <- !is.na(lp_test)
  t_test <- t_test[ok]; e_test <- e_test[ok]; lp_test <- lp_test[ok]
  ev <- e_test == 1
  if (cap) {
    te <- t_test[ev]
    if (length(te) < 2) return(NA_real_)
    h <- min(h, max(te) - 1e-3)
    if (h <= min(te)) return(NA_real_)
  }
  if (!any(ev) || !any(e_train == 1)) return(NA_real_)          # sksurv: all samples censored -> error
  if (h >= max(t_test) || h < min(t_test)) return(NA_real_)      # sksurv _check_times
  G <- .cens_sksurv(t_train, e_train)
  tev <- t_test[ev]
  last <- length(G$time)
  if (any(tev > G$time[last]) && G$prob[last] > 0) return(NA_real_)   # "time must be smaller than largest observed"
  Gh <- .step_at(G$time, G$prob, tev, before = G$prob[1])
  Gh[tev > G$time[last]] <- 0
  if (any(Gh == 0)) return(NA_real_)                             # "censoring survival function is zero"
  w <- numeric(length(t_test))
  w[ev] <- 1 / Gh
  o <- order(-lp_test)
  tt <- t_test[o]; ee <- ev[o]; est <- lp_test[o]; ww <- w[o]
  is_case <- (tt <= h) & ee
  is_control <- tt > h
  is_tied <- abs(diff(c(Inf, est))) <= tied_tol
  cum_tp <- cumsum(is_case * ww)
  cum_fp <- cumsum(is_control)
  tp <- cum_tp / cum_tp[length(cum_tp)]
  fp <- cum_fp / sum(is_control)
  del <- which(is_tied) - 1
  if (length(del)) {
    tp <- tp[-del]
    fp <- fp[-del]
  }
  tp <- c(0, tp)
  fp <- c(0, fp)
  a <- sum(diff(fp) * (tp[-1] + tp[-length(tp)]) / 2)
  if (!is.finite(a)) NA_real_ else a
}

# IPCW Brier score at h (port of brier_score_ipcw); S_h = predicted S(h) per person
.cens_lifelines <- function(t, e) .km_curve(t, 1 - e)
.brier_core <- function(t, e, S_h, h, G) {
  if (is.null(G)) return(mean(((t > h) - S_h)^2))
  Gt <- max(.step_at(G$time, G$surv, h), 1e-6)
  if (Gt < 0.01) return(NA_real_)
  Gi <- pmax(.step_at(G$time, G$surv, t), 1e-6)
  mean(S_h^2 * ((t <= h) & (e == 1)) / Gi + (1 - S_h)^2 * (t > h) / Gt)
}
brier_ipcw <- function(t, e, S_h, h) {
  ok <- !is.na(S_h)
  t <- t[ok]; e <- e[ok]; S_h <- S_h[ok]
  .brier_core(t, e, S_h, h, if (any(e == 0)) .cens_lifelines(t, e) else NULL)
}

# integrated Brier score: trapezoid over grid, divided by the grid range. S_grid: n x length(grid). NA if any point is NA.
integrated_brier <- function(t, e, S_grid, grid = seq(6, 36, by = 1)) {
  S_grid <- as.matrix(S_grid)
  if (ncol(S_grid) != length(grid)) stop("S_grid needs one column per grid time")
  ok <- stats::complete.cases(S_grid)
  t <- t[ok]; e <- e[ok]; S_grid <- S_grid[ok, , drop = FALSE]
  G <- if (any(e == 0)) .cens_lifelines(t, e) else NULL
  bs <- vapply(seq_along(grid), function(j) .brier_core(t, e, S_grid[, j], grid[j], G), numeric(1))
  if (anyNA(bs)) return(NA_real_)
  sum(diff(grid) * (bs[-1] + bs[-length(bs)]) / 2) / (max(grid) - min(grid))
}

# calibration slope, model-consistent: refit the same flexible parametric model (same scale and k, knots from the
# evaluated data) with lp as the only covariate; the coefficient is the slope (target 1; exactly 1 in-sample).
# On failure: NA with attr(, "error") holding the message (fold_metrics passes it on, cv_spline records it).
calib_slope_rp <- function(t, e, lp, scale = "odds", k = 2) {
  ok <- !is.na(lp)
  f <- fit_fixed_lp(data.frame(t = t[ok], e = e[ok]), lp[ok], "t", slope = "estimate", k = k, scale = scale,
                    event_col = "e")
  if (!f$ok) return(structure(NA_real_, error = f$error))
  unname(f$beta)
}

# calibration slope as in the Python pipeline: Cox model of the outcome on lp (Efron, unpenalised). Only on target
# (1) when lp is a log hazard ratio, i.e. for scale = "hazard"; an odds-scale lp gets a Cox slope well below 1 even
# in-sample, so with scale = "odds" read CalSlope (calib_slope_rp), not this.
calib_slope <- function(t, e, lp) {
  ok <- !is.na(lp)
  if (sum(e[ok]) < 1) return(NA_real_)
  fit <- suppressWarnings(survival::coxph.fit(matrix(lp[ok], ncol = 1), survival::Surv(t[ok], e[ok]), strata = NULL,
                                              offset = NULL, init = NULL, control = survival::coxph.control(),
                                              weights = NULL, method = "efron", rownames = NULL))
  unname(fit$coefficients[1])
}

# calibration in the large at t_ref: log(O/E), O = 1 - KM(t_ref), E = 1 - mean S(t_ref)
citl <- function(t, e, S_ref, t_ref = 24) {
  ok <- !is.na(S_ref)
  km <- .km_curve(t[ok], e[ok])
  O <- 1 - .step_at(km$time, km$surv, t_ref)
  E <- 1 - mean(S_ref[ok])
  if (O <= 0 || E <= 0) return(NA_real_)
  log(O / E)
}

# median absolute error (months) of the tertile KM median (port of median_abs_error_months)
mae_months <- function(t_te, e_te, lp_te, t_tr, e_tr, lp_tr) {
  cuts <- stats::quantile(lp_tr, c(1 / 3, 2 / 3), type = 7, names = FALSE)
  bin <- function(lp) 1L + (lp > cuts[1]) + (lp > cuts[2])
  btr <- bin(lp_tr)
  med <- vapply(1:3, function(k) {
    m <- btr == k
    if (sum(m) < 5) NA_real_ else .km_median(t_tr[m], e_tr[m])
  }, numeric(1))
  pred <- med[bin(lp_te)]
  obs <- e_te == 1
  if (!any(obs) || all(is.na(pred))) return(NA_real_)
  valid <- obs & !is.na(pred)
  if (!any(valid)) return(NA_real_)
  stats::median(abs(t_te[valid] - pred[valid]))
}

# fold_metrics: every metric for one set of predictions, as a one-row data.frame (columns n, events, METRICS).
#   t, e, lp, S (n x horizons, columns S_<h>), S_grid (n x ibs_grid, or NULL to skip the IBS): the evaluated people
#   t_ref, e_ref, lp_ref: reference data (training fold, or the pooled predictions themselves) for the censoring KM of
#   the AUC and for the MAE tertiles. CalSlope, CITL, Brier and C use the evaluated data only.
#   CITL is reported at 12 and 24 (when those horizons are in S); AUC_<h>, Brier_<h> for 12 and 24.
#   scale, k: the model's, for the model-consistent CalSlope. A failed CalSlope refit gives NA and attr(, "notes").
fold_metrics <- function(t, e, lp, S, t_ref, e_ref, lp_ref, horizons = c(12, 24), S_grid = NULL,
                         ibs_grid = seq(6, 36, by = 1), scale = "odds", k = 2) {
  S <- as.matrix(S)
  colS <- function(h) {
    j <- match(paste0("S_", h), colnames(S))
    if (is.na(j)) j <- match(h, horizons)
    if (is.na(j)) rep(NA_real_, length(t)) else S[, j]
  }
  out <- data.frame(n = length(t), events = sum(e))
  out$C <- c_harrell(t, e, lp)
  for (h in c(12, 24)) {
    out[[paste0("AUC_", h)]] <- auc_uno(t_ref, e_ref, t, e, lp, h)
    out[[paste0("Brier_", h)]] <- if (h %in% horizons) brier_ipcw(t, e, colS(h), h) else NA_real_
  }
  out$IBS <- if (is.null(S_grid)) NA_real_ else integrated_brier(t, e, S_grid, ibs_grid)
  cs <- calib_slope_rp(t, e, lp, scale, k)
  out$CalSlope <- as.numeric(cs)
  out$CalSlope_cox <- calib_slope(t, e, lp)
  for (h in c(12, 24)) out[[paste0("CITL_", h)]] <- if (h %in% horizons) citl(t, e, colS(h), h) else NA_real_
  out$MAE <- mae_months(t, e, lp, t_ref, e_ref, lp_ref)
  out <- out[, c("n", "events", METRICS)]
  if (!is.null(attr(cs, "error"))) attr(out, "notes") <- paste("CalSlope refit failed:", attr(cs, "error"))
  out
}

# ── folds, RNG, parallel ─────────────────────────────────────────────────────────────────────────────────────────────
# run expr with a fixed seed (Mersenne-Twister, Rejection sampling) and restore the caller's RNG state afterwards
.with_seed <- function(seed, expr) {
  had <- exists(".Random.seed", envir = globalenv(), inherits = FALSE)
  if (had) old <- get(".Random.seed", envir = globalenv())
  old_kind <- RNGkind()
  on.exit({
    RNGkind(old_kind[1], old_kind[2], old_kind[3])
    if (had) assign(".Random.seed", old, envir = globalenv()) else if (exists(".Random.seed", envir = globalenv()))
      rm(".Random.seed", envir = globalenv())
  })
  set.seed(seed, kind = "Mersenne-Twister", normal.kind = "Inversion", sample.kind = "Rejection")
  expr
}

# make_folds: n x repeats integer matrix of fold ids (1..folds), like sklearn RepeatedKFold(shuffle): each repeat is a
# fresh random permutation cut into folds of size n %/% folds (the first n %% folds folds one larger).
make_folds <- function(n, folds = 20, repeats = 5, seed = 2026) {
  if (folds < 2 || folds > n) stop("folds must be between 2 and n")
  sizes <- rep(n %/% folds, folds) + c(rep(1L, n %% folds), rep(0L, folds - n %% folds))
  lab <- rep(seq_len(folds), sizes)
  .with_seed(seed, {
    M <- matrix(0L, n, repeats)
    for (r in seq_len(repeats)) M[sample.int(n), r] <- lab
    M
  })
}

.task_seed <- function(seed, s, r, f) as.integer((seed + 1000003 * s + 10007 * r + f) %% .Machine$integer.max)

# engine_plan(jobs): set a multisession plan once for a whole script (workers are reused by every cv_spline call);
# engine_plan(1) goes back to sequential.
engine_plan <- function(jobs) {
  if (jobs <= 1) {
    future::plan(future::sequential)
    return(invisible(1))
  }
  # Workers start WITHOUT the project's .Rprofile (renv activation in every worker is slow and timed out on Windows),
  # with this session's library paths so they find the same packages. If they still cannot start: one core, with a message.
  cl <- tryCatch(parallelly::makeClusterPSOCK(jobs, rscript_args = "--no-init-file", rscript_libs = .libPaths(),
                                              connectTimeout = 600, verbose = FALSE),
                 error = function(e) e)
  if (inherits(cl, "error")) {
    say("NOTE: could not start ", jobs, " parallel workers (", conditionMessage(cl), "); running on 1 core instead (slower)")
    future::plan(future::sequential)
    return(invisible(1))
  }
  future::plan(future::cluster, workers = cl)
  invisible(jobs)
}

.run_tasks <- function(tasks, FUN, jobs) {
  if (jobs <= 1 || future::nbrOfWorkers() <= 1) return(lapply(tasks, FUN))   # never start a second set of workers here
  # load survival in the worker before FUN runs: without it the first task on each worker subsets a Surv object with
  # the default `[` (no [.Surv method registered yet), every Cox fit in that task fails, and the task comes back as NA
  # (step 11 lost bootstraps 1, 101, ..., 901 this way with 10 workers)
  future.apply::future_lapply(tasks, function(t) { loadNamespace("survival"); FUN(t) },
                              future.seed = TRUE, future.scheduling = 1)
}

# ── cross-validation ─────────────────────────────────────────────────────────────────────────────────────────────────
# one task = one (shuffle s, repeat r): fit every fold of repeat r (train fold with shuffle_feats permuted when s > 0),
# then the per-seed metrics of that repeat. Real run is s = 0.
.cv_task <- function(task, dat, foldmat, spec) {
  s <- task$s
  r <- task$r
  fv <- foldmat[, r]
  n <- nrow(dat)
  H <- spec$horizons
  G <- spec$ibs_grid
  allh <- c(H, G)
  te_t <- dat[[spec$eval_time_col]]
  e_all <- dat[[spec$event_col]]
  lp_oof <- rep(NA_real_, n)
  S_oof <- matrix(NA_real_, n, length(allh))
  need_fold <- s == 0 || spec$per_seed == "fold_mean"
  folds_out <- list()
  fails <- list()
  for (f in sort(unique(fv))) {
    te <- which(fv == f)
    tr <- which(fv != f)
    dtr <- dat[tr, , drop = FALSE]
    if (s > 0) {
      perm <- .with_seed(.task_seed(spec$seed, s, r, f), sample.int(length(tr)))
      dtr[spec$shuffle_feats] <- dtr[perm, spec$shuffle_feats, drop = FALSE]
    }
    fit <- fit_spline(dtr, spec$feats, spec$time_col, k = spec$k, scale = spec$scale, engine = spec$engine,
                      knot_rule = spec$knot_rule, penalizer = spec$penalizer, event_col = spec$event_col)
    row <- data.frame(rep = r, fold = f, n_train = length(tr), n_test = length(te), events_test = sum(e_all[te]),
                      ok = fit$ok)
    if (!fit$ok) {
      fails[[length(fails) + 1]] <- data.frame(shuffle = s, rep = r, fold = f, stage = "fit", error = fit$error)
      if (need_fold) folds_out[[length(folds_out) + 1]] <- row
      next
    }
    pr <- predict_spline(fit, dat[te, , drop = FALSE], allh)
    lp_oof[te] <- pr$lp
    S_oof[te, ] <- pr$S
    if (need_fold) {
      lp_tr <- predict_spline(fit, dtr, numeric(0))$lp
      m <- tryCatch(fold_metrics(te_t[te], e_all[te], pr$lp, pr$S[, seq_along(H), drop = FALSE],
                                 dtr[[spec$eval_time_col]], dtr[[spec$event_col]], lp_tr, H,
                                 if (length(G)) pr$S[, length(H) + seq_along(G), drop = FALSE] else NULL, G,
                                 scale = spec$scale, k = spec$k),
                    error = function(err) err)
      if (inherits(m, "error")) {
        fails[[length(fails) + 1]] <- data.frame(shuffle = s, rep = r, fold = f, stage = "fold_metrics",
                                                 error = conditionMessage(m))
      } else {
        if (!is.null(attr(m, "notes")))
          fails[[length(fails) + 1]] <- data.frame(shuffle = s, rep = r, fold = f, stage = "fold_metrics",
                                                   error = attr(m, "notes"))
        row <- cbind(row, m[, METRICS])
      }
      folds_out[[length(folds_out) + 1]] <- row
    }
  }
  valid <- !is.na(lp_oof)
  seed_row <- data.frame(rep = r, n_valid = sum(valid), n_fail = sum(!valid))
  if (spec$per_seed == "pooled") {
    if (sum(valid) >= 10) {
      m <- tryCatch(fold_metrics(te_t[valid], e_all[valid], lp_oof[valid], S_oof[valid, seq_along(H), drop = FALSE],
                                 te_t[valid], e_all[valid], lp_oof[valid], H,
                                 if (length(G)) S_oof[valid, length(H) + seq_along(G), drop = FALSE] else NULL, G,
                                 scale = spec$scale, k = spec$k),
                    error = function(err) err)
      if (inherits(m, "error")) {
        fails[[length(fails) + 1]] <- data.frame(shuffle = s, rep = r, fold = NA_integer_, stage = "pooled_metrics",
                                                 error = conditionMessage(m))
        m <- NULL
      } else if (!is.null(attr(m, "notes"))) {
        fails[[length(fails) + 1]] <- data.frame(shuffle = s, rep = r, fold = NA_integer_, stage = "pooled_metrics",
                                                 error = attr(m, "notes"))
      }
    } else m <- NULL
    if (is.null(m)) m <- as.data.frame(setNames(as.list(rep(NA_real_, length(METRICS))), METRICS))
    seed_row <- cbind(seed_row, m[, METRICS])
  } else {
    pf <- do.call(rbind, folds_out)
    seed_row <- cbind(seed_row, as.data.frame(lapply(setNames(METRICS, METRICS), function(mm)
      if (mm %in% names(pf)) mean(pf[[mm]], na.rm = TRUE) else NA_real_)))
  }
  list(s = s, r = r, per_fold = if (length(folds_out)) do.call(rbind, folds_out) else NULL, per_seed = seed_row,
       lp = if (s == 0) lp_oof, S = if (s == 0) S_oof[, seq_along(H), drop = FALSE],
       failures = if (length(fails)) do.call(rbind, fails) else NULL)
}

# cv_spline: repeated K-fold CV of fit_spline(feats) with an optional train-only shuffle null.
#   df             complete analysis frame (one row per participant) with id_col, time_col, event_col, feats
#   folds          number of folds, or an n x repeats matrix of fold ids (then repeats and seed do not place folds)
#   shuffle_feats  columns to permute (jointly) within each training fold for the null; n_shuffles of them
#   jobs           workers (future multisession; 1 = sequential). Results do not depend on jobs.
#   per_seed       "pooled" (metrics on the pooled out-of-fold predictions of each repeat) or "fold_mean"
#   eval_time_col  time used for evaluation (default time_col); S-based metrics assume the same time origin
#   ibs_grid       grid for the integrated Brier score (NULL to skip)
# Returns list(
#   per_fold          real run, one row per (rep, fold): n_train, n_test, events_test, ok, METRICS (fold-level)
#   per_seed          real run, one row per rep: n_valid, n_fail, METRICS (definition per `per_seed`)
#   per_seed_foldmean real run, fold-level METRICS averaged per rep (na.rm)
#   oof               one row per participant in df order: id, time (eval), event, lp, S_<h> = mean over repeats of
#                     the out-of-fold predictions, n_rep = repeats with a prediction (NA when 0)
#   oof_by_rep        list(lp = n x repeats matrix, S_<h> = n x repeats matrices), rows in df order, rownames = id
#   shuffles          one row per shuffle: shuffle, n_fail, METRICS = mean over repeats of the per-seed value
#   shuffle_per_seed  one row per (shuffle, rep)
#   failures          one row per failed fit or metric computation: run, shuffle, rep, fold, stage, error
#   info              settings, n, events, number of fits and failed fits, seconds)
cv_spline <- function(df, feats, time_col, repeats = 5, folds = 20, seed = 2026, shuffle_feats = NULL,
                      n_shuffles = 0, jobs = 1, engine = ENGINE_DEFAULT, horizons = c(12, 24), k = 2, scale = "odds",
                      knot_rule = "flexsurv", penalizer = 0, per_seed = c("pooled", "fold_mean"),
                      eval_time_col = time_col, ibs_grid = seq(6, 36, by = 1), id_col = "id", event_col = "event") {
  t0 <- proc.time()[["elapsed"]]
  per_seed <- match.arg(per_seed)
  engine <- match.arg(engine, c("fast", "flexsurv"))
  need <- unique(c(id_col, time_col, eval_time_col, event_col, feats))
  miss <- setdiff(need, names(df))
  if (length(miss)) stop("cv_spline: columns not in df: ", paste(miss, collapse = ", "), call. = FALSE)
  if (n_shuffles > 0) {
    if (!length(shuffle_feats)) stop("cv_spline: n_shuffles > 0 needs shuffle_feats", call. = FALSE)
    if (!all(shuffle_feats %in% feats)) stop("cv_spline: shuffle_feats must be among feats", call. = FALSE)
  }
  dat <- as.data.frame(df)[, need, drop = FALSE]
  if (!all(stats::complete.cases(dat[, setdiff(need, id_col), drop = FALSE])))
    stop("cv_spline: missing values in time/event/feats; pass complete_frame(df, feats, time_col)", call. = FALSE)
  if (any(dat[[time_col]] <= 0) || any(dat[[eval_time_col]] <= 0)) stop("cv_spline: non-positive times", call. = FALSE)
  if (anyDuplicated(dat[[id_col]])) stop("cv_spline: duplicated ids; one row per participant", call. = FALSE)
  n <- nrow(dat)
  foldmat <- if (is.matrix(folds)) {
    if (nrow(folds) != n) stop("cv_spline: fold matrix must have nrow(df) rows", call. = FALSE)
    storage.mode(folds) <- "integer"
    folds
  } else make_folds(n, folds, repeats, seed)
  R <- ncol(foldmat)
  spec <- list(feats = feats, time_col = time_col, eval_time_col = eval_time_col, event_col = event_col, k = k,
               scale = scale, engine = engine, knot_rule = knot_rule, penalizer = penalizer, horizons = horizons,
               ibs_grid = if (is.null(ibs_grid)) numeric(0) else ibs_grid, per_seed = per_seed, seed = seed,
               shuffle_feats = shuffle_feats)
  grid <- expand.grid(r = seq_len(R), s = 0:n_shuffles)
  tasks <- lapply(seq_len(nrow(grid)), function(i) list(s = grid$s[i], r = grid$r[i]))
  # .cv_task and the functions it calls are found by future's global detection (they live in the sourcing env)
  res <- .run_tasks(tasks, function(task) .cv_task(task, dat, foldmat, spec), jobs)

  real <- res[vapply(res, function(x) x$s == 0, logical(1))]
  shuf <- res[vapply(res, function(x) x$s > 0, logical(1))]
  per_fold <- do.call(rbind, lapply(real, `[[`, "per_fold"))
  per_seed_df <- do.call(rbind, lapply(real, `[[`, "per_seed"))
  pf_ok <- per_fold[per_fold$ok, , drop = FALSE]
  per_seed_fm <- do.call(rbind, lapply(seq_len(R), function(r) {
    x <- pf_ok[pf_ok$rep == r, , drop = FALSE]
    data.frame(rep = r, n_folds_ok = nrow(x),
               as.data.frame(lapply(setNames(METRICS, METRICS), function(m)
                 if (m %in% names(x) && nrow(x)) mean(x[[m]], na.rm = TRUE) else NA_real_)))
  }))
  ord <- order(vapply(real, `[[`, numeric(1), "r"))
  lpm <- do.call(cbind, lapply(real[ord], `[[`, "lp"))
  rownames(lpm) <- dat[[id_col]]
  oof_by_rep <- list(lp = lpm)
  for (j in seq_along(horizons)) {
    m <- do.call(cbind, lapply(real[ord], function(x) x$S[, j]))
    rownames(m) <- dat[[id_col]]
    oof_by_rep[[paste0("S_", horizons[j])]] <- m
  }
  nrep <- rowSums(!is.na(lpm))
  oof <- data.frame(id = dat[[id_col]], time = dat[[eval_time_col]], event = dat[[event_col]],
                    lp = ifelse(nrep > 0, rowMeans(lpm, na.rm = TRUE), NA_real_), stringsAsFactors = FALSE)
  for (j in seq_along(horizons)) {
    m <- oof_by_rep[[paste0("S_", horizons[j])]]
    oof[[paste0("S_", horizons[j])]] <- ifelse(nrep > 0, rowMeans(m, na.rm = TRUE), NA_real_)
  }
  oof$n_rep <- unname(nrep)
  rownames(oof) <- NULL
  shuffle_per_seed <- NULL
  shuffles <- NULL
  if (length(shuf)) {
    shuffle_per_seed <- do.call(rbind, lapply(shuf, function(x) cbind(shuffle = x$s, x$per_seed)))
    shuffle_per_seed <- shuffle_per_seed[order(shuffle_per_seed$shuffle, shuffle_per_seed$rep), ]
    rownames(shuffle_per_seed) <- NULL
    shuffles <- do.call(rbind, lapply(split(shuffle_per_seed, shuffle_per_seed$shuffle), function(x)
      data.frame(shuffle = x$shuffle[1], n_fail = sum(x$n_fail),
                 as.data.frame(lapply(setNames(METRICS, METRICS), function(m) {
                   v <- x[[m]]
                   if (all(is.na(v))) NA_real_ else mean(v, na.rm = TRUE)
                 })))))
    rownames(shuffles) <- NULL
  }
  fl <- do.call(rbind, lapply(res, `[[`, "failures"))
  failures <- if (is.null(fl)) data.frame(run = character(), shuffle = integer(), rep = integer(), fold = integer(),
                                          stage = character(), error = character()) else
    cbind(run = ifelse(fl$shuffle == 0, "real", "shuffle"), fl)
  n_fits <- length(res) * max(foldmat)
  info <- list(feats = feats, shuffle_feats = shuffle_feats, time_col = time_col, eval_time_col = eval_time_col,
               n = n, events = sum(dat[[event_col]]), repeats = R, folds = max(foldmat), seed = seed,
               n_shuffles = n_shuffles, engine = engine, k = k, scale = scale, knot_rule = knot_rule,
               penalizer = penalizer, horizons = horizons, ibs_grid = ibs_grid, per_seed = per_seed,
               n_fits = n_fits, n_failed_fits = sum(failures$stage == "fit"), n_metric_failures = sum(failures$stage != "fit"),
               seconds = proc.time()[["elapsed"]] - t0)
  rownames(per_fold) <- NULL
  rownames(per_seed_df) <- NULL
  list(per_fold = per_fold, per_seed = per_seed_df, per_seed_foldmean = per_seed_fm, oof = oof,
       oof_by_rep = oof_by_rep, shuffles = shuffles, shuffle_per_seed = shuffle_per_seed, failures = failures,
       info = info)
}

# ── small helpers ────────────────────────────────────────────────────────────────────────────────────────────────────
# shuffle p-value: (number of shuffles at least as good as the real value + 1) / (number of shuffles + 1).
# NA shuffles are dropped (and do not count in the denominator).
shuffle_p <- function(real, shuffles, higher_better = TRUE) {
  s <- shuffles[!is.na(shuffles)]
  if (!length(s) || is.na(real)) return(NA_real_)
  hits <- if (higher_better) sum(s >= real) else sum(s <= real)
  (hits + 1) / (length(s) + 1)
}

# pool_metrics_mi: per-seed tables from several imputed datasets -> one row per (by..., metric):
#   mean        mean over imputations of the per-imputation mean over seeds (rows)
#   sd_between  SD over imputations of those per-imputation means
#   sd_within   mean over imputations of the SD over seeds
#   n_imp       imputations with a non-missing value
# by: grouping columns present in every table (e.g. "config"); metrics: default = METRICS present.
pool_metrics_mi <- function(per_seed_list, by = NULL, metrics = NULL) {
  if (!length(per_seed_list)) stop("pool_metrics_mi: empty list")
  if (is.null(metrics)) metrics <- intersect(METRICS, names(per_seed_list[[1]]))
  key <- function(x) if (length(by)) do.call(paste, c(x[by], sep = "\r")) else rep("all", nrow(x))
  per_imp <- do.call(rbind, lapply(seq_along(per_seed_list), function(i) {
    x <- as.data.frame(per_seed_list[[i]])
    kk <- key(x)
    do.call(rbind, lapply(unique(kk), function(g) {
      xi <- x[kk == g, , drop = FALSE]
      data.frame(imp = i, key = g, xi[1, by, drop = FALSE], metric = metrics,
                 m = vapply(metrics, function(m) mean(xi[[m]], na.rm = TRUE), numeric(1)),
                 s = vapply(metrics, function(m) stats::sd(xi[[m]], na.rm = TRUE), numeric(1)),
                 row.names = NULL, check.names = FALSE)
    }))
  }))
  per_imp$m[is.nan(per_imp$m)] <- NA
  out <- do.call(rbind, lapply(split(per_imp, list(per_imp$key, per_imp$metric), drop = TRUE), function(x)
    data.frame(x[1, by, drop = FALSE], metric = x$metric[1], mean = mean(x$m, na.rm = TRUE),
               sd_between = if (sum(!is.na(x$m)) > 1) stats::sd(x$m, na.rm = TRUE) else NA_real_,
               sd_within = mean(x$s, na.rm = TRUE), n_imp = sum(!is.na(x$m)), row.names = NULL, check.names = FALSE)))
  out$metric <- factor(out$metric, levels = metrics)
  out <- out[do.call(order, c(unname(as.list(out[by])), list(out$metric))), , drop = FALSE]
  out$metric <- as.character(out$metric)
  rownames(out) <- NULL
  out
}
