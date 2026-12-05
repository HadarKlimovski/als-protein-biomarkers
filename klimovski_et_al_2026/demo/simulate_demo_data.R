# demo/simulate_demo_data.R
# =========================
# Writes a small SIMULATED dataset (no patient data) in the input formats the analysis scripts read, so the code can
# be run end to end without access to the cohorts. Base R only; deterministic (seed 2026).
#
# Usage (from the repository root)
#   Rscript demo/simulate_demo_data.R [--n-tel 300] [--n-oxf 250] [--seed 2026]
#
# Outputs (demo/data/, ignored by git)
#   tel_aviv_demo.csv     Tel Aviv format: one row per patient, the raw clinical columns read by R_helpers/R/cohort_tel.R,
#                         then 630 protein columns (log2 intensities). Read by --cohort tel.
#   oxford_demo.csv       pipeline format: one row per participant, the standard columns of R_helpers/R/common.R
#                         (id, time_samp, event, age_onset, sex_female, ...), NfL (nfl_olink) and the same 630 proteins
#                         (NPX-like scale). Read by --cohort oxford.
#   project/...           the same Tel Aviv file and the 630-protein list at the paths the Figure 2 Python screen
#                         expects under KLIMOVSKI_ROOT (export KLIMOVSKI_ROOT=demo/data/project).
#
# Simulation
#   Proteins: 630 names from R_helpers/reference/tel_proteins.txt (incl. GSN, IGFBP2, MEGF10), independent normals,
#   ~3% missing at random in the non-key proteins. Survival from sampling: exponential, log-hazard =
#   0.03 (age at onset - 60) + 0.4 bulbar + 0.5 z(ALSFRS-R slope) - 0.3 z(delay)
#   - 0.51 z(GSN) + 0.41 z(IGFBP2) + 0.41 z(MEGF10)  [HR per SD 0.60, 1.50, 1.50]  (+ 0.4 z(NfL) in the Oxford-like file)
#   baseline median ~ 30 months; uniform administrative censoring, ~70% deaths. All other proteins have no effect, so a
#   correct run recovers the three key proteins at the top of the screen and few or no false positives.

args <- commandArgs(TRUE)
opt <- function(name, default) {
  i <- match(paste0("--", name), args)
  if (is.na(i)) default else as.numeric(args[i + 1])
}
N_TEL <- opt("n-tel", 300)
N_OXF <- opt("n-oxf", 250)
SEED <- opt("seed", 2026)

here <- local({
  a <- commandArgs(FALSE)
  f <- sub("^--file=", "", a[grepl("^--file=", a)])
  if (length(f)) dirname(normalizePath(f[1])) else file.path(getwd(), "demo")
})
repo <- dirname(here)
KEY <- c(GSN = log(0.60), IGFBP2 = log(1.50), MEGF10 = log(1.50))

ref <- readLines(file.path(repo, "R_helpers", "reference", "tel_proteins.txt"), warn = FALSE)
ref <- ref[grepl("^[A-Z0-9]+$", ref)]              # single-gene names valid on both platforms
set.seed(SEED)
proteins <- c(names(KEY), sample(setdiff(ref, names(KEY)), 630 - length(KEY)))
proteins <- sort(proteins)

z <- function(x) (x - mean(x)) / sd(x)

simulate <- function(n, nfl = FALSE) {
  age_onset <- round(rnorm(n, 60, 11), 1)
  sex_male <- rbinom(n, 1, 0.58)
  bulbar <- rbinom(n, 1, 0.28)
  delay <- round(pmax(2, rlnorm(n, log(18), 0.6)), 1)          # months, onset -> sampling
  alsfrs <- pmax(5, pmin(47, round(48 - delay * rlnorm(n, log(0.6), 0.6))))
  slope <- round((48 - alsfrs) / delay, 3)
  fvc <- round(pmin(130, pmax(20, rnorm(n, 85 - 10 * bulbar, 20))))
  fvc[sample(n, round(0.15 * n))] <- NA                         # FVC partly missing, as in the cohorts
  c9 <- rbinom(n, 1, 0.08)
  P <- matrix(rnorm(n * length(proteins)), n, dimnames = list(NULL, proteins))
  lp <- 0.03 * (age_onset - 60) + 0.4 * bulbar + 0.5 * z(slope) - 0.3 * z(log(delay)) +
        drop(P[, names(KEY)] %*% KEY)
  nfl_z <- rnorm(n)
  if (nfl) lp <- lp + 0.4 * nfl_z
  t_event <- rexp(n, rate = log(2) / 30 * exp(lp))
  t_cens <- runif(n, 24, 96)
  time <- round(pmax(0.1, pmin(t_event, t_cens)), 2)
  event <- as.integer(t_event <= t_cens)
  miss <- matrix(runif(n * length(proteins)) < 0.03, n)
  miss[, match(names(KEY), proteins)] <- FALSE
  P[miss] <- NA
  list(age_onset = age_onset, sex_male = sex_male, bulbar = bulbar, delay = delay, alsfrs = alsfrs, slope = slope,
       fvc = fvc, c9 = c9, P = P, time = time, event = event, nfl_z = nfl_z)
}

# ── Tel Aviv format (raw columns; proteins are every numeric column after ALSFRS_score except FVC) ──────────────────
s <- simulate(N_TEL)
tel <- data.frame(
  patient_id = sprintf("DEMO_T%03d", seq_len(N_TEL)), sample_number = seq_len(N_TEL), `Dg_als=1` = 1,
  Sex = s$sex_male, Age_Onset = s$age_onset, age_at_blood_draw = round(s$age_onset + s$delay / 12, 1),
  `B=1_L=0` = s$bulbar, Genetics_C9 = s$c9, disease_duration_at_draw_months = s$delay, alsfrs_slope = s$slope,
  survival_from_blood_draw_months = s$time, survival_from_onset_months = round(s$time + s$delay, 2),
  event_dead = s$event, ALSFRS_score = s$alsfrs, FVC = s$fvc,
  round(20 + 1.2 * s$P, 3), check.names = FALSE)

# ── Oxford-like file in the pipeline's own format (standard columns, upper-case protein names) ───────────────────────
o <- simulate(N_OXF, nfl = TRUE)
oxf <- data.frame(
  id = sprintf("DEMO_O%03d", seq_len(N_OXF)), time_samp = o$time, time_onset = round(o$time + o$delay, 2),
  event = o$event, age_samp = round(o$age_onset + o$delay / 12, 1), age_onset = o$age_onset,
  sex_female = 1 - o$sex_male, bulbar = o$bulbar, delay = o$delay, slope = o$slope, alsfrs = o$alsfrs,
  fvc = o$fvc, c9 = o$c9, nfl_olink = round(3 + 0.8 * o$nfl_z, 3),
  round(0.8 * o$P, 3), check.names = FALSE)

dd <- file.path(here, "data")
dir.create(dd, showWarnings = FALSE)
write.csv(tel, file.path(dd, "tel_aviv_demo.csv"), row.names = FALSE, na = "")
write.csv(oxf, file.path(dd, "oxford_demo.csv"), row.names = FALSE, na = "")

# the Figure 2 Python screen reads fixed paths under KLIMOVSKI_ROOT
base <- file.path(dd, "project", "proteomics", "revisions", "data", "new _data_for_revisions")
dir.create(file.path(base, "tel_aviv"), recursive = TRUE, showWarnings = FALSE)
dir.create(file.path(base, "oxford"), recursive = TRUE, showWarnings = FALSE)
write.csv(tel, file.path(base, "tel_aviv", "tel_aviv_cohort_351.csv"), row.names = FALSE, na = "")
writeLines(proteins, file.path(base, "oxford", "overlap_630_proteins.txt"))

cat(sprintf("Tel Aviv demo: %d patients, %d deaths, %d proteins -> %s\n", nrow(tel), sum(tel$event_dead),
            length(proteins), file.path(dd, "tel_aviv_demo.csv")))
cat(sprintf("Oxford demo:   %d patients, %d deaths, %d proteins + NfL -> %s\n", nrow(oxf), sum(oxf$event),
            length(proteins), file.path(dd, "oxford_demo.csv")))
cat(sprintf("Figure 2 layout: export KLIMOVSKI_ROOT=%s\n", file.path(dd, "project")))
