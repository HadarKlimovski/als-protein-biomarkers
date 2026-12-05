# R/cohort_oxford.R
# =================
# Loader for the Oxford "Olink + Demographics" table (sourced by load_cohort() in R/common.R).
#
# The table is long format: one row per serum sample, one column per feature, the 5,415 Olink proteins after the
# column "alpha". A participant (UNIQUE_PARTICIPANT_ID) with repeat samples has one row per sample, each with its own
# SampleID and ONSET_TO_SAMPLING_DELTA. There is no visit-time column: time since onset at a sample is
# AGE_AT_SAMPLING - AGE_AT_SYMPTOM_ONSET.
#
# What I do
#   1  all rows are ALS (the file is already filtered); only with --groups do I keep rows whose GROUP is in that list
#   2  optionally keep serum rows only (--sample-filter serum: rows with SERUM_LONGITUDINAL_NUMBER filled)
#   3  derive the standard columns (see R/common.R) for every row, checking units on the way:
#        AGE_AT_DEAD_OR_CENSORED days or years; ONSET_TO_SAMPLING_DELTA days, months or years;
#        ALSFRSR_RATE per month, week or day and its sign
#   4  order each participant's samples by ONSET_TO_SAMPLING_DELTA (then age at sampling, then visit number)
#   5  base = each participant's first sample; long = all samples
# Every decision is written to the notes, which the scripts print and keep in their reports.

OXFORD_CLINICAL <- c(
  "UNIQUE_PARTICIPANT_ID", "VisID", "SUBJECT_ID", "ENCOUNTER_ID", "LONGITUDINAL_ENCOUNTER_NUMBER", "CSF_OLINK_MANIFEST",
  "CSF_LONGITUDINAL_NUMBER", "SampleID", "SERUM_LONGITUDINAL_NUMBER", "BRAIN_TISSUE_NUMBER", "COHORT", "SAMPLE_YEAR",
  "AGE_AT_SYMPTOM_ONSET", "AGE_AT_DIAGNOSIS", "AGE_AT_SAMPLING", "ONSET_TO_SAMPLING_DELTA", "AGE_AT_DEAD_OR_CENSORED",
  "DEAD_OR_CENSORED", "GENDER", "ETHNICITY", "HANDEDNESS", "GROUP", "FURTHER_INFORMATION", "PATHOGENIC_VARIANT",
  "WEAKNESS_SITE", "WEAKNESS_SIDE", "RILUZOLE", "BODY_MASS_INDEX", "FORCED_VITAL_CAPACITY", "ALSFRSR_BULBAR",
  "ALSFRSR_FINE_MOTOR", "ALSFRSR_GROSS_MOTOR", "ALSFRSR_RESPIRATORY", "ALSFRSR_SCORE", "ALSFRSR_RATE",
  "COGNITIVE_BEHAVIOURAL_IMPAIRMENT", "BULBAR_WEAKNESS", "BULBAR_WASTING", "BULBAR_FASCICULATION", "BULBAR_HYPERREFLEXIA",
  "RIGHT_ARM_WEAKNESS", "RIGHT_ARM_WASTING", "RIGHT_ARM_FASCICULATION", "RIGHT_ARM_HYPERREFLEXIA", "LEFT_ARM_WEAKNESS",
  "LEFT_ARM_WASTING", "LEFT_ARM_FASCICULATION", "LEFT_ARM_HYPERREFLEXIA", "RIGHT_LEG_WEAKNESS", "RIGHT_LEG_WASTING",
  "RIGHT_LEG_FASCICULATION", "RIGHT_LEG_HYPERREFLEXIA", "LEFT_LEG_WEAKNESS", "LEFT_LEG_WASTING", "LEFT_LEG_FASCICULATION",
  "LEFT_LEG_HYPERREFLEXIA", "VITRUVIAN_SCORE", "ECAS_ALS_SUBSCORE", "ECAS_NONALS_SUBSCORE", "ECAS_SCORE",
  "TRAIL_MAKING_A", "TRAIL_MAKING_B", "ADDENBROOKES_SCORE", "VERBAL_FLUENCY_PWORDS", "VERBAL_FLUENCY_ANIMALS",
  "MEMORY_RECALL", "CSF_NFL_PGML_MSD", "CSF_PNFH_NGML_ELISA", "CSF_CHIT1_PGML_ELISA", "CSF_CHI3L1_PGML_ELISA",
  "CSF_CHI3L2_PGML_ELISA", "CSF_CRP_NGML_ELISA", "SERUM_NFL_PGML_MSD", "SERUM_PNFH_PGML_ELISA", "SERUM_CHIT1_PGML_ELISA",
  "SERUM_CHI3L1_PGML_ELISA", "SERUM_CHI3L2_PGML_ELISA", "SERUM_FERRITIN_UGL_CMIA", "SERUM_COMPLEMENT_C3_MGDL_TURBID",
  "SERUM_COMPLEMENT_C4_MGDL_TURBID", "PLASMA_NFL_PGML_MSD", "PLASMA_CREATINE_KINASE_UL_NAC", "PLASMA_CRP_MGL_PETIA", "alpha",
  "alpha_bl", "ONSET_TO_DEATH_DELTA", "SURVIVAL_TIME_DAYS")   # SURVIVAL_TIME_DAYS: release of 2026-11-02; the others: two columns in the real file that are not in the column list: not proteins

load_oxford <- function(path, args, verbose = TRUE) {
  notes <- character()
  note <- function(...) {
    m <- paste0(...)
    notes <<- c(notes, m)
    if (verbose) say("[oxford] ", m)
  }
  raw <- as.data.frame(data.table::fread(path, na.strings = c("", "NA"), showProgress = FALSE, check.names = FALSE))
  # a file already in the pipeline's own format (the cleaned baseline written by an earlier run, one row per participant):
  # used as it is; proteins = the upper-case numeric columns (Olink names); no repeat samples, so 09 has nothing to do
  if (all(c("id", "time_samp", "event", "age_samp", "sex_female") %in% names(raw))) {
    prot <- names(raw)[grepl("^[A-Z0-9]+$", names(raw)) & vapply(raw, is.numeric, logical(1))]
    raw$id <- as.character(raw$id)
    note(nrow(raw), " rows, ", ncol(raw), " columns read; pipeline-format file (cleaned baseline): used as it is, no repeat samples")
    note(length(prot), " protein columns; key proteins present: ", paste(intersect(c(KEY_PROTEINS, "NEFL"), prot), collapse = ", "),
         "; NfL from nfl_olink")
    gt <- data.frame(group = "ALL", n_participants = length(unique(raw$id)), n_samples = nrow(raw), kept = TRUE)
    return(list(base = raw, long = raw, proteins = prot, notes = notes, groups = gt))
  }
  need <- c("UNIQUE_PARTICIPANT_ID", "AGE_AT_SAMPLING", "AGE_AT_SYMPTOM_ONSET", "AGE_AT_DEAD_OR_CENSORED", "DEAD_OR_CENSORED", "GENDER")
  miss <- setdiff(need, names(raw))
  if (length(miss)) stop("columns missing from the Oxford file: ", paste(miss, collapse = ", "), call. = FALSE)
  col <- function(n) if (n %in% names(raw)) raw[[n]] else rep(NA, nrow(raw))
  note(nrow(raw), " rows, ", ncol(raw), " columns read")

  # 1 ALS rows
  groups_tab <- data.frame(group = "ALL", n_participants = length(unique(raw$UNIQUE_PARTICIPANT_ID)), n_samples = nrow(raw), kept = TRUE)
  # decision 2026-10-16: the Oxford file is already ALS only, so GROUP is NOT used to filter rows unless --groups is given
  groups <- args$groups
  if (is.null(groups) || !nzchar(groups)) groups <- Sys.getenv("OXFORD_GROUPS", "")
  keep_vals <- toupper(trimws(strsplit(groups, ",")[[1]]))
  if (!nzchar(groups)) note("GROUP not used to filter: all rows are taken as ALS")
  if (nzchar(groups) && "GROUP" %in% names(raw)) {
    g <- txt(raw$GROUP)
    tab <- table(ifelse(is.na(g), "<blank>", g))
    note("GROUP in the file: ", paste(sprintf("%s %s", names(tab), sup(tab)), collapse = ", "))
    if (!any(g %in% keep_vals)) stop("no row has GROUP in {", paste(keep_vals, collapse = ", "), "}; use --groups with the value(s) that mean ALS", call. = FALSE)
    gl <- ifelse(is.na(g), "<blank>", g)
    groups_tab <- data.frame(group = sort(unique(gl)), stringsAsFactors = FALSE)
    groups_tab$n_participants <- vapply(groups_tab$group, function(v) length(unique(raw$UNIQUE_PARTICIPANT_ID[gl == v])), numeric(1))
    groups_tab$n_samples <- vapply(groups_tab$group, function(v) sum(gl == v), numeric(1))
    groups_tab$kept <- groups_tab$group %in% keep_vals
    raw <- raw[g %in% keep_vals & !is.na(g), , drop = FALSE]
    note("kept GROUP in {", paste(keep_vals, collapse = ", "), "}: ", nrow(raw), " rows")
  }
  # 2 serum rows only (optional)
  for (cc in c("SERUM_LONGITUDINAL_NUMBER", "CSF_LONGITUDINAL_NUMBER", "CSF_OLINK_MANIFEST", "SampleID"))
    if (cc %in% names(raw)) note(cc, " filled in ", sum(!is.na(raw[[cc]])), " of ", nrow(raw), " rows")
  if (identical(args$sample_filter, "serum")) {
    if (!"SERUM_LONGITUDINAL_NUMBER" %in% names(raw)) stop("--sample-filter serum needs SERUM_LONGITUDINAL_NUMBER", call. = FALSE)
    raw <- raw[!is.na(raw$SERUM_LONGITUDINAL_NUMBER), , drop = FALSE]
    note("--sample-filter serum: kept ", nrow(raw), " rows with SERUM_LONGITUDINAL_NUMBER filled")
  }
  # 2b keep only listed samples (optional; decision 2026-11-09: Table 1 on the participants/samples Cory's full-panel file
  #    analysed): --keep-samples FILE, a CSV with UNIQUE_PARTICIPANT_ID and SERUM_LONGITUDINAL_NUMBER
  ks <- if (is.null(args$keep_samples)) "" else as.character(args$keep_samples)
  if (nzchar(ks)) {
    if (!file.exists(ks)) stop("--keep-samples file not found: ", ks, call. = FALSE)
    kl <- utils::read.csv(ks, stringsAsFactors = FALSE)
    if (!all(c("UNIQUE_PARTICIPANT_ID", "SERUM_LONGITUDINAL_NUMBER") %in% names(kl)))
      stop("--keep-samples needs columns UNIQUE_PARTICIPANT_ID and SERUM_LONGITUDINAL_NUMBER", call. = FALSE)
    kk <- paste(kl$UNIQUE_PARTICIPANT_ID, kl$SERUM_LONGITUDINAL_NUMBER)
    rk <- paste(raw$UNIQUE_PARTICIPANT_ID, raw$SERUM_LONGITUDINAL_NUMBER)
    n0 <- nrow(raw); p0 <- length(unique(raw$UNIQUE_PARTICIPANT_ID))
    raw <- raw[rk %in% kk, , drop = FALSE]
    note(sprintf("--keep-samples %s: %d listed samples; kept %d of %d rows (%d of %d participants); listed but not in this file: %s",
                 basename(ks), length(unique(kk)), nrow(raw), n0, length(unique(raw$UNIQUE_PARTICIPANT_ID)), p0, sup(sum(!unique(kk) %in% rk))))
  }
  col <- function(n) if (n %in% names(raw)) raw[[n]] else rep(NA, nrow(raw))

  # 3 standard columns
  age_s <- num(col("AGE_AT_SAMPLING"))
  age_o <- num(col("AGE_AT_SYMPTOM_ONSET"))
  age_e <- num(col("AGE_AT_DEAD_OR_CENSORED"))
  if (stats::median(age_e, na.rm = TRUE) > 1000) {
    age_e <- age_e / 365.25
    note("AGE_AT_DEAD_OR_CENSORED read as days (median ", round(stats::median(age_e, na.rm = TRUE) * 365.25), ")")
  } else note("AGE_AT_DEAD_OR_CENSORED read as years")
  ref_days <- (age_s - age_o) * 365.25
  if ("ONSET_TO_SAMPLING_DELTA" %in% names(raw) && any(!is.na(num(raw$ONSET_TO_SAMPLING_DELTA)))) {
    dl <- num(raw$ONSET_TO_SAMPLING_DELTA)
    r <- stats::median(dl / ifelse(ref_days > 30, ref_days, NA), na.rm = TRUE)
    unit <- if (is.na(r)) "days" else if (r > 0.8 && r < 1.25) "days" else if (r > 0.025 && r < 0.045) "months" else if (r > 0.0022 && r < 0.0034) "years" else NA
    if (is.na(unit)) stop(sprintf("ONSET_TO_SAMPLING_DELTA is %.3g times the age difference in days: not days, months or years", r), call. = FALSE)
    delay <- dl * c(days = 1 / DAYS_PER_MONTH, months = 1, years = 12)[[unit]]
    note("ONSET_TO_SAMPLING_DELTA read as ", unit, " (median ratio to the age difference ", signif(r, 3), ")")
    gap <- abs(delay - ref_days / DAYS_PER_MONTH)
    nbad <- sum(gap > 3, na.rm = TRUE)
    if (nbad) note("WARNING: ", sup(nbad), " rows where ONSET_TO_SAMPLING_DELTA and the age difference disagree by > 3 months")
  } else {
    delay <- ref_days / DAYS_PER_MONTH
    note("no ONSET_TO_SAMPLING_DELTA: delay = (AGE_AT_SAMPLING - AGE_AT_SYMPTOM_ONSET) x 12")
  }
  # decision 2026-11-02: when ONSET_TO_SAMPLING_DELTA is given, age at sampling = age at onset + delta. The release of
  # 2026-11-02 has AGE_AT_SAMPLING rounded (a third to whole years, and the same value at every visit for some
  # participants); onset + delta reproduces the unrounded ages of the October file to the day in 90% of participants.
  if (exists("unit", inherits = FALSE) && !is.na(unit)) {
    age_s_given <- age_s
    age_s <- age_o + delay / 12
    dd <- abs(age_s - age_s_given) * 365.25
    note(sprintf("age at sampling taken as AGE_AT_SYMPTOM_ONSET + ONSET_TO_SAMPLING_DELTA; differs from AGE_AT_SAMPLING by a median %.0f days, > 31 days in %s of %d rows, > 1 year in %s",
                 stats::median(dd, na.rm = TRUE), sup(sum(dd > 31, na.rm = TRUE)), sum(!is.na(dd)), sup(sum(dd > 365, na.rm = TRUE))))
  }
  if ("SURVIVAL_TIME_DAYS" %in% names(raw)) {   # release of 2026-11-02: check it against the ages (aggregate note only)
    st <- num(raw$SURVIVAL_TIME_DAYS); d1 <- abs(st - (age_e - age_s) * 365.25); d2 <- abs(st - (age_e - age_o) * 365.25)
    note(sprintf("SURVIVAL_TIME_DAYS vs ages: median |difference| %.0f days from sampling, %.0f days from onset; > 31 days from sampling in %s of %d rows",
                 stats::median(d1, na.rm = TRUE), stats::median(d2, na.rm = TRUE), sup(sum(d1 > 31, na.rm = TRUE)), sum(!is.na(st))))
  }
  alsfrs <- num(col("ALSFRSR_SCORE"))
  slope <- num(col("ALSFRSR_RATE"))
  own <- (48 - alsfrs) / ifelse(delay > 0.5, delay, NA)
  if (sum(!is.na(slope) & !is.na(own)) >= 10) {
    r <- stats::median(slope / ifelse(abs(own) > 0.05, own, NA), na.rm = TRUE)
    mult <- if (abs(abs(r) - 1) < 0.25) 1 else if (abs(abs(r) - 1 / DAYS_PER_MONTH) < 0.012) DAYS_PER_MONTH else
      if (abs(abs(r) - 12 / 52) < 0.06) 52 / 12 else NA
    if (is.na(mult)) {
      note("WARNING: ALSFRSR_RATE is ", signif(r, 3), " times (48 - ALSFRSR_SCORE) / delay in months; I use (48 - ALSFRSR_SCORE) / delay instead")
      slope <- own
    } else {
      slope <- slope * mult * sign(r)
      note("ALSFRSR_RATE read as points per ", if (mult == 1) "month" else if (mult > 30) "day" else "week",
           if (r < 0) ", sign flipped so that positive = losing points" else "", " (median ratio ", signif(r, 3), ")")
    }
  } else note("ALSFRSR_RATE taken as points per month (too few ALSFRSR_SCORE values to check)")
  gender <- txt(col("GENDER"))
  site <- txt(col("WEAKNESS_SITE"))
  variant <- txt(col("PATHOGENIC_VARIANT"))
  neg_variant <- variant %in% c("NONE", "NEGATIVE", "NO", "NIL", "NOT FOUND", "NO VARIANT", "WILD TYPE", "WT")
  # decision 2026-10-15: C9orf72 = 1 when PATHOGENIC_VARIANT names C9ORF72, 0 otherwise (a blank counts as 0; --c9-blank missing
  # keeps blanks missing instead)
  c9 <- ifelse(is.na(variant), NA, ifelse(grepl("C9", variant), 1, 0))
  if (identical(args$c9_blank, "zero")) c9[is.na(c9)] <- 0
  cog <- txt(col("COGNITIVE_BEHAVIOURAL_IMPAIRMENT"))
  region <- function(prefixes, signs) {
    cols <- as.vector(outer(prefixes, signs, paste, sep = "_"))
    cols <- intersect(cols, names(raw))
    if (!length(cols)) return(rep(NA_real_, nrow(raw)))
    m <- sapply(cols, function(cc) yesno(raw[[cc]]))
    if (is.null(dim(m))) m <- matrix(m, ncol = length(cols))
    ifelse(rowSums(!is.na(m)) == 0, NA, as.numeric(rowSums(m == 1, na.rm = TRUE) > 0))
  }
  regs <- list(bulbar = "BULBAR", arms = c("RIGHT_ARM", "LEFT_ARM"), legs = c("RIGHT_LEG", "LEFT_LEG"))
  any_sign <- sapply(regs, region, signs = c("WEAKNESS", "WASTING", "FASCICULATION", "HYPERREFLEXIA"))
  umn <- sapply(regs, region, signs = "HYPERREFLEXIA")
  lmn <- sapply(regs, region, signs = c("WASTING", "FASCICULATION"))
  nreg <- ifelse(rowSums(!is.na(any_sign)) == 0, NA, rowSums(any_sign == 1, na.rm = TRUE))
  long <- data.frame(
    id = as.character(raw$UNIQUE_PARTICIPANT_ID),
    sample_id = as.character(col("SampleID")),
    visit_number = num(col("LONGITUDINAL_ENCOUNTER_NUMBER")),
    time_samp = (age_e - age_s) * 12,
    time_onset = (age_e - age_o) * 12,
    event = ifelse(txt(col("DEAD_OR_CENSORED")) == "DEAD", 1, ifelse(txt(col("DEAD_OR_CENSORED")) == "CENSORED", 0, NA)),
    age_samp = age_s, age_onset = age_o,
    sex_female = ifelse(substr(gender, 1, 1) == "F", 1, ifelse(substr(gender, 1, 1) == "M", 0, NA)),
    slope = slope, delay = delay,
    delay_diag = (num(col("AGE_AT_DIAGNOSIS")) - age_o) * 12,
    alsfrs = alsfrs, alsfrs_bulbar = num(col("ALSFRSR_BULBAR")), alsfrs_fine = num(col("ALSFRSR_FINE_MOTOR")),
    alsfrs_gross = num(col("ALSFRSR_GROSS_MOTOR")), alsfrs_resp = num(col("ALSFRSR_RESPIRATORY")),
    fvc = num(col("FORCED_VITAL_CAPACITY")),
    bulbar = ifelse(is.na(site), NA, as.numeric(grepl("BULB", site))),
    site = site,
    c9 = c9,
    any_variant = ifelse(is.na(variant), NA, as.numeric(!neg_variant)),
    ftd = NA_real_,                           # not recorded as such in Oxford (decision 2026-10-15: ENCALS FTD fixed at 0)
    cog_impaired = NA_real_,                  # decision 2026-10-15: cognitive impairment not used (74% blank, not in Tel Aviv)
    # decision 2026-10-15: examination signs (King's stage, UMN/LMN regions) and ECAS are nearly all blank in Oxford: not used
    kings = NA_real_, umn_regions = NA_real_, lmn_regions = NA_real_, ecas = NA_real_, bmi = num(col("BODY_MASS_INDEX")),   # decision 2026-10-20: BMI read for Table 1 (02) and the longitudinal analyses (09) only; not in 03 or 08 riluzole = NA_real_,   # decision 2026-10-15: riluzole not used
    sample_year = num(col("SAMPLE_YEAR")), centre = as.character(col("COHORT")), group = as.character(col("GROUP")),
    # decision 2026-10-16: systemic markers (CRP, CK, ferritin, C3, C4) not used
    crp = num(col("PLASMA_CRP_MGL_PETIA")), ck = num(col("PLASMA_CREATINE_KINASE_UL_NAC")),   # decision 2026-11-02: in the release, sensitivity only (08 M_systemic, 09), not imputed
    ferritin = NA_real_, c3 = NA_real_, c4 = NA_real_,
    nfl_olink = num(col("NEFL")), nfl_msd = NA_real_,   # decision 2026-10-15: Olink NEFL is the only NfL used
    stringsAsFactors = FALSE)
  note("not used (nearly all blank in Oxford): examination signs / King's stage, UMN/LMN, ECAS, cognitive impairment, riluzole; by decision also ferritin, C3, C4 (CRP and CK: sensitivity only)")

  # proteins: numeric columns that are not clinical
  prot <- setdiff(names(raw), OXFORD_CLINICAL)
  is_prot <- vapply(raw[prot], function(x) is.numeric(x) || isTRUE(mean(!is.na(num(x[!is.na(x)]))) > 0.95), logical(1))
  if (any(!is_prot)) note(sum(!is_prot), " non-clinical columns are not numeric and are left out: ",
                          paste(utils::head(prot[!is_prot], 10), collapse = ", "), if (sum(!is_prot) > 10) ", ..." else "")
  prot <- prot[is_prot]
  note(length(prot), " protein columns; key proteins present: ", paste(intersect(c(KEY_PROTEINS, "NEFL"), prot), collapse = ", "))
  pm <- as.data.frame(lapply(raw[prot], num), check.names = FALSE)
  long <- cbind(long, pm[, setdiff(prot, names(long)), drop = FALSE])

  # 4 order samples, 5 base = first sample
  dl_raw <- num(col("ONSET_TO_SAMPLING_DELTA"))
  o <- order(long$id, dl_raw, long$age_samp, long$visit_number, na.last = TRUE)
  long <- long[o, , drop = FALSE]
  rownames(long) <- NULL
  long$visit <- stats::ave(seq_len(nrow(long)), long$id, FUN = seq_along)
  long$t_onset_yr <- long$age_samp - long$age_onset
  long$t_first_yr <- long$age_samp - stats::ave(long$age_samp, long$id, FUN = function(x) min(x, na.rm = TRUE))
  base <- long[long$visit == 1, , drop = FALSE]
  rownames(base) <- NULL
  nrep <- sum(table(long$id) >= 2)
  note(nrow(base), " participants, ", nrow(long), " samples; ", nrep, " participants with 2 or more samples; baseline = first sample (smallest ONSET_TO_SAMPLING_DELTA)")
  bad <- sum(base$time_samp <= 0, na.rm = TRUE)
  if (bad) note("WARNING: ", sup(bad), " participants with death/censoring at or before the first sample (time from sampling <= 0)")
  list(base = base, long = long, proteins = prot, notes = notes, groups = groups_tab)
}
