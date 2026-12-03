# R/cohort_tel.R
# ==============
# Loader for the Tel Aviv cohort (sourced by load_cohort() in R/common.R, --cohort tel). The input is the raw cohort
# file spline_pipeline/tel/tel_aviv_cohort_353_raw.csv: one row per patient (one serum sample each), clinical columns
# first, then the DIA-MS proteins (log2 intensities).
#
# What I do
#   1  keep ALS: `Dg_als=1` == "1" (one row is "no" and is dropped); drop the 2 patients listed in env var TEL_EXCLUDE (sample identity unconfirmed) -> 350
#   2  derive the standard columns (see R/common.R). Mapping:
#        time_samp = survival_from_blood_draw_months; time_onset = survival_from_onset_months; event = event_dead
#        age_samp = age_at_blood_draw; age_onset = Age_Onset; delay = disease_duration_at_draw_months
#        delay_diag = diagnostic_delay_months; slope = alsfrs_slope ((48 - ALSFRS) / delay); alsfrs = ALSFRS_score
#        sub-scores: ALSFRS_bulbar_sub, ALSFRS_hand_sub (fine motor), ALSFRS_leg_sub (gross motor), ALSFRS_resp_sub
#        sex_female = 1 when Sex == 0. Sex is coded 1 = male, 0 = female: 148 of 349 ALS patients are coded 0, which is
#          the 42.4% women in Table 1. (The Python pipeline read `sex` as female; that flips the sign of the sex
#          coefficient but changes no C-index or prediction.)
#        bulbar = `B=1_L=0`; fvc = FVC; bmi = bmi
#        c9 = Genetics_C9 (0/1), else Genetics == "C9ORF72" -> 1, another named result -> 0; "probably" stays missing
#        any_variant = Genetics named variant 1, "negative" 0, blank missing; cognition (Dem) is not used (decision 2026-10-15)
#        kings = King's stage from the ALSFRS-R items (Balendra et al. 2014): regions with an item below 4 (bulbar:
#          speech, salivation, swallowing; arms: handwriting, cutting food; legs: walking), stage 4 when the
#          respiratory-insufficiency item is below 4 (NIV). Gastrostomy (item 5b) is not recorded. NB: Oxford's
#          King's stage comes from the examination instead (stages 1-3 only).
#        sample_year = year of serum_date ("mar15" -> 2015); centre = "Tel Aviv"
#        not available in Tel Aviv: NfL, ECAS, riluzole, CK, ferritin, C3, C4 (CRP here is the DIA-MS protein, not a lab)
#   3  proteins = every numeric column after ALSFRS_score except FVC (1,289 DIA-MS proteins)

load_tel <- function(path, args, verbose = TRUE) {
  notes <- character()
  note <- function(...) {
    m <- paste0(...)
    notes <<- c(notes, m)
    if (verbose) say("[tel] ", m)
  }
  raw <- as.data.frame(data.table::fread(path, na.strings = c("", "NA"), showProgress = FALSE, check.names = FALSE))
  need <- c("patient_id", "survival_from_blood_draw_months", "survival_from_onset_months", "event_dead", "age_at_blood_draw",
            "Age_Onset", "disease_duration_at_draw_months", "alsfrs_slope", "Sex", "ALSFRS_score")
  miss <- setdiff(need, names(raw))
  if (length(miss)) stop("columns missing from the Tel Aviv file: ", paste(miss, collapse = ", "), call. = FALSE)
  note(nrow(raw), " rows, ", ncol(raw), " columns read")
  groups_tab <- data.frame(group = "ALS", n_participants = nrow(raw), n_samples = nrow(raw), kept = TRUE)
  if ("Dg_als=1" %in% names(raw)) {
    g <- trimws(as.character(raw[["Dg_als=1"]]))
    note("Dg_als=1: ", paste(sprintf("%s %s", names(table(g, useNA = "ifany")), sup(table(g, useNA = "ifany"))), collapse = ", "))
    gl <- ifelse(is.na(g), "<blank>", ifelse(g == "1", "ALS", paste0("Dg_als=", g)))
    groups_tab <- data.frame(group = sort(unique(gl)), stringsAsFactors = FALSE)
    groups_tab$n_participants <- vapply(groups_tab$group, function(v) sum(gl == v), numeric(1))
    groups_tab$n_samples <- groups_tab$n_participants
    groups_tab$kept <- groups_tab$group == "ALS"
    raw <- raw[!is.na(g) & g == "1", , drop = FALSE]
    note("kept ALS (Dg_als=1 == 1): ", nrow(raw), " patients")
  }
  # decision 2026-11-09 (Hadar): the serum samples of these patients could not be confirmed as theirs; excluded from
  # every analysis. With the non-ALS row above this leaves 350 of the 353 rows.
  # patient IDs are not published: pass them as a comma-separated list in the TEL_EXCLUDE environment variable
  TEL_EXCLUDE <- trimws(strsplit(Sys.getenv("TEL_EXCLUDE", ""), ",")[[1]])
  if (!length(TEL_EXCLUDE)) note("WARNING: TEL_EXCLUDE not set; the 2 unconfirmed samples are NOT excluded (n = 352, not 350)")
  if ("patient_id" %in% names(raw)) {
    ex <- trimws(as.character(raw$patient_id)) %in% TEL_EXCLUDE
    raw <- raw[!ex, , drop = FALSE]
    note("excluded ", sum(ex), " patients whose serum sample identity could not be confirmed: ", nrow(raw), " patients left")
    # count them as their own (dropped) group so the flow still adds up to the rows in the file
    groups_tab$n_participants[groups_tab$group == "ALS"] <- nrow(raw)
    groups_tab$n_samples[groups_tab$group == "ALS"] <- nrow(raw)
    if (sum(ex)) groups_tab <- rbind(groups_tab, data.frame(group = "sample identity unconfirmed", n_participants = sum(ex),
                                                            n_samples = sum(ex), kept = FALSE))
  }
  col <- function(n) if (n %in% names(raw)) raw[[n]] else rep(NA, nrow(raw))
  gen <- txt(col("Genetics"))
  gc9 <- trimws(as.character(col("Genetics_C9")))
  c9 <- ifelse(gc9 == "1", 1, ifelse(gc9 == "0", 0, ifelse(!is.na(gen) & gen == "C9ORF72", 1,
                                                           ifelse(!is.na(gen), 0, NA))))
  if (identical(args$c9_blank, "zero")) c9[is.na(c9)] <- 0
  item <- function(n) num(col(n))
  lt4 <- function(...) {
    m <- cbind(...)
    ifelse(rowSums(!is.na(m)) == 0, NA, as.numeric(rowSums(m < 4, na.rm = TRUE) > 0))
  }
  reg_b <- lt4(item("ALSFRS_speech"), item("ALSFRS_salivation"), item("ALSFRS_swallow"))
  reg_a <- lt4(item("ALSFRS_writing"), item("ALSFRS_food"))
  reg_l <- lt4(item("ALSFRS_walking"))
  nreg <- reg_b + reg_a + reg_l
  kings <- ifelse(is.na(nreg), NA, pmax(1, nreg))
  kings[!is.na(item("ALSFRS_resp")) & item("ALSFRS_resp") < 4] <- 4
  yr <- suppressWarnings(as.integer(sub("^[a-z]{3}", "", tolower(as.character(col("serum_date"))))))
  yr <- ifelse(is.na(yr), NA, ifelse(yr < 100, 2000 + yr, yr))
  sex <- num(col("Sex"))
  base <- data.frame(
    id = as.character(raw$patient_id), sample_id = as.character(col("sample_number")), visit_number = 1,
    time_samp = num(raw$survival_from_blood_draw_months), time_onset = num(raw$survival_from_onset_months),
    event = num(raw$event_dead), age_samp = num(raw$age_at_blood_draw), age_onset = num(raw$Age_Onset),
    sex_female = ifelse(sex == 0, 1, ifelse(sex == 1, 0, NA)),
    slope = num(raw$alsfrs_slope), delay = num(raw$disease_duration_at_draw_months),
    delay_diag = num(col("diagnostic_delay_months")),
    alsfrs = num(raw$ALSFRS_score), alsfrs_bulbar = num(col("ALSFRS_bulbar_sub")), alsfrs_fine = num(col("ALSFRS_hand_sub")),
    alsfrs_gross = num(col("ALSFRS_leg_sub")), alsfrs_resp = num(col("ALSFRS_resp_sub")),
    fvc = num(col("FVC")), bulbar = num(col("B=1_L=0")), site = ifelse(num(col("B=1_L=0")) == 1, "BULBAR", "LIMB"),
    c9 = c9, any_variant = ifelse(is.na(gen), NA, as.numeric(gen != "NEGATIVE")),
    ftd = NA_real_, cog_impaired = NA_real_, kings = kings,   # decision 2026-10-15: cognition (Dem) not used
    umn_regions = NA_real_, lmn_regions = NA_real_, ecas = NA_real_, bmi = num(col("bmi")), riluzole = NA_real_,   # decision 2026-10-20: BMI read for Table 1 (02) and the longitudinal analyses (09) only; not in 03 or 08
    sample_year = yr, centre = "Tel Aviv", group = "ALS",
    crp = NA_real_, ck = NA_real_, ferritin = NA_real_, c3 = NA_real_, c4 = NA_real_, nfl_olink = NA_real_, nfl_msd = NA_real_,
    stringsAsFactors = FALSE)
  note("sex: Sex 0 = female (", sum(base$sex_female == 1, na.rm = TRUE), " women of ", nrow(base), ")")
  note("King's stage from ALSFRS-R items (Balendra 2014), stage 4 = respiratory-insufficiency item < 4; gastrostomy not recorded")
  first <- match("ALSFRS_score", names(raw))
  prot <- names(raw)[seq.int(first + 1, ncol(raw))]
  prot <- setdiff(prot[vapply(raw[prot], is.numeric, logical(1))], "FVC")   # FVC sits right after ALSFRS_score; it is clinical
  note(length(prot), " protein columns; key proteins present: ", paste(intersect(KEY_PROTEINS, prot), collapse = ", "))
  base <- cbind(base, raw[, setdiff(prot, names(base)), drop = FALSE])
  base$visit <- 1
  base$t_onset_yr <- base$delay / 12
  base$t_first_yr <- 0
  note(nrow(base), " participants, one sample each (no longitudinal samples)")
  list(base = base, long = base, proteins = prot, notes = notes, groups = groups_tab)
}
