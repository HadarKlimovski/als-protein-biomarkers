"""
cox_univariate_adj_OXF.py  --  ADJUSTED univariate Cox screens, Oxford (adj2, adj5)

Oxford mirror of the Tel Aviv adjusted revision screens
(figure_2_adjusted/cox_univariate_adj2_age_sex.py,
 figure_2_adjusted/cox_univariate_adj5_site.py). The unadjusted screen is
cox_univariate_unadj_OXF.py.

    adj2    Surv(time, dead) ~ protein_z + age_onset + sex
    adj5    Surv(time, dead) ~ protein_z + age_onset + sex + alsfrs + bulbar + delay

  * time      TIME_SOURCE = "ages": (AGE_AT_DEAD_OR_CENSORED - AGE_AT_SAMPLING) * 12
              TIME_SOURCE = "days": SURVIVAL_TIME_DAYS / 30.4375 (months)
              when SURVIVAL_TIME_DAYS / ONSET_TO_DEATH_DELTA are present, both
              definitions are compared and reported in the model summary
  * event     DEAD_OR_CENSORED == 'DEAD'
  * age_onset AGE_AT_SYMPTOM_ONSET (years)
  * sex       GENDER == 'FEMALE' -> 1, 'MALE' -> 0
  * alsfrs    ALSFRSR_SCORE
  * bulbar    WEAKNESS_SITE contains 'BULBAR' -> 1, else 0
  * delay     ONSET_TO_SAMPLING_DELTA / 30.4375 (days -> months)
  * protein   every non-clinical column. The script STOPS if a candidate protein
              column holds text or has a metadata-like name (IDs, deltas,
              encounter numbers, lowercase names) -- add such columns to
              CLINICAL_COLS or remove them from the file.
  * all model variables z-scored (protein HR per SD); CoxPHFitter(penalizer=0),
    one protein at a time, complete cases per model (no time > 0 filter),
    BH-FDR across all proteins

Each model is run twice and both files are saved:
    OUTDIR/univariate_cox_<model>_OXF_nocv.csv
    OUTDIR/univariate_cox_<model>_OXF_cv5.csv   + 5-fold out-of-fold C-index
        (80% train / 20% test per fold, stratified on event, seed 42, every
         variable re-standardised on the training fold): C_cov_cv5 (covariates
         only), C_full_cv5 (+ protein) and deltaC_cv5.

Checks saved alongside:
    OUTDIR/model_summary_adj_OXF.md       patients and events per model
    OUTDIR/missingness_adj_OXF.csv        missing values per variable, and
                                           complete-case n / events per model
    OUTDIR/weakness_site_coding_OXF.csv   WEAKNESS_SITE values -> bulbar coding

Set DATA_CSV and OUTDIR (and VISIT = 1 if the file holds repeat serum draws), then run:
    python cox_univariate_adj_OXF.py
"""

import os
import re
import warnings

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter
from lifelines.statistics import proportional_hazard_test
from lifelines.utils import concordance_index
from sklearn.model_selection import StratifiedKFold
from statsmodels.stats.multitest import multipletests

warnings.filterwarnings("ignore")

# ---- set these two paths -------------------------------------------------
DATA_CSV = "path/to/oxford_proteins_and_metadata.csv"   # proteins + metadata
OUTDIR = "path/to/output"                               # created if missing
# ---------------------------------------------------------------------------
VISIT = None  # e.g. 1 -> keep only SERUM_LONGITUDINAL_NUMBER == 1
TIME_SOURCE = "ages"  # "ages": AGE_AT_DEAD_OR_CENSORED - AGE_AT_SAMPLING
                      # "days": SURVIVAL_TIME_DAYS (only if it counts from sampling)

TIME, EVENT = "time_months", "event_dead"
N_SPLITS, SEED = 5, 42
DAYS_PER_MONTH = 30.4375
TIME_COLS = {"ages": ["AGE_AT_DEAD_OR_CENSORED", "AGE_AT_SAMPLING"],
             "days": ["SURVIVAL_TIME_DAYS"]}

# candidate protein columns matching this are metadata -> stop (ATRAID is a protein)
METADATA_NAME = re.compile(
    r"(_ID$|[a-z]ID$|DELTA|ENCOUNTER|LONGITUDINAL|_NUMBER|^AGE_AT|SURVIVAL|^[a-z])")

MODELS = {
    "adj2": ["age_onset", "sex"],
    "adj5": ["age_onset", "sex", "alsfrs", "bulbar", "delay"],
}

# raw columns behind time, event and each covariate (for the missingness report)
RAW_SOURCE = {
    TIME: TIME_COLS[TIME_SOURCE], EVENT: "DEAD_OR_CENSORED",
    "age_onset": "AGE_AT_SYMPTOM_ONSET", "sex": "GENDER",
    "alsfrs": "ALSFRSR_SCORE", "bulbar": "WEAKNESS_SITE",
    "delay": "ONSET_TO_SAMPLING_DELTA",
}

CLINICAL_COLS = [
    "X", "IMCM_ID", "CSF_OLINK_MANIFEST", "CSF_LONGITUDINAL_NUMBER",
    "SERUM_OLINK_MANIFEST", "SERUM_LONGITUDINAL_NUMBER", "BRAIN_TISSUE_NUMBER",
    "COHORT", "SAMPLE_YEAR", "AGE_AT_SYMPTOM_ONSET", "AGE_AT_DIAGNOSIS",
    "AGE_AT_SAMPLING", "ONSET_TO_SAMPLING_DELTA", "AGE_AT_DEAD_OR_CENSORED",
    "DEAD_OR_CENSORED", "GENDER", "HANDEDNESS", "GROUP", "FURTHER_INFORMATION",
    "PATHOGENIC_VARIANT", "WEAKNESS_SITE", "WEAKNESS_SIDE", "RILUZOLE",
    "BODY_MASS_INDEX", "FORCED_VITAL_CAPACITY", "ALSFRSR_BULBAR",
    "ALSFRSR_FINE_MOTOR", "ALSFRSR_GROSS_MOTOR", "ALSFRSR_RESPIRATORY",
    "ALSFRSR_SCORE", "ALSFRSR_RATE", "COGNITIVE_BEHAVIOURAL_IMPAIRMENT",
    "BULBAR_WEAKNESS", "BULBAR_WASTING", "BULBAR_FASCICULATION",
    "BULBAR_HYPERREFLEXIA", "RIGHT_ARM_WEAKNESS", "RIGHT_ARM_WASTING",
    "RIGHT_ARM_FASCICULATION", "RIGHT_ARM_HYPERREFLEXIA", "LEFT_ARM_WEAKNESS",
    "LEFT_ARM_WASTING", "LEFT_ARM_FASCICULATION", "LEFT_ARM_HYPERREFLEXIA",
    "RIGHT_LEG_WEAKNESS", "RIGHT_LEG_WASTING", "RIGHT_LEG_FASCICULATION",
    "RIGHT_LEG_HYPERREFLEXIA", "LEFT_LEG_WEAKNESS", "LEFT_LEG_WASTING",
    "LEFT_LEG_FASCICULATION", "LEFT_LEG_HYPERREFLEXIA", "VITRUVIAN_SCORE",
    "ECAS_ALS_SUBSCORE", "ECAS_NONALS_SUBSCORE", "ECAS_SCORE",
    "TRAIL_MAKING_A", "TRAIL_MAKING_B", "ADDENBROOKES_SCORE",
    "VERBAL_FLUENCY_PWORDS", "VERBAL_FLUENCY_ANIMALS", "MEMORY_RECALL",
    "CSF_NFL_PGML_MSD", "CSF_PNFH_NGML_ELISA", "CSF_CHIT1_PGML_ELISA",
    "CSF_CHI3L1_PGML_ELISA", "CSF_CHI3L2_PGML_ELISA", "CSF_CRP_NGML_ELISA",
    "SERUM_NFL_PGML_MSD", "SERUM_PNFH_PGML_ELISA", "SERUM_CHIT1_PGML_ELISA",
    "SERUM_CHI3L1_PGML_ELISA", "SERUM_CHI3L2_PGML_ELISA",
    "SERUM_FERRITIN_UGL_CMIA", "SERUM_COMPLEMENT_C3_MGDL_TURBID",
    "SERUM_COMPLEMENT_C4_MGDL_TURBID", "PLASMA_NFL_PGML_MSD",
    "PLASMA_CREATINE_KINASE_UL_NAC", "PLASMA_CRP_MGL_PETIA",
    "SURVIVAL_TIME_DAYS",
    # extra metadata in the 2026-10 Oxford export
    "UNIQUE_PARTICIPANT_ID", "SUBJECT_ID", "ENCOUNTER_ID",
    "LONGITUDINAL_ENCOUNTER_NUMBER", "ONSET_TO_DEATH_DELTA", "VisID", "SampleID",
    "ETHNICITY", "alpha", "alpha_bl",
]


def as_list(raw):
    return raw if isinstance(raw, list) else [raw]


def load_cohort(path, visit=None):
    """Oxford file -> time, event and raw-scale covariates; optional visit filter."""
    df = pd.read_csv(path, low_memory=False)
    missing = [c for raw in RAW_SOURCE.values() for c in as_list(raw)
               if c not in df.columns]
    if missing:
        raise KeyError(f"columns missing from {path}: {missing}")
    if visit is not None:
        df = df[df["SERUM_LONGITUDINAL_NUMBER"] == visit].copy()

    df[TIME] = survival_months(df)
    df[EVENT] = df["DEAD_OR_CENSORED"].astype(str).str.strip().str.upper().map(
        {"DEAD": 1, "CENSORED": 0})
    df["age_onset"] = pd.to_numeric(df["AGE_AT_SYMPTOM_ONSET"], errors="coerce")
    df["sex"] = df["GENDER"].astype(str).str.strip().str.upper().map(
        {"FEMALE": 1, "MALE": 0})
    df["alsfrs"] = pd.to_numeric(df["ALSFRSR_SCORE"], errors="coerce")
    site = df["WEAKNESS_SITE"].astype(str).str.upper()
    df["bulbar"] = np.where(df["WEAKNESS_SITE"].isna(), np.nan,
                            site.str.contains("BULBAR").astype(float))
    df["delay"] = pd.to_numeric(df["ONSET_TO_SAMPLING_DELTA"],
                                errors="coerce") / DAYS_PER_MONTH
    return df


def num(df, col):
    return pd.to_numeric(df[col], errors="coerce")


def survival_months(df):
    """Months from serum sampling to death/censoring, per TIME_SOURCE."""
    if TIME_SOURCE == "days":
        return num(df, "SURVIVAL_TIME_DAYS") / DAYS_PER_MONTH
    ages = df[TIME_COLS["ages"]].apply(pd.to_numeric, errors="coerce")
    if (ages.dropna() % 1 == 0).all().all():
        raise ValueError(
            "AGE_AT_DEAD_OR_CENSORED / AGE_AT_SAMPLING are whole years -- too coarse "
            "for survival time. Use TIME_SOURCE = 'days' once SURVIVAL_TIME_DAYS is "
            "confirmed to count from the serum sampling date.")
    months = (ages["AGE_AT_DEAD_OR_CENSORED"] - ages["AGE_AT_SAMPLING"]) * 12
    if (months < 0).any():
        raise ValueError(f"{int((months < 0).sum())} rows die/censor before sampling "
                         "(AGE_AT_DEAD_OR_CENSORED < AGE_AT_SAMPLING)")
    return months


def time_check(df):
    """Summary lines comparing the survival-time definitions present in the file."""
    lines = [f"Survival time source: {TIME_SOURCE} "
             f"({' - '.join(TIME_COLS[TIME_SOURCE])})  "]
    have = set(df.columns)
    if "SURVIVAL_TIME_DAYS" in have and set(TIME_COLS["ages"]) <= have:
        a = (num(df, "AGE_AT_DEAD_OR_CENSORED") - num(df, "AGE_AT_SAMPLING")) * 12
        d = num(df, "SURVIVAL_TIME_DAYS") / DAYS_PER_MONTH
        ok = a.notna() & d.notna()
        diff = (a[ok] - d[ok]).abs()
        lines.append(
            f"Ages vs SURVIVAL_TIME_DAYS (n={int(ok.sum())}): median |diff| "
            f"{diff.median():.2f} mo, within 1 mo {100 * (diff <= 1).mean():.1f}%, "
            f"r = {np.corrcoef(a[ok], d[ok])[0, 1]:.3f}  ")
        if (diff > 1).mean() > 0.05:
            lines.append("**WARNING: the two survival-time definitions disagree "
                         "(>5% of patients differ by more than 1 month)**  ")
    if {"SURVIVAL_TIME_DAYS", "ONSET_TO_SAMPLING_DELTA", "ONSET_TO_DEATH_DELTA"} <= have:
        dead = df[EVENT] == 1
        gap = (num(df, "ONSET_TO_SAMPLING_DELTA") + num(df, "SURVIVAL_TIME_DAYS")
               - num(df, "ONSET_TO_DEATH_DELTA"))[dead].dropna().abs()
        lines.append(
            f"Deaths: |ONSET_TO_SAMPLING_DELTA + SURVIVAL_TIME_DAYS - "
            f"ONSET_TO_DEATH_DELTA| (n={len(gap)}): median {gap.median():.1f} d, "
            f"within 31 d {100 * (gap <= 31).mean():.1f}% "
            "(~0 means SURVIVAL_TIME_DAYS counts from sampling)  ")
    return lines


def protein_columns(df, exclude):
    """Every column not in exclude; stop on text or metadata-like columns."""
    proteins = [c for c in df.columns if c not in exclude]
    text = [c for c in proteins if not pd.api.types.is_numeric_dtype(df[c])]
    meta = [c for c in proteins if METADATA_NAME.search(c)]
    if text or meta:
        raise ValueError(
            "these columns would be tested as proteins but look like metadata -- "
            "remove them from the file or add them to CLINICAL_COLS:\n"
            f"  text values: {text}\n  metadata-like names: {meta}")
    return proteins


def missingness_report(df):
    """Missing values per model variable, and complete-case n / events per model."""
    rows = []
    for var, raw in RAW_SOURCE.items():
        cols = as_list(raw)
        rows.append({"item": var, "raw_column": " - ".join(cols), "n_rows": len(df),
                     "n_raw_missing": int(df[cols].isna().any(axis=1).sum()),
                     "n_unusable": int(df[var].isna().sum())})
    rows.append({"item": "time <= 0 (kept)", "raw_column": " - ".join(TIME_COLS[TIME_SOURCE]),
                 "n_rows": len(df), "n_unusable": 0,
                 "n_complete": int((df[TIME] <= 0).sum())})
    for model, covs in MODELS.items():
        cc = df[[TIME, EVENT] + covs].notna().all(axis=1)
        rows.append({"item": f"model {model}: complete cases (before proteins)",
                     "n_rows": len(df), "n_complete": int(cc.sum()),
                     "events": int(df.loc[cc, EVENT].sum())})
    return pd.DataFrame(rows)


def zscore(frame, ref):
    return (frame - ref.mean()) / ref.std()


def ph_pvalue(model, frame):
    try:
        s = proportional_hazard_test(model, frame, time_transform="rank").summary
        return float(s.loc["x", "p"])
    except Exception:
        return np.nan


def cv_cindex(d, covs):
    """Out-of-fold C-index of covariates-only and covariates + protein models."""
    risk = {"cov": np.full(len(d), np.nan), "full": np.full(len(d), np.nan)}
    try:
        skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
        for tr, te in skf.split(d, d[EVENT].astype(int)):
            train, test = d.iloc[tr], d.iloc[te]
            Xtr = zscore(train[covs + ["x"]], train[covs + ["x"]])
            Xte = zscore(test[covs + ["x"]], train[covs + ["x"]])
            Xtr[TIME], Xtr[EVENT] = train[TIME], train[EVENT]
            for name, cols in (("cov", covs), ("full", covs + ["x"])):
                m = CoxPHFitter().fit(Xtr[cols + [TIME, EVENT]],
                                      duration_col=TIME, event_col=EVENT)
                risk[name][te] = m.predict_partial_hazard(Xte[cols]).values.ravel()
        c = {k: concordance_index(d[TIME], -r, d[EVENT]) for k, r in risk.items()}
    except Exception:
        c = {"cov": np.nan, "full": np.nan}
    return {"C_cov_cv5": c["cov"], "C_full_cv5": c["full"],
            "deltaC_cv5": c["full"] - c["cov"]}


def run_screen(df, proteins, covs, cv):
    """Univariate Cox per protein, adjusted for covs; cv=True adds out-of-fold C-index."""
    base = df[[TIME, EVENT] + covs].dropna()
    rows = []
    for prot in proteins:
        d = base.join(df[prot].rename("x")).dropna()
        rec = {"protein": prot, "n": len(d), "events": int(d[EVENT].sum())}
        try:
            frame = zscore(d[covs + ["x"]], d[covs + ["x"]])
            frame[TIME], frame[EVENT] = d[TIME], d[EVENT]
            cph = CoxPHFitter().fit(frame, duration_col=TIME, event_col=EVENT)
            s = cph.summary.loc["x"]
            rec.update({
                "coef": s["coef"], "se": s["se(coef)"], "z": s["z"], "p": s["p"],
                "HR_per_SD": s["exp(coef)"],
                "HR_lo95": s["exp(coef) lower 95%"],
                "HR_hi95": s["exp(coef) upper 95%"],
                "direction": "risk" if s["coef"] > 0 else "protective",
                "C_full_cohort": cph.concordance_index_,
                "p_ph_protein": ph_pvalue(cph, frame),
            })
            for c in covs:
                rec[f"coef_{c}"] = cph.summary.loc[c, "coef"]
                rec[f"p_{c}"] = cph.summary.loc[c, "p"]
            if cv:
                rec.update(cv_cindex(d, covs))
        except Exception as exc:
            rec.update({"p": np.nan, "error": str(exc)[:120]})
        rows.append(rec)

    res = pd.DataFrame(rows)
    ok = res["p"].notna()
    res["FDR"] = np.nan
    res.loc[ok, "FDR"] = multipletests(res.loc[ok, "p"], method="fdr_bh")[1]
    res["sig_FDR05"] = res["FDR"] < 0.05
    return res.sort_values("p")


def main():
    df = load_cohort(DATA_CSV, VISIT)
    os.makedirs(OUTDIR, exist_ok=True)
    derived = [TIME, EVENT] + list(MODELS["adj5"])
    proteins = protein_columns(df, CLINICAL_COLS + derived)

    missingness_report(df).to_csv(
        os.path.join(OUTDIR, "missingness_adj_OXF.csv"), index=False)
    (df.groupby(df["WEAKNESS_SITE"].fillna("<missing>"))["bulbar"]
       .agg(bulbar="first", n="size").reset_index()
       .to_csv(os.path.join(OUTDIR, "weakness_site_coding_OXF.csv"), index=False))

    lines = ["# Oxford adjusted univariate Cox - samples and events per model", "",
             f"Rows in file (after visit filter {VISIT}): {len(df)}  ",
             *time_check(df),
             f"Time <= 0 (kept): {int((df[TIME] <= 0).sum())}  ",
             f"Proteins tested: {len(proteins)}  ", "",
             "| model | covariates | patients (complete clinical) | events "
             "| n per protein, median (min-max) | events per protein, median (min-max) "
             "| FDR < 0.05 | fit failed |",
             "|---|---|---|---|---|---|---|---|"]
    for model, covs in MODELS.items():
        for cv, tag in ((False, "nocv"), (True, "cv5")):
            res = run_screen(df, proteins, covs, cv)
            res.to_csv(os.path.join(OUTDIR, f"univariate_cox_{model}_OXF_{tag}.csv"),
                       index=False)
        cc = df[[TIME, EVENT] + covs].dropna()
        lines.append(
            f"| {model} | {' + '.join(covs)} | {len(cc)} "
            f"| {int(cc[EVENT].sum())} "
            f"| {res['n'].median():.0f} ({res['n'].min()}-{res['n'].max()}) "
            f"| {res['events'].median():.0f} "
            f"({res['events'].min()}-{res['events'].max()}) "
            f"| {int(res['sig_FDR05'].sum())} | {int(res['p'].isna().sum())} |")
    with open(os.path.join(OUTDIR, "model_summary_adj_OXF.md"), "w") as fh:
        fh.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
