"""
cox_univariate_unadj_OXF.py  --  UNADJUSTED univariate Cox screen, Oxford

Oxford mirror of figure_1_unadjusted/cox_univariate_unadj_TLV351.py:

    Surv(time, dead) ~ protein_z

  * time    TIME_SOURCE = "ages": (AGE_AT_DEAD_OR_CENSORED - AGE_AT_SAMPLING) * 12
            TIME_SOURCE = "days": SURVIVAL_TIME_DAYS / 30.4375 (months)
            when SURVIVAL_TIME_DAYS / ONSET_TO_DEATH_DELTA are present, both
            definitions are compared and reported in the model summary
  * event   DEAD_OR_CENSORED == 'DEAD'
  * patients every row with a survival time and DEAD/CENSORED status (no time > 0 filter)
  * protein every non-clinical column, z-scored (HR per SD). The script STOPS if
            a candidate protein column holds text or has a metadata-like name
            (IDs, deltas, encounter numbers, lowercase names) -- add such
            columns to CLINICAL_COLS or remove them from the file.
  * fit     CoxPHFitter(penalizer=0), one protein at a time, BH-FDR across all
  * extra   Schoenfeld PH p-value

Runs the screen twice and saves both:
    OUTDIR/univariate_cox_unadj_OXF_nocv.csv   no cross-validation
    OUTDIR/univariate_cox_unadj_OXF_cv5.csv    + 5-fold out-of-fold C-index
        (80% train / 20% test per fold, stratified on event, seed 42, protein
         re-standardised on the training fold)
    OUTDIR/model_summary_unadj_OXF.md          samples, events, missing values

Set DATA_CSV and OUTDIR (and VISIT = 1 if the file holds repeat serum draws), then run:
    python cox_univariate_unadj_OXF.py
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


def load_cohort(path, visit=None):
    """Oxford file -> time (months) and event; optional visit filter."""
    df = pd.read_csv(path, low_memory=False)
    missing = [c for c in TIME_COLS[TIME_SOURCE] + ["DEAD_OR_CENSORED"]
               if c not in df.columns]
    if missing:
        raise KeyError(f"columns missing from {path}: {missing}")
    if visit is not None:
        df = df[df["SERUM_LONGITUDINAL_NUMBER"] == visit].copy()
    df[TIME] = survival_months(df)
    df[EVENT] = df["DEAD_OR_CENSORED"].astype(str).str.strip().str.upper().map(
        {"DEAD": 1, "CENSORED": 0})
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
    lines = [f"- survival time source: {TIME_SOURCE} ({' - '.join(TIME_COLS[TIME_SOURCE])})"]
    have = set(df.columns)
    if "SURVIVAL_TIME_DAYS" in have and set(TIME_COLS["ages"]) <= have:
        a = (num(df, "AGE_AT_DEAD_OR_CENSORED") - num(df, "AGE_AT_SAMPLING")) * 12
        d = num(df, "SURVIVAL_TIME_DAYS") / DAYS_PER_MONTH
        ok = a.notna() & d.notna()
        diff = (a[ok] - d[ok]).abs()
        lines.append(
            f"- ages vs SURVIVAL_TIME_DAYS (n={int(ok.sum())}): median |diff| "
            f"{diff.median():.2f} mo, within 1 mo {100 * (diff <= 1).mean():.1f}%, "
            f"r = {np.corrcoef(a[ok], d[ok])[0, 1]:.3f}")
        if (diff > 1).mean() > 0.05:
            lines.append("- **WARNING: the two survival-time definitions disagree "
                         "(>5% of patients differ by more than 1 month)**")
    if {"SURVIVAL_TIME_DAYS", "ONSET_TO_SAMPLING_DELTA", "ONSET_TO_DEATH_DELTA"} <= have:
        dead = df[EVENT] == 1
        gap = (num(df, "ONSET_TO_SAMPLING_DELTA") + num(df, "SURVIVAL_TIME_DAYS")
               - num(df, "ONSET_TO_DEATH_DELTA"))[dead].dropna().abs()
        lines.append(
            f"- deaths: |ONSET_TO_SAMPLING_DELTA + SURVIVAL_TIME_DAYS - "
            f"ONSET_TO_DEATH_DELTA| (n={len(gap)}): median {gap.median():.1f} d, "
            f"within 31 d {100 * (gap <= 31).mean():.1f}% "
            "(~0 means SURVIVAL_TIME_DAYS counts from sampling)")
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


def zscore(s, ref):
    return (s - ref.mean()) / ref.std()


def ph_pvalue(model, frame):
    try:
        s = proportional_hazard_test(model, frame, time_transform="rank").summary
        return float(s.loc["x", "p"])
    except Exception:
        return np.nan


def cv_cindex(d):
    """Out-of-fold C-index; protein re-standardised on each training fold."""
    try:
        skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
        risk = np.full(len(d), np.nan)
        for tr, te in skf.split(d, d[EVENT].astype(int)):
            train, test = d.iloc[tr], d.iloc[te]
            fit = train.assign(x=zscore(train["x"], train["x"]))
            m = CoxPHFitter().fit(fit, duration_col=TIME, event_col=EVENT)
            Xte = test[["x"]].assign(x=zscore(test["x"], train["x"]))
            risk[te] = m.predict_partial_hazard(Xte).values.ravel()
        return concordance_index(d[TIME], -risk, d[EVENT])
    except Exception:
        return np.nan


def run_screen(df, proteins, cv):
    """Univariate Cox per protein; cv=True adds the 5-fold out-of-fold C-index."""
    rows = []
    for prot in proteins:
        d = df[[TIME, EVENT, prot]].dropna().rename(columns={prot: "x"})
        rec = {"protein": prot, "n": len(d), "events": int(d[EVENT].sum())}
        try:
            frame = d.assign(x=zscore(d["x"], d["x"]))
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
            if cv:
                rec["C_protein_cv5"] = cv_cindex(d)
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
    raw = load_cohort(DATA_CSV, VISIT)
    os.makedirs(OUTDIR, exist_ok=True)
    proteins = protein_columns(raw, CLINICAL_COLS + [TIME, EVENT])
    df = raw.dropna(subset=[TIME, EVENT])

    for cv, tag in ((False, "nocv"), (True, "cv5")):
        res = run_screen(df, proteins, cv)
        res.to_csv(os.path.join(OUTDIR, f"univariate_cox_unadj_OXF_{tag}.csv"),
                   index=False)

    lines = [
        "# Oxford unadjusted univariate Cox - samples and events", "",
        f"- rows in file (visit filter: {VISIT}): {len(raw)}",
        *time_check(raw),
        f"- missing survival time: {int(raw[TIME].isna().sum())}",
        f"- missing / unrecognised DEAD_OR_CENSORED: {int(raw[EVENT].isna().sum())}",
        f"- time <= 0 (kept): {int((df[TIME] <= 0).sum())}",
        f"- **patients included: {len(df)}**",
        f"- **events (deaths): {int(df[EVENT].sum())}**",
        f"- proteins tested: {len(proteins)}",
        f"- proteins where the fit failed (p = NaN): {int(res['p'].isna().sum())}",
        f"- n per protein: median {res['n'].median():.0f} "
        f"(min {res['n'].min()}, max {res['n'].max()})",
        f"- events per protein: median {res['events'].median():.0f} "
        f"(min {res['events'].min()}, max {res['events'].max()})",
        f"- proteins with FDR < 0.05: {int(res['sig_FDR05'].sum())}",
    ]
    with open(os.path.join(OUTDIR, "model_summary_unadj_OXF.md"), "w") as fh:
        fh.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
