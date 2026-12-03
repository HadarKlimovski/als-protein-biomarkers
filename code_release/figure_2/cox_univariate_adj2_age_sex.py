"""
cox_univariate_adj2_age_sex.py  --  univariate Cox screen, age + sex only
=========================================================================
The minimally adjusted member of the revision trio. Same cohort, protein
family, time origin, scaling, FDR family and cross-validation as
`cox_univariate_adj5_site.py` and `cox_univariate_unadj_TLV351.py`; the ONLY
difference is the covariate block:

    Surv(survival_from_blood_draw_months, event_dead)
        ~ protein_z + age_onset_z + sex_male_z

against adj5's

    ... ~ protein_z + age_onset_z + sex_male_z + alsfrs_z + bulbar_onset_z
          + sampling_delay_z

so the three screens differ by adjustment and nothing else.

Held fixed
----------
  * cohort   tel_aviv_cohort_351.csv, survival_from_blood_draw_months > 0
  * protein  z-scored within cohort, so hazard ratios are per 1 SD
  * fit      CoxPHFitter(penalizer=0.0), one protein at a time
  * family   the 630 proteins measured in both Tel Aviv and Oxford; BH-FDR
             across those 630
  * CV       5-fold stratified on event status, seed 42, every variable
             re-standardised on the training fold

Cohort size
-----------
adj5 loses one patient to a missing ALSFRS-R score (n = 350). Age at onset and
sex are complete, so this screen runs on all 351. The two are therefore not
fitted on identical patients; the difference is one patient and is reported in
the log.

Age is AGE AT ONSET (`Age_Onset`), and `Sex` is coded 1 = male in this file.

Cross-validation
----------------
`deltaC_cv5` is the out-of-fold C-index of covariates + protein minus that of
covariates alone. It sits beside the inference and is NOT a hypothesis test:
the p-values and FDR come from the full-cohort fit.

Output:
    results/univariate_cox_adj2_age_sex_cv5_TLV351_overlap630.csv

Run:
    python cox_univariate_adj2_age_sex.py
"""

from __future__ import annotations

import os
import warnings

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter
from lifelines.statistics import proportional_hazard_test
from lifelines.utils import concordance_index
from sklearn.model_selection import StratifiedKFold
from statsmodels.stats.multitest import multipletests

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
ROOT = os.environ.get("KLIMOVSKI_ROOT", os.getcwd())  # project data root, see README
HERE = os.path.dirname(os.path.abspath(__file__))

COHORT_CSV = os.path.join(
    ROOT, "proteomics/revisions/data/new _data_for_revisions/tel_aviv",
    "tel_aviv_cohort_351.csv")
OVERLAP_TXT = os.path.join(
    ROOT, "proteomics/revisions/data/new _data_for_revisions/oxford",
    "overlap_630_proteins.txt")

OUTDIR = os.path.join(HERE, "results")
OUT_CSV = os.path.join(
    OUTDIR, "univariate_cox_adj2_age_sex_cv5_TLV351_overlap630.csv")

TIME = "survival_from_blood_draw_months"
EVENT = "event_dead"

# Raw clinical columns feeding the covariates.
AGE_RAW = "Age_Onset"                        # age at symptom onset, years
SEX_RAW = "Sex"                              # 1 = male in this file, see docstring
COVS = ["age_onset_z", "sex_male_z"]

PENALIZER = 0.0
N_SPLITS = 5
SEED = 42
FOCUS = ["GSN", "IGFBP2", "MEGF10"]


def zscore(s: pd.Series) -> pd.Series:
    s = pd.to_numeric(s, errors="coerce")
    return (s - s.mean()) / s.std(ddof=1)


def ph_pvalue(model: CoxPHFitter, frame: pd.DataFrame, term: str) -> float:
    """Schoenfeld PH p-value for one term, tolerant of lifelines API drift.

    The summary index is a (variable, transform) MultiIndex in some versions and
    a flat index in others; the test also wants the exact model frame in some.
    Both are handled, and a failure returns NaN rather than crashing the screen.
    """
    cols = list(model.params_.index)
    for candidate in (frame, frame[[TIME, EVENT] + cols]):
        try:
            s = proportional_hazard_test(
                model, candidate, time_transform="rank").summary
            if isinstance(s.index, pd.MultiIndex):
                return float(s.xs(term, level=0)["p"].iloc[0])
            return float(s.loc[term, "p"])
        except Exception:
            continue
    return np.nan


def cv_cindex(frame: pd.DataFrame, protein: str) -> tuple:
    """5-fold C-index, covariates only vs covariates + protein.

    Standardisation is refit on the training fold and applied to the held-out
    fold, so the fold estimate carries no full-cohort scaling information.
    Folds are stratified on event status. Returns (C_cov, C_full, deltaC).
    """
    y = frame[EVENT].astype(int).values
    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)

    # Out-of-fold risk scores, pooled once at the end.
    risk_cov = np.full(len(frame), np.nan)
    risk_full = np.full(len(frame), np.nan)

    # Internal, formula-safe names; the raw source column is on the right.
    # Every covariate, binaries included, is z-scored on the training fold.
    cont = {"age": AGE_RAW, "sex": SEX_RAW}
    cov_cols = ["age", "sex"]

    for tr, te in skf.split(np.zeros(len(frame)), y):
        train, test = frame.iloc[tr], frame.iloc[te]

        def build(src: pd.DataFrame) -> pd.DataFrame:
            out = pd.DataFrame(index=src.index)
            for name, col in cont.items():
                mu, sd = train[col].mean(), train[col].std(ddof=1)
                out[name] = (src[col] - mu) / sd
            mu, sd = train[protein].mean(), train[protein].std(ddof=1)
            out["protein"] = (src[protein] - mu) / sd
            out[TIME] = src[TIME].values
            out[EVENT] = src[EVENT].values
            return out

        Xtr, Xte = build(train), build(test)

        for cols, store in ((cov_cols, risk_cov),
                            (cov_cols + ["protein"], risk_full)):
            try:
                m = CoxPHFitter(penalizer=PENALIZER)
                m.fit(Xtr[cols + [TIME, EVENT]],
                      duration_col=TIME, event_col=EVENT)
                store[te] = m.predict_partial_hazard(Xte[cols]).values
            except Exception:
                pass  # leave NaN; folds that fail are dropped below

    def score(risk: np.ndarray) -> float:
        ok = ~np.isnan(risk)
        if ok.sum() < 20:
            return np.nan
        return concordance_index(frame[TIME].values[ok], -risk[ok], y[ok])

    c_cov, c_full = score(risk_cov), score(risk_full)
    return c_cov, c_full, c_full - c_cov


def main() -> None:
    os.makedirs(OUTDIR, exist_ok=True)

    df = pd.read_csv(COHORT_CSV, low_memory=False)
    proteins = [ln.strip() for ln in open(OVERLAP_TXT) if ln.strip()]
    assert len(proteins) == 630, f"expected 630 proteins, got {len(proteins)}"
    missing = [p for p in proteins if p not in df.columns]
    assert not missing, f"proteins absent from cohort file: {missing[:10]}"

    # --- build the covariate block -----------------------------------------
    df = df[df[TIME] > 0].copy()
    df["age_onset_z"] = zscore(df[AGE_RAW])
    df["sex_male_z"] = zscore(df[SEX_RAW])

    keep = [TIME, EVENT] + COVS
    # cv_cindex re-standardises on the training fold, so it needs the RAW
    # columns as well as the full-cohort z-scored ones used by the reported fit.
    raw_needed = [AGE_RAW, SEX_RAW]
    before = len(df)
    df = df.dropna(subset=keep).copy()
    print(f"cohort: {before} -> {len(df)} complete on outcome + covariates "
          f"({int(df[EVENT].sum())} events)")
    print("adjustment: protein_z + age_onset_z + sex_male_z  "
          "(age = age at symptom onset; Sex 1 = male)")

    # --- fit ----------------------------------------------------------------
    rows = []
    for i, prot in enumerate(proteins, 1):
        d = df[keep + raw_needed + [prot]].dropna().copy()
        d["protein_z"] = zscore(d[prot])
        frame = d[[TIME, EVENT] + COVS + ["protein_z"]]

        rec = {"protein": prot, "n": len(d), "events": int(d[EVENT].sum())}
        try:
            cph = CoxPHFitter(penalizer=PENALIZER)
            cph.fit(frame, duration_col=TIME, event_col=EVENT)
            s = cph.summary.loc["protein_z"]
            rec.update({
                "converged": True,
                "coef": s["coef"], "se": s["se(coef)"],
                "z": s["z"], "p": s["p"],
                "HR_per_SD": float(cph.hazard_ratios_["protein_z"]),
                "HR_lo95": s["exp(coef) lower 95%"],
                "HR_hi95": s["exp(coef) upper 95%"],
                "direction": "risk" if s["coef"] > 0 else "protective",
                "C_full_cohort": cph.concordance_index_,
            })
            for c in COVS:
                rec[f"coef_{c}"] = cph.summary.loc[c, "coef"]
                rec[f"p_{c}"] = cph.summary.loc[c, "p"]
            rec["p_ph_protein"] = ph_pvalue(cph, frame, "protein_z")
        except Exception as exc:
            rec.update({"converged": False, "p": np.nan, "error": str(exc)[:120]})

        c_cov, c_full, dc = cv_cindex(d, prot)
        rec.update({"C_cov_cv5": c_cov, "C_full_cv5": c_full, "deltaC_cv5": dc})
        rows.append(rec)

        if i % 100 == 0 or i == len(proteins):
            print(f"  {i}/{len(proteins)} proteins fitted", flush=True)

    res = pd.DataFrame(rows)

    # --- FDR across the 630 --------------------------------------------------
    ok = res["p"].notna()
    res["FDR_overlap630"] = np.nan
    res.loc[ok, "FDR_overlap630"] = multipletests(
        res.loc[ok, "p"], method="fdr_bh")[1]
    res["sig_FDR05"] = res["FDR_overlap630"] < 0.05
    res["is_focus"] = res["protein"].isin(FOCUS)

    res = res.sort_values("p").reset_index(drop=True)
    res.to_csv(OUT_CSV, index=False)

    # --- report --------------------------------------------------------------
    n_sig = int(res["sig_FDR05"].sum())
    print(f"\nconverged: {int(res['converged'].sum())}/{len(res)}")
    print(f"FDR < 0.05 within the 630: {n_sig}")
    print(f"\nwritten: {OUT_CSV}")

    cols = ["protein", "HR_per_SD", "HR_lo95", "HR_hi95", "p",
            "FDR_overlap630", "p_ph_protein", "deltaC_cv5", "direction"]
    print("\n--- top 20 by p ---")
    print(res.head(20)[cols].to_string(index=False))
    print("\n--- focus proteins ---")
    print(res[res["is_focus"]][cols].to_string(index=False))
    print("\n--- covariate effects (median across the 630) ---")
    for c in COVS:
        col = f"coef_{c}"
        if col in res:
            print(f"  {c:26s} median coef {res[col].median():+.3f}  "
                  f"median p {res[f'p_{c}'].median():.2e}")


if __name__ == "__main__":
    main()
