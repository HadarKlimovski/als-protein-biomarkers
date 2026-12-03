"""
cox_univariate_unadj_TLV351.py  --  UNADJUSTED univariate Cox screen
====================================================================
The Figure 1 companion to `cox_univariate_adj5_site.py`. Identical cohort,
protein family, scaling, time origin and FDR family - the ONLY difference is
that no clinical covariates enter the model:

    Surv(survival_from_blood_draw_months, event_dead) ~ protein_z

against the adjusted screen's

    ... ~ protein_z + age_onset_z + sex_male_z + alsfrs_z + bulbar_onset_z
          + sampling_delay_z

Everything else is deliberately held fixed so the two figures differ by
adjustment alone and nothing else:

  * cohort  tel_aviv_cohort_351.csv
  * time    survival_from_blood_draw_months, event_dead
  * protein z-scored within cohort, so hazard ratios are per 1 SD
  * fit     CoxPHFitter(penalizer=0.0), one protein at a time
  * family  the 630 proteins measured in both Tel Aviv and Oxford, BH-FDR
            across those 630

Cohort size
-----------
The adjusted screen drops one patient for a missing ALSFRS-R score (n = 350).
An unadjusted model needs no clinical variable, so this runs on all 351 and
reports the n = 350 restriction alongside, so the adjusted and unadjusted
screens can be compared on exactly the same patients if required.

Cross-validation
----------------
With no covariates there is no covariates-only model to compare against, so
there is no delta C-index here. What is reported is the out-of-fold C-index of
the protein-only model (5-fold, stratified on event status, seed 42, protein
re-standardised on the training fold). As in the adjusted screen this sits
beside the inference and is not itself a hypothesis test; the p-values and FDR
come from the full-cohort fit.

Output:
    figure_1_unadjusted/results/univariate_cox_unadj_TLV351_overlap630.csv

Run:
    python cox_univariate_unadj_TLV351.py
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

ROOT = os.environ.get("KLIMOVSKI_ROOT", os.getcwd())  # project data root, see README
HERE = os.path.dirname(os.path.abspath(__file__))

COHORT_CSV = os.path.join(
    ROOT, "proteomics/revisions/data/new _data_for_revisions/tel_aviv",
    "tel_aviv_cohort_351.csv")
OVERLAP_TXT = os.path.join(
    ROOT, "proteomics/revisions/data/new _data_for_revisions/oxford",
    "overlap_630_proteins.txt")

OUTDIR = os.path.join(HERE, "results")
OUT_CSV = os.path.join(OUTDIR, "univariate_cox_unadj_TLV351_overlap630.csv")

TIME = "survival_from_blood_draw_months"
EVENT = "event_dead"
# Only used to report the adjusted screen's complete-case restriction.
ALSFRS_RAW = "ALSFRS"

PENALIZER = 0.0
N_SPLITS = 5
SEED = 42
FOCUS = ["GSN", "IGFBP2", "MEGF10"]


def zscore(s: pd.Series) -> pd.Series:
    s = pd.to_numeric(s, errors="coerce")
    return (s - s.mean()) / s.std(ddof=1)


def ph_pvalue(model: CoxPHFitter, frame: pd.DataFrame, term: str) -> float:
    """Schoenfeld PH p-value for one term, tolerant of lifelines API drift."""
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


def cv_cindex(frame: pd.DataFrame, protein: str) -> float:
    """Out-of-fold C-index of the protein-only model.

    The protein is re-standardised on the training fold and that training
    mean/SD applied to the held-out fold, so no full-cohort scaling leaks in.
    """
    y = frame[EVENT].astype(int).values
    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    risk = np.full(len(frame), np.nan)

    for tr, te in skf.split(np.zeros(len(frame)), y):
        train, test = frame.iloc[tr], frame.iloc[te]
        mu, sd = train[protein].mean(), train[protein].std(ddof=1)
        Xtr = pd.DataFrame({
            "protein": (train[protein] - mu) / sd,
            TIME: train[TIME].values, EVENT: train[EVENT].values})
        Xte = pd.DataFrame({"protein": (test[protein] - mu) / sd})
        try:
            m = CoxPHFitter(penalizer=PENALIZER)
            m.fit(Xtr, duration_col=TIME, event_col=EVENT)
            risk[te] = m.predict_partial_hazard(Xte).values
        except Exception:
            pass

    ok = ~np.isnan(risk)
    if ok.sum() < 20:
        return np.nan
    return concordance_index(frame[TIME].values[ok], -risk[ok], y[ok])


def main() -> None:
    os.makedirs(OUTDIR, exist_ok=True)

    df = pd.read_csv(COHORT_CSV, low_memory=False)
    proteins = [ln.strip() for ln in open(OVERLAP_TXT) if ln.strip()]
    assert len(proteins) == 630, f"expected 630 proteins, got {len(proteins)}"
    missing = [p for p in proteins if p not in df.columns]
    assert not missing, f"proteins absent from cohort file: {missing[:10]}"

    df = df[df[TIME] > 0].copy()
    keep = [TIME, EVENT]
    before = len(df)
    df = df.dropna(subset=keep).copy()
    n_adj = int(df[ALSFRS_RAW].notna().sum())
    print(f"cohort: {before} -> {len(df)} with complete outcome "
          f"({int(df[EVENT].sum())} events)")
    print(f"  the adjusted screen's complete-case set is n = {n_adj} "
          f"(one patient has no ALSFRS-R); this screen uses all {len(df)}")

    rows = []
    for i, prot in enumerate(proteins, 1):
        d = df[keep + [prot]].dropna().copy()
        d["protein_z"] = zscore(d[prot])
        frame = d[[TIME, EVENT, "protein_z"]]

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
                "p_ph_protein": ph_pvalue(cph, frame, "protein_z"),
            })
        except Exception as exc:
            rec.update({"converged": False, "p": np.nan,
                        "error": str(exc)[:120]})

        rec["C_protein_cv5"] = cv_cindex(d, prot)
        rows.append(rec)

        if i % 100 == 0 or i == len(proteins):
            print(f"  {i}/{len(proteins)} proteins fitted", flush=True)

    res = pd.DataFrame(rows)
    ok = res["p"].notna()
    res["FDR_overlap630"] = np.nan
    res.loc[ok, "FDR_overlap630"] = multipletests(
        res.loc[ok, "p"], method="fdr_bh")[1]
    res["sig_FDR05"] = res["FDR_overlap630"] < 0.05
    res["is_focus"] = res["protein"].isin(FOCUS)

    res = res.sort_values("p").reset_index(drop=True)
    res.to_csv(OUT_CSV, index=False)

    n_sig = int(res["sig_FDR05"].sum())
    print(f"\nconverged: {int(res['converged'].sum())}/{len(res)}")
    print(f"FDR < 0.05 within the 630: {n_sig}")
    print(f"\nwritten: {OUT_CSV}")

    cols = ["protein", "HR_per_SD", "HR_lo95", "HR_hi95", "p",
            "FDR_overlap630", "p_ph_protein", "C_protein_cv5", "direction"]
    print("\n--- top 20 by p ---")
    print(res.head(20)[cols].to_string(index=False))
    print("\n--- focus proteins ---")
    print(res[res["is_focus"]][cols].to_string(index=False))


if __name__ == "__main__":
    main()
