"""Case-versus-control differential expression for the UK Biobank panel.

Two tables, both saved to figure_6/.

Sheet 1 - Pooled matched case-control.
    The pre-diagnosis MND cases of panel c against their own 1:5 age- and
    sex-matched controls, POOLED over the three time-before-diagnosis tertiles
    instead of split by them. OLS value ~ case + C(bin); the bin term keeps the
    contrast within the matched sets, so age and sex are handled by the design.
    Source: figure_6/de_points.csv (4 proteins, 259 cases, 1,295 controls).

Sheet 2 - Each diagnosis against healthy controls.
    Welch's t-test with Benjamini-Hochberg correction, the same test used for
    the MND comparisons of panel a, now also run for AD, Dem and PD against HC.
    BH is applied across the nine proteins WITHIN each contrast, mirroring the
    per-comparator families of disease_labels.csv, so the published MND vs HC
    q values are reproduced unchanged and nothing already drawn moves.
    Source: Andrew_analysis/ukbb/disease_points.csv (9 proteins, 5 groups).
    Unadjusted: that file carries no age or sex, and AD/Dem/PD are markedly
    older than HC, so part of any difference is age at draw.

Effects are reported in control SD units, the scale used by the tertile panel.
"""

import os

import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests

ROOT = os.environ.get("KLIMOVSKI_ROOT", os.getcwd())  # project data root, see README
OUTDIR = os.path.join(ROOT, "proteomics/revisions/figure_6")
F6 = os.path.join(OUTDIR, "de_points.csv")
UKBB = os.path.join(ROOT, "proteomics/revisions/Andrew_analysis/ukbb/disease_points.csv")

GENES4 = ["GSN", "IGFBP2", "MEGF10", "NEFL"]
# figure order first, then the rest of the nine
GENE_ORDER = ["GSN", "IGFBP2", "MEGF10", "NEFL",
              "AFM", "CRTAC1", "GRN", "IL1RAP", "SFTPD"]

# label -> group name in disease_points.csv
GROUP_COL = {"MND": "MND", "AD": "Alzheimers", "Dem": "Dementia",
             "PD": "Parkinsons", "HC": "HC"}
FULL_NAME = {"MND": "Motor neuron disease", "AD": "Alzheimer's disease",
             "Dem": "Dementia (all cause)", "PD": "Parkinson's disease",
             "HC": "Healthy control"}
CASE_GROUPS = ["MND", "AD", "Dem", "PD"]


def pooled_matched():
    """Cases vs their matched controls, pooled across the three tertiles."""
    p = pd.read_csv(F6)
    rows = []
    for g in GENES4:
        d = p[p["gene"] == g].copy()
        case = (d["group"] == "case").astype(float).to_numpy()
        X = pd.get_dummies(d["bin"], prefix="bin", drop_first=True).astype(float)
        X.insert(0, "case", case)
        X = sm.add_constant(X)
        fit = sm.OLS(d["value"].to_numpy(), X.to_numpy()).fit()
        b, se, pval = fit.params[1], fit.bse[1], fit.pvalues[1]
        csd = d.loc[d["group"] == "control", "value"].std(ddof=1)
        rows.append({
            "Protein": g,
            "n cases": int(case.sum()),
            "n matched controls": int((1 - case).sum()),
            "Beta (NPX, case - control)": round(b, 4),
            "SE": round(se, 4),
            "Control SD": round(csd, 4),
            "Effect (control SD)": round(b / csd, 4),
            "95% CI low (control SD)": round((b - 1.96 * se) / csd, 4),
            "95% CI high (control SD)": round((b + 1.96 * se) / csd, 4),
            "Direction in cases": "higher" if b > 0 else "lower",
            "P": pval,
        })
    out = pd.DataFrame(rows)
    out["q (BH over 4 proteins)"] = multipletests(out["P"], method="fdr_bh")[1]
    out["Significant (q < 0.05)"] = np.where(
        out["q (BH over 4 proteins)"] < 0.05, "yes", "no")
    return out


def welch_vs_hc():
    """Every diagnosis against HC, Welch + BH within each contrast."""
    p = pd.read_csv(UKBB)
    frames = []
    for grp in CASE_GROUPS:
        rows = []
        for g in GENE_ORDER:
            d = p[p["gene"] == g]
            a = d.loc[d["group"] == GROUP_COL[grp], "npx"].to_numpy()
            h = d.loc[d["group"] == "HC", "npx"].to_numpy()
            t, pval = stats.ttest_ind(a, h, equal_var=False)
            diff = a.mean() - h.mean()
            se = np.sqrt(a.var(ddof=1) / a.size + h.var(ddof=1) / h.size)
            hsd = h.std(ddof=1)
            rows.append({
                "Contrast": f"{grp} vs HC",
                "Diagnosis": FULL_NAME[grp],
                "Protein": g,
                "n cases": a.size,
                "n HC": h.size,
                "Mean NPX (cases)": round(a.mean(), 4),
                "Mean NPX (HC)": round(h.mean(), 4),
                "Difference (cases - HC)": round(diff, 4),
                "SE": round(se, 4),
                "HC SD": round(hsd, 4),
                "Effect (HC SD)": round(diff / hsd, 4),
                "95% CI low (HC SD)": round((diff - 1.96 * se) / hsd, 4),
                "95% CI high (HC SD)": round((diff + 1.96 * se) / hsd, 4),
                "Direction in cases": "higher" if diff > 0 else "lower",
                "Welch t": round(t, 4),
                "P": pval,
            })
        f = pd.DataFrame(rows)
        f["q (BH over 9 proteins)"] = multipletests(f["P"], method="fdr_bh")[1]
        f["Significant (q < 0.05)"] = np.where(
            f["q (BH over 9 proteins)"] < 0.05, "yes", "no")
        frames.append(f)
    return pd.concat(frames, ignore_index=True)


NOTES = [
    ("Question", "Do these proteins separate cases from controls, and is the "
                 "separation specific to MND?"),
    ("Sheet 1 - design", "Pre-diagnosis MND cases against their own 1:5 age- "
                         "and sex-matched controls, pooled over the three "
                         "time-before-diagnosis tertiles of Figure 6c."),
    ("Sheet 1 - model", "OLS value ~ case + C(bin). The bin term holds the "
                        "contrast inside the matched sets; age and sex are "
                        "controlled by the matching, not by covariates."),
    ("Sheet 1 - caveat", "Pooling averages the near-diagnosis effect against "
                         "the two earlier tertiles, so it is weaker than the "
                         "NEAR estimate in Figure 6c. The tertile split, not "
                         "this pooled number, is the primary presentation."),
    ("Sheet 2 - design", "Each diagnosis against all UK Biobank healthy "
                         "controls. Welch's t-test, as used for the pairwise "
                         "MND comparisons of Figure 6a."),
    ("Sheet 2 - correction", "Benjamini-Hochberg across the nine proteins "
                             "within each contrast, matching the per-comparator "
                             "families of disease_labels.csv. The MND vs HC q "
                             "values therefore reproduce the published ones."),
    ("Sheet 2 - caveat", "UNADJUSTED. disease_points.csv carries no age or sex, "
                         "and AD, dementia and Parkinson's cases are markedly "
                         "older than the healthy control pool, so part of every "
                         "difference is age at draw. Sheet 1 is the age- and "
                         "sex-controlled comparison; Sheet 2 is a direction "
                         "cross-check and a specificity check across diseases."),
    ("Case definition", "UK Biobank MND samples are PRE-diagnosis (259 of 281 "
                        "have a draw before diagnosis). This is not a "
                        "diagnosed-ALS versus control comparison."),
    ("Effect scale", "Differences are divided by the control SD of the same "
                     "protein, the scale used in Figure 6c."),
    ("Sources", "figure_6/de_points.csv; "
                "Andrew_analysis/ukbb/disease_points.csv"),
    ("Script", "figure_6/case_control_de.py"),
]


def main():
    pooled = pooled_matched()
    vs_hc = welch_vs_hc()

    pooled.to_csv(os.path.join(OUTDIR, "pooled_matched_case_control_de.csv"),
                  index=False)
    vs_hc.to_csv(os.path.join(OUTDIR, "disease_vs_hc_de.csv"), index=False)

    xls = os.path.join(OUTDIR, "case_control_de.xlsx")
    with pd.ExcelWriter(xls, engine="openpyxl") as w:
        pooled.to_excel(w, "Pooled matched case-control", index=False)
        vs_hc.to_excel(w, "Diagnosis vs HC", index=False)
        pd.DataFrame(NOTES, columns=["Item", "Detail"]).to_excel(
            w, "Notes", index=False)

    print("=" * 78)
    print("POOLED MATCHED CASE-CONTROL (259 cases vs 1,295 matched controls)")
    print("=" * 78)
    print(pooled[["Protein", "Effect (control SD)", "95% CI low (control SD)",
                  "95% CI high (control SD)", "P",
                  "q (BH over 4 proteins)"]].to_string(index=False))

    for grp in CASE_GROUPS:
        s = vs_hc[vs_hc["Contrast"] == f"{grp} vs HC"]
        print("\n" + "=" * 78)
        print(f"{grp} vs HC  (n={s['n cases'].iloc[0]} vs {s['n HC'].iloc[0]}, "
              "Welch, unadjusted)")
        print("=" * 78)
        print(s[["Protein", "Effect (HC SD)", "95% CI low (HC SD)",
                 "95% CI high (HC SD)", "P",
                 "q (BH over 9 proteins)"]].to_string(index=False))

    print("\nwrote", xls)
    print("wrote", os.path.join(OUTDIR, "pooled_matched_case_control_de.csv"))
    print("wrote", os.path.join(OUTDIR, "disease_vs_hc_de.csv"))


if __name__ == "__main__":
    main()
