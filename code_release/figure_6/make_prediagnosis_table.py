"""
Statistics workbook for the UK Biobank pre-diagnosis panel.

Sheets:
  Changepoint model - one row per protein: where the changepoint falls, the two
                      segment windows, slope, r, and both P values (parametric
                      and permutation)
  Segment detail    - one row per protein x segment, in the form a caption or
                      results sentence needs
  Notes             - method, why the permutation is required, and the limits
                      of a cross-sectional design
"""

import os

import numpy as np
import pandas as pd

ROOT = os.environ.get("KLIMOVSKI_ROOT", os.getcwd())  # project data root, see README
DDIR = os.path.join(ROOT, "proteomics/revisions/Andrew_analysis/ukbb")

GENES = ["GSN", "IGFBP2", "MEGF10", "NEFL"]
DAYS_PER_YEAR = 365.25
N_PERM = 10000


def main():
    st = pd.read_csv(os.path.join(DDIR, "prediagnosis_changepoint_stats.csv"))
    st = st.set_index("gene").loc[GENES].reset_index()

    model = pd.DataFrame({
        "Protein": st["gene"],
        "n draws (one per patient)": st["n_total"],
        "Changepoint (years before diagnosis)":
            (st["knee_day"] / DAYS_PER_YEAR).round(2),
        "Changepoint (days before diagnosis)": st["knee_day"].round(0),
        "n near (diagnosis to changepoint)": st["n_near"],
        "n far (changepoint to 13.9 y)": st["n_far"],
        "r near": st["r_near"],
        "P near (permutation)": st["P_near_perm"],
        "P near (parametric, uncorrected)": st["P_near_parametric"],
        "r far": st["r_far"],
        "P far (permutation)": st["P_far_perm"],
        "P far (parametric, uncorrected)": st["P_far_parametric"],
        "Changepoint in source figure (days)": st["knee_day_andrew"],
    })

    rows = []
    for _, s in st.iterrows():
        for seg, lo_c, hi_c in (("near", "near_x_from", "near_x_to"),
                                ("far", "far_x_from", "far_x_to")):
            lo_y = s[lo_c] / DAYS_PER_YEAR
            hi_y = s[hi_c] / DAYS_PER_YEAR
            slope_yr = s[f"slope_{seg}"] * DAYS_PER_YEAR
            rows.append({
                "Protein": s["gene"],
                "Segment": seg,
                "Window (years before diagnosis)":
                    f"{hi_y:.1f} to {lo_y:.1f}",
                "n": int(s[f"n_{seg}"]),
                "Slope (NPX per year before diagnosis)": round(slope_yr, 4),
                "Slope (NPX per year toward diagnosis)": round(-slope_yr, 4),
                "Change across segment (NPX)":
                    round(-slope_yr * (hi_y - lo_y), 4),
                "Direction toward diagnosis":
                    "rises" if -slope_yr > 0 else "falls",
                "Pearson r": s[f"r_{seg}"],
                "P (permutation)": s[f"P_{seg}_perm"],
                "P (parametric, uncorrected)": s[f"P_{seg}_parametric"],
                "Significant (P perm < 0.05)":
                    "yes" if s[f"P_{seg}_perm"] < 0.05 else "no",
            })
    detail = pd.DataFrame(rows)

    notes = pd.DataFrame({"Item": [
        "Cohort",
        "Design",
        "Measurement",
        "x axis",
        "Sign of r",
        "Changepoint model",
        "Segments",
        "Why a permutation P",
        "Permutation procedure",
        "Parametric P",
        "Changepoint vs source figure",
        "Small segment warning",
        "Source files",
        "Figure",
    ], "Detail": [
        "UK Biobank. 259 pre-diagnosis blood draws from 281 G12.2 (motor "
        "neuron disease) cases.",
        "CROSS-SECTIONAL, not longitudinal: one draw per patient, taken at a "
        "different lead time in each person. A trend across the x axis is a "
        "gradient between different people, not a trajectory measured within "
        "patients, and can be confounded by anything that varies with lead "
        "time - age at draw in particular.",
        "Plasma Olink NPX, normalised.",
        "Years before diagnosis, plotted so that time runs TOWARD diagnosis: "
        "the right-hand edge is diagnosis. Range 0.1 to 13.9 years "
        "(35 to 5067 days).",
        "r is computed against days before diagnosis, so a NEGATIVE r means "
        "the protein RISES as diagnosis approaches.",
        "Continuous broken-line (segmented) regression, "
        "NPX = b0 + b1*x + b2*(x - changepoint)+, fitted by least squares over "
        "a 300-point grid of candidate changepoints spanning the 10th to 90th "
        "percentile of draw times; the changepoint with the lowest residual "
        "sum of squares is taken. Continuity matters: two independent lines "
        "with a free jump instead isolate a handful of extreme points and do "
        "not estimate a changepoint.",
        "'near' = draws between diagnosis and the changepoint. 'far' = draws "
        "from the changepoint back to 13.9 years. Each segment is refitted as "
        "an independent OLS line for display, and Pearson r is taken within "
        "it - matching how the source figure was drawn.",
        "The changepoint is estimated from the same data, and the segment "
        "correlations are then computed inside the segments that choice "
        "created. A parametric P for those correlations ignores the search "
        "over changepoint positions and is anticonservative. For NEFL the "
        "difference is three orders of magnitude: P = 1.9e-06 parametric "
        "against P = 0.0031 by permutation.",
        f"The ENTIRE procedure - changepoint search included - is re-run on "
        f"each of {N_PERM:,} shuffles of NPX against draw time, so the null "
        "distribution carries the same selection advantage as the observed "
        "fit. P = (1 + number of shuffles with |r| >= |r observed|) / "
        f"({N_PERM:,} + 1), one-sided on |r|. Seed 0.",
        "Reported alongside the permutation P for comparison only. It should "
        "NOT be quoted as the result.",
        "The changepoint was re-estimated here rather than reused, because a "
        "valid permutation must apply the same estimator to shuffled data. "
        "The values land close to the source figure for MEGF10 and NEFL and "
        "further apart for GSN and IGFBP2 - which is itself informative, "
        "since a changepoint that moves with the estimator is not a stable "
        "one.",
        "MEGF10's near segment contains 26 draws. Its permutation P of 0.019 "
        "is honest about the changepoint search, but the estimate rests on a "
        "small segment and will be unstable.",
        "prediagnosis_points.csv, prediagnosis_lines.csv (Andrew's analysis); "
        "prediagnosis_changepoint_stats.csv (this analysis).",
        "ukbb_four_proteins_prediagnosis.pdf",
    ]})

    out = os.path.join(DDIR, "ukbb_prediagnosis_statistics.xlsx")
    with pd.ExcelWriter(out, engine="openpyxl") as xl:
        model.to_excel(xl, sheet_name="Changepoint model", index=False)
        detail.to_excel(xl, sheet_name="Segment detail", index=False)
        notes.to_excel(xl, sheet_name="Notes", index=False)
        for name, df in (("Changepoint model", model),
                         ("Segment detail", detail), ("Notes", notes)):
            ws = xl.sheets[name]
            for i, col in enumerate(df.columns, start=1):
                width = max(len(str(col)),
                            *(len(str(v)) for v in df[col].astype(str)))
                ws.column_dimensions[ws.cell(1, i).column_letter].width = \
                    min(width + 2, 60)

    print("wrote", out)
    print(detail.to_string(index=False))


if __name__ == "__main__":
    main()
