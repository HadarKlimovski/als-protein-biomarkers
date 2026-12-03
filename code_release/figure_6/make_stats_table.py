"""
Statistics workbook for the UK Biobank four-protein disease-comparison panel.

Three sheets:
  Comparisons    - MND vs each diagnosis: BH q, the label used on the figure,
                   group means and the difference, so direction is explicit
  Group summary  - n, mean, SD, median, IQR, range per gene x group
  Notes          - provenance, definitions, what the figure clips
"""

import os
import re

import numpy as np
import pandas as pd

ROOT = os.environ.get("KLIMOVSKI_ROOT", os.getcwd())  # project data root, see README
DDIR = os.path.join(ROOT, "proteomics/revisions/Andrew_analysis/ukbb")

GENES = ["GSN", "IGFBP2", "MEGF10", "NEFL"]
ORDER = ["MND", "HC", "AD", "Dem", "PD"]
COMPARATORS = ["HC", "AD", "Dem", "PD"]

GROUP_COL = {"MND": "MND", "HC": "HC", "AD": "Alzheimers",
             "Dem": "Dementia", "PD": "Parkinsons"}
FULL_NAME = {"MND": "Motor neuron disease", "HC": "Healthy control",
             "AD": "Alzheimer's disease", "Dem": "Dementia (all cause)",
             "PD": "Parkinson's disease"}

Q_SIG = 0.05
Y_CLIP = 5.0
PLOT_CAP = 250


def parse_labels(path):
    lab = pd.read_csv(path)
    out = {}
    for _, row in lab.iterrows():
        text = row["label"]
        anova = float(re.search(r"ANOVA P\s*=\s*([0-9.eE+-]+)", text).group(1))
        qs = {m.group(1): float(m.group(2))
              for m in re.finditer(r"vs (\w+):\s*q\s*=\s*([0-9.eE+-]+)", text)}
        out[row["gene"]] = {"anova": anova, "q": qs}
    return out


def figure_label(q):
    if q >= Q_SIG:
        return "n.s."
    if q < 1e-2:
        return "q < 0.01"
    return f"q = {q:.3g}"


def main():
    labels = parse_labels(os.path.join(DDIR, "disease_labels.csv"))
    pts = pd.read_csv(os.path.join(DDIR, "disease_points.csv"))

    # --- sheet 1: the comparisons the figure draws -------------------------
    rows = []
    for gene in GENES:
        sub = pts[pts["gene"] == gene]
        mnd = sub.loc[sub["group"] == "MND", "npx"]
        for comp in COMPARATORS:
            other = sub.loc[sub["group"] == GROUP_COL[comp], "npx"]
            q = labels[gene]["q"][comp]
            diff = mnd.mean() - other.mean()
            rows.append({
                "Protein": gene,
                "Comparison": f"MND vs {comp}",
                "Comparator": FULL_NAME[comp],
                "n patients (MND)": mnd.size,
                "n patients (comparator)": other.size,
                "Mean NPX (MND)": round(mnd.mean(), 4),
                "Mean NPX (comparator)": round(other.mean(), 4),
                "Mean difference (MND - comparator)": round(diff, 4),
                "Direction in MND": "higher" if diff > 0 else "lower",
                "q (BH)": q,
                "Significant (q < 0.05)": "yes" if q < Q_SIG else "no",
                "Label on figure": figure_label(q),
                "ANOVA P (all five groups)": labels[gene]["anova"],
            })
    comparisons = pd.DataFrame(rows)

    # --- sheet 2: per-group distributions ----------------------------------
    rows = []
    for gene in GENES:
        sub = pts[pts["gene"] == gene]
        for g in ORDER:
            v = sub.loc[sub["group"] == GROUP_COL[g], "npx"].values
            q1, med, q3 = np.percentile(v, [25, 50, 75])
            rows.append({
                "Protein": gene,
                "Group": g,
                "Diagnosis": FULL_NAME[g],
                "n patients (all, used for statistics)": v.size,
                "n dots plotted in figure": min(v.size, PLOT_CAP),
                "Mean NPX": round(v.mean(), 4),
                "SD": round(v.std(ddof=1), 4),
                "SEM": round(v.std(ddof=1) / np.sqrt(v.size), 4),
                "Median": round(med, 4),
                "Q1": round(q1, 4),
                "Q3": round(q3, 4),
                "Min": round(v.min(), 4),
                "Max": round(v.max(), 4),
                f"n outside +/-{Y_CLIP:.0f} (clipped in figure)":
                    int(np.sum(np.abs(v) > Y_CLIP)),
            })
    summary = pd.DataFrame(rows)

    # --- sheet 3: notes -----------------------------------------------------
    n_clip = int((pts[pts["gene"].isin(GENES)]["npx"].abs() > Y_CLIP).sum())
    n_tot = int(pts[pts["gene"].isin(GENES)].shape[0])
    notes = pd.DataFrame({"Item": [
        "Cohort",
        "Measurement",
        "Groups",
        "Omnibus test",
        "Pairwise test",
        "Multiple testing",
        "Significance threshold",
        "Figure label rule",
        "Points shown in figure",
        "Axis clipping",
        "Source files",
        "Figure",
    ], "Detail": [
        "UK Biobank. MND 281, healthy control 4567, dementia 720, "
        "Parkinson's 193, Alzheimer's 61.",
        "Plasma Olink NPX, normalised.",
        "MND is the reference; every q value is MND versus that diagnosis.",
        "One-way ANOVA across all five groups. Omnibus only - it does not "
        "identify which groups differ, and is strongly influenced by the "
        "healthy control group size.",
        "MND versus each diagnosis separately.",
        "Benjamini-Hochberg across the nine proteins within each comparator, "
        "as supplied in disease_labels.csv.",
        "q < 0.05.",
        "'n.s.' when q >= 0.05; 'q < 0.01' below that floor; otherwise the "
        "value to three significant figures. Every significant comparison in "
        "this figure falls below 0.01, so all significant brackets read "
        "'q < 0.01'. Exact values are in the Comparisons sheet.",
        f"Each group is drawn as a random subset of at most {PLOT_CAP} samples "
        "(fixed seed), so that groups of very different size can be compared by "
        "eye: healthy controls number 4567 against 61 for Alzheimer's, and "
        "plotting every point would make the control group look more variable "
        "than it is. Boxes, whiskers, medians and every statistic in this "
        "workbook use ALL patients - see the 'n patients' columns.",
        f"The shared y axis runs -{Y_CLIP:.0f} to {Y_CLIP:.0f}. "
        f"{n_clip} of {n_tot} plotted points ({100 * n_clip / n_tot:.2f}%) "
        "fall outside and are not drawn. All samples are included in every "
        "statistic reported here.",
        "disease_points.csv, disease_labels.csv (Andrew's analysis).",
        "ukbb_four_proteins_disease_comparison.pdf",
    ]})

    out = os.path.join(DDIR, "ukbb_four_proteins_statistics.xlsx")
    with pd.ExcelWriter(out, engine="openpyxl") as xl:
        comparisons.to_excel(xl, sheet_name="Comparisons", index=False)
        summary.to_excel(xl, sheet_name="Group summary", index=False)
        notes.to_excel(xl, sheet_name="Notes", index=False)

        for name, df in (("Comparisons", comparisons),
                         ("Group summary", summary), ("Notes", notes)):
            ws = xl.sheets[name]
            for i, col in enumerate(df.columns, start=1):
                width = max(len(str(col)),
                            *(len(str(v)) for v in df[col].astype(str)))
                ws.column_dimensions[ws.cell(1, i).column_letter].width = \
                    min(width + 2, 60)

    print("wrote", out)
    print(comparisons.to_string(index=False))


if __name__ == "__main__":
    main()
