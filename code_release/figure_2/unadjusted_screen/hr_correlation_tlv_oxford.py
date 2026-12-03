"""Figure 1 (revision) — Tel Aviv vs Oxford log2 HR per SD, Pearson correlation.

A redraw of `klimovski_et_al/figures/figure_1/hr_correlation_19sig_pearson.py`
on the revised unadjusted screens, as two panels:

  * `hr_correlation_20sig_pearson`  the 20 proteins with FDR < 0.05 in BOTH
    cohorts (BH within the 630 shared proteins, as in the volcanoes). All 20
    are labelled. PTK7 is included: it is significant in both but points
    opposite ways (protective in Tel Aviv, risk in Oxford), so the quadrant
    colouring leaves it grey, at full opacity and labelled.
  * `hr_correlation_630_pearson`    all 630 shared proteins, unlabelled. Every
    direction-concordant protein is coloured; discordant ones are grey.

Colour is by quadrant, as in the original panel: risk red where both cohorts
have HR > 1, protective blue where both have HR < 1, grey otherwise. Each
panel's regression line and Pearson r are fitted to the points it shows.

Both cohorts' hazard ratios are per 1 within-cohort SD, so the axes are on a
common standardised scale (the original panel used per-unit HRs, hence its
(-2, 2) range; per-SD values span -0.45 to 0.68, so the range is (-0.8, 0.8)).

Inputs:
    figure_1_unadjusted/results/univariate_cox_unadj_TLV351_overlap630.csv
    oxford/results/univariate_cox_unadj_OXF_overlap630.csv
Output:
    figure_1_unadjusted/figures/hr_correlation_{20sig,630}_pearson.{pdf,png}
"""
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import pearsonr


ROOT = os.environ.get("KLIMOVSKI_ROOT", os.getcwd())  # project data root, see README
REV = os.path.join(ROOT, "proteomics/revisions")
STYLE = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "style", "nature_medicine.mplstyle")
TLV_CSV = os.path.join(REV, "figure_1_unadjusted/results",
                       "univariate_cox_unadj_TLV351_overlap630.csv")
OXF_CSV = os.path.join(REV, "oxford/results",
                       "univariate_cox_unadj_OXF_overlap630.csv")
OUT_DIR = os.path.join(REV, "figure_1_unadjusted/figures")

RISK_COLOR = "#BC4D43"
PROTECTIVE_COLOR = "#2f7e85"
NONSIG_COLOR = "#BBBBBB"
REFLINE_COLOR = "0.4"
REFLINE_STYLE = "--"
REFLINE_WIDTH = 0.6
SPINE_WIDTH = 0.5

FDR_THRESHOLD = 0.05
LIM = (-0.8, 0.8)
TICKS = [-0.8, -0.4, 0, 0.4, 0.8]
AXIS_LABEL_FONTSIZE = 5
TICK_FONTSIZE = 5
LABEL_FONTSIZE = 4
ANNOT_FONTSIZE = 4.5
TITLE_FONTSIZE = 6

# 20-protein panel label positions: protein -> (text x, text y, ha, leader).
LABEL_POS = {
    # risk cluster, left column
    "PTX3":      (0.13, 0.64, "right", True),
    "EFNA1":     (0.13, 0.58, "right", True),
    "LTBP2":     (0.13, 0.52, "right", True),
    "SUSD5":     (0.13, 0.46, "right", True),
    "APOF":      (0.13, 0.40, "right", True),
    "CD14":      (0.13, 0.34, "right", True),
    "EPHB4":     (0.13, 0.28, "right", True),
    "VSIG4":     (0.13, 0.20, "right", True),
    # risk cluster, right column
    "LRG1":      (0.56, 0.44, "left", True),
    "FGL1":      (0.56, 0.37, "left", True),
    "REG1A":     (0.56, 0.30, "left", True),
    "VCAN":      (0.56, 0.23, "left", True),
    # isolated dots, labelled in place
    "TNFRSF12A": (0.340, 0.715, "center", False),
    "IGFBP2":    (0.490, 0.568, "left", False),
    "ITIH3":     (0.345, 0.525, "right", False),
    "PTK7":      (-0.226, 0.310, "center", False),
    "KIT":       (-0.266, -0.240, "center", False),
    "APOL1":     (-0.260, -0.345, "left", False),
    "GHR":       (-0.320, -0.325, "right", False),
    "GSN":       (-0.368, -0.410, "center", False),
}


def _format_sci(p):
    """(base text, exponent) for P, e.g. ("6.4 × 10", "−8").

    The exponent is drawn as its own small text (see _frame), not as mathtext
    or Unicode superscripts: Arial has no superscript glyphs, and mathtext
    set the exponent floating detached above the line.
    """
    if not np.isfinite(p):
        return "NA", ""
    if p == 0:
        return "<1 × 10", "−300"
    exponent = int(np.floor(np.log10(abs(p))))
    mantissa = p / (10 ** exponent)
    return f"{mantissa:.1f} × 10", str(exponent).replace("-", "−")


def _load():
    cols = ["protein", "HR_per_SD", "FDR_overlap630"]
    tlv = pd.read_csv(TLV_CSV)[cols]
    oxf = pd.read_csv(OXF_CSV)[cols]
    df = tlv.merge(oxf, on="protein", suffixes=("_tlv", "_oxf")).dropna()
    df["x"] = np.log2(df["HR_per_SD_tlv"])
    df["y"] = np.log2(df["HR_per_SD_oxf"])
    df["sig_both"] = ((df["FDR_overlap630_tlv"] < FDR_THRESHOLD)
                      & (df["FDR_overlap630_oxf"] < FDR_THRESHOLD))
    df["color"] = NONSIG_COLOR
    df.loc[(df["x"] > 0) & (df["y"] > 0), "color"] = RISK_COLOR
    df.loc[(df["x"] < 0) & (df["y"] < 0), "color"] = PROTECTIVE_COLOR
    return df


def _frame(ax, r, p, n):
    ax.axhline(0, color=REFLINE_COLOR, linestyle=REFLINE_STYLE,
               linewidth=REFLINE_WIDTH, zorder=1)
    ax.axvline(0, color=REFLINE_COLOR, linestyle=REFLINE_STYLE,
               linewidth=REFLINE_WIDTH, zorder=1)
    # r, P and n stacked in a left-aligned column, bottom-right. Each is its
    # own single-line text; the P exponent is a separate smaller text anchored
    # to the end of "... × 10" (Arial has no superscript glyphs, and mathtext
    # set the exponent floating detached above the line).
    X, Y0, DY = 0.70, 0.04, 0.065
    base, exp = _format_sci(p)
    box = dict(facecolor="white", edgecolor="none", pad=0.3)
    kw = dict(transform=ax.transAxes, ha="left", va="bottom",
              fontsize=ANNOT_FONTSIZE, zorder=5, bbox=box)
    ax.text(X, Y0 + 2 * DY, f"r = {r:.2f}", **kw)
    p_txt = ax.text(X, Y0 + DY, f"P = {base}", **kw)
    ax.annotate(exp, xy=(1.0, 0.55), xycoords=p_txt, ha="left", va="bottom",
                fontsize=ANNOT_FONTSIZE * 0.75, zorder=5, bbox=box)
    ax.text(X, Y0, f"n = {n}", **kw)
    ax.set_title("Tel Aviv vs Oxford", fontsize=TITLE_FONTSIZE)
    ax.set_xlim(*LIM); ax.set_ylim(*LIM)
    ax.set_xticks(TICKS); ax.set_yticks(TICKS)
    ax.set_xlabel("log2(Hazard Ratio per SD) - Tel Aviv",
                  fontsize=AXIS_LABEL_FONTSIZE)
    ax.set_ylabel("log2(Hazard Ratio per SD) - Oxford",
                  fontsize=AXIS_LABEL_FONTSIZE)
    ax.tick_params(axis="both", labelsize=TICK_FONTSIZE, width=SPINE_WIDTH)
    sns.despine(ax=ax)
    for spine in ax.spines.values():
        spine.set_linewidth(SPINE_WIDTH)


def _regline(ax, d):
    sns.regplot(data=d, x="x", y="y", scatter=False, ci=None,
                line_kws={"color": "0.85", "linewidth": 0.9}, ax=ax)


def plot_hr_correlation_20(ax):
    df = _load()
    d = df[df["sig_both"]].copy()
    r, p = pearsonr(d["x"], d["y"])
    _regline(ax, d)
    ax.scatter(d["x"], d["y"], c=d["color"].values, edgecolors="none",
               s=8, alpha=1.0, zorder=3)
    # adjust_text cannot separate the 0.25-0.28 x 0.36-0.39 risk cluster, so
    # every label is placed by hand. Crowded labels are pulled into a column
    # left of the cluster (ordered by the dots' y so leaders do not cross) or
    # right of it, with leader lines; isolated dots are labelled in place.
    for _, row in d.iterrows():
        name = str(row["protein"])
        tx, ty, ha, leader = LABEL_POS[name]
        ax.annotate(
            name, xy=(float(row["x"]), float(row["y"])), xytext=(tx, ty),
            fontsize=LABEL_FONTSIZE, color="black", ha=ha, va="center",
            zorder=4,
            arrowprops=(dict(arrowstyle="-", color="0.55", lw=0.4,
                             shrinkA=1.5, shrinkB=2.5) if leader else None),
        )
    _frame(ax, r, p, len(d))
    print(f"20 sig-in-both: n = {len(d)}, r = {r:.3f}, P = {p:.2e}")
    print("  " + ", ".join(d.sort_values("x")["protein"]))


def plot_hr_correlation_630(ax):
    df = _load()
    r, p = pearsonr(df["x"], df["y"])
    _regline(ax, df)
    # Every protein pointing the same way in both cohorts is coloured by
    # direction, regardless of significance; discordant proteins are grey.
    disc = df[df["color"] == NONSIG_COLOR]
    conc = df[df["color"] != NONSIG_COLOR]
    ax.scatter(disc["x"], disc["y"], color=NONSIG_COLOR, edgecolors="none",
               s=7, alpha=0.5, zorder=2)
    ax.scatter(conc["x"], conc["y"], c=conc["color"].values,
               edgecolors="none", s=7, alpha=0.7, zorder=3)
    _frame(ax, r, p, len(df))
    print(f"all shared: n = {len(df)}, r = {r:.3f}, P = {p:.2e} "
          f"({len(conc)} concordant coloured, {len(disc)} discordant grey)")


def _save(fig, name):
    out = os.path.join(OUT_DIR, name)
    fig.savefig(out + ".pdf", dpi=400, bbox_inches="tight")
    fig.savefig(out + ".png", dpi=400, bbox_inches="tight")
    plt.close(fig)
    print(f"saved: {out}.{{pdf,png}}")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    plt.style.use(STYLE)
    plt.rcParams.update({
        "font.family": ["Arial", "Helvetica", "Nimbus Sans", "DejaVu Sans"],
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "savefig.dpi": 400,
    })
    for plot, name in [(plot_hr_correlation_20, "hr_correlation_20sig_pearson"),
                       (plot_hr_correlation_630, "hr_correlation_630_pearson")]:
        fig, ax = plt.subplots(figsize=(2.4, 2.2))
        plot(ax)
        fig.tight_layout()
        _save(fig, name)


if __name__ == "__main__":
    main()
