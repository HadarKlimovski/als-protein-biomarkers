"""
Plasma NPX against time before diagnosis in UK Biobank MND cases, four panels.

x runs toward diagnosis (right-hand edge = diagnosis), so a protein that rises
before diagnosis draws a rising line and no reader warning is needed.

Segment statistics come from prediagnosis_changepoint_stats.csv, where the P
values are permutation-based and pay for the knee search.
"""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = os.environ.get("KLIMOVSKI_ROOT", os.getcwd())  # project data root, see README
STYLE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "style", "nature_medicine.mplstyle")
DDIR = os.path.join(ROOT, "proteomics/revisions/Andrew_analysis/ukbb")

plt.style.use(STYLE)

GENES = ["GSN", "IGFBP2", "MEGF10", "NEFL"]

DAYS_PER_YEAR = 365.25

# same MND identity as the disease-comparison panel
PT_FILL = "#4D4D4D"
NEAR_COL = "#654CB3"
FAR_COL = "#4682B4"
KNEE_COL = "#B0B0B0"
TEXT_COLOR = "black"

PT_SIZE = 2.5
PT_ALPHA = 0.40
STAT_FONTSIZE = 7


def fmt_p(p):
    if p >= 1e-3:
        return f"{p:.3g}"
    mant, exp = f"{p:.2g}".split("e")
    return rf"${mant}\times10^{{{int(exp)}}}$"


def main():
    pts = pd.read_csv(os.path.join(DDIR, "prediagnosis_points.csv"))
    st = pd.read_csv(os.path.join(DDIR, "prediagnosis_changepoint_stats.csv")
                     ).set_index("gene")

    x_max_yr = pts["days_before"].max() / DAYS_PER_YEAR

    fig, axes = plt.subplots(1, len(GENES), figsize=(7.2, 1.95))

    for ax, gene in zip(axes, GENES):
        sub = pts[pts["gene"] == gene]
        s = st.loc[gene]

        ax.scatter(sub["days_before"] / DAYS_PER_YEAR, sub["npx"],
                   s=PT_SIZE, c=PT_FILL, alpha=PT_ALPHA, linewidths=0,
                   zorder=1, rasterized=True)

        knee_yr = s["knee_day"] / DAYS_PER_YEAR
        ax.axvline(knee_yr, color=KNEE_COL, lw=0.6, ls=(0, (3, 2)), zorder=2)

        for seg, col in (("near", NEAR_COL), ("far", FAR_COL)):
            xd = np.array([s[f"{seg}_x_from"], s[f"{seg}_x_to"]])
            ax.plot(xd / DAYS_PER_YEAR, s[f"slope_{seg}"] * xd
                    + s[f"intercept_{seg}"],
                    color=col, lw=1.3, solid_capstyle="round", zorder=4)

        ax.set_xlim(x_max_yr, 0)          # diagnosis at the right-hand edge
        ax.set_xticks(np.arange(0, 15, 3))
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(axis="both", labelsize=7)
        ax.tick_params(axis="x", length=2, width=0.6)

        # the dashed line already marks the changepoint; its value is in the
        # figure legend and the statistics workbook
        lines = [
            rf"near  r = {s['r_near']:+.2f}, $P$ = {fmt_p(s['P_near_perm'])}",
            rf"far     r = {s['r_far']:+.2f}, $P$ = {fmt_p(s['P_far_perm'])}",
        ]
        for j, line in enumerate(lines):
            ax.text(0.02, 0.98 - j * 0.11, line, transform=ax.transAxes,
                    ha="left", va="top", fontsize=STAT_FONTSIZE,
                    color=TEXT_COLOR, zorder=6,
                    bbox=dict(facecolor="white", alpha=0.75, edgecolor="none",
                              pad=0.6))

        ax.text(0.5, 1.02, gene, transform=ax.transAxes, ha="center",
                va="bottom", fontsize=7, fontweight="bold")

    # kept out of tight_layout, which otherwise reserves its height a second
    # time on top of rect and leaves a blank band under the tick labels
    fig.supxlabel("Years before diagnosis", fontsize=7, y=0.02).set_in_layout(False)
    # two lines: the panel is too short for the label on one
    axes[0].set_ylabel("Plasma Olink level\n(NPX, normalised)", fontsize=7)

    fig.tight_layout(w_pad=1.4, rect=(0, 0.065, 1, 1))
    # 2026-11-23: printed label as in panel c; the two-line label above only
    # reserves the left margin so the axes of b and c stay aligned
    axes[0].set_ylabel("Plasma Olink", fontsize=7)
    out =os.path.join(DDIR, "ukbb_four_proteins_prediagnosis")
    # fixed 7.2 in canvas (no tight crop) so Figure 6 is assembled at 1:1
    # and every font prints at its nominal size
    fig.savefig(out + ".pdf", dpi=400)
    fig.savefig(out + ".png", dpi=400)
    plt.close(fig)
    print("wrote", out + ".pdf/.png")


if __name__ == "__main__":
    main()
